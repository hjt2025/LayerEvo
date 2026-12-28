"""User-authorized failure-only rerun with preserved original ALFWorld results."""
import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import arms


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(original, replacements):
    failed = {r['task_id'] for r in original if r.get('error') and r.get('exit_reason') == 'infrastructure_error'}
    if len({r['task_id'] for r in original}) != len(original):
        raise ValueError('Expected one scored sample per task')
    changed = {r['task_id']: r for r in replacements}
    if len(changed) != len(replacements) or set(changed) != failed:
        raise ValueError('Retry must replace exactly infrastructure-error tasks')
    for old in original:
        if old['task_id'] not in failed:
            continue
        new = changed[old['task_id']]
        if new.get('error') or new.get('exit_reason') not in {'environment_success', 'environment_limit'}:
            raise ValueError('Retry has not completed a normal environment episode')
        if any(new.get(k) != old.get(k) for k in ['sampling_seed', 'sample_index', 'game_file']):
            raise ValueError('Retry changed sample identity or seed')
    return [changed.get(r['task_id'], r) for r in original]


async def run(arm, api_base):
    test = arm / 'test'
    original = read(test / 'results.json')
    ids = [r['task_id'] for r in original if r.get('error') and r.get('exit_reason') == 'infrastructure_error']
    if not ids:
        print('No infrastructure errors remain', flush=True)
        return
    protocol = read(test / 'arm_protocol.json')
    if protocol['samples_per_task'] != 1 or protocol['task_ids'] != [r['task_id'] for r in original]:
        raise ValueError('Original result identity differs from protocol')
    if protocol['seed'] != arms.SEED or protocol['max_output_tokens'] != arms.MAX_OUTPUT_TOKENS:
        raise ValueError('Sampling defaults differ from the original run')
    backup = arm / 'infrastructure_retry_20261211' / 'original'
    retry = backup.parent / 'retry'
    if not backup.exists():
        backup.mkdir(parents=True)
        for name in ['results.json', 'summary.json', 'status.json', 'arm_protocol.json', 'sampling_schedule.json']:
            path = test / name
            if path.exists():
                shutil.copy2(path, backup / name)
        for tid in ids:
            folder = test / 'tasks' / tid.replace(':', '_')
            shutil.copytree(folder, backup / 'tasks' / folder.name)
    if read(backup / 'results.json') != original:
        raise ValueError('Canonical results changed since this retry was scheduled')
    state = deepcopy(protocol['policy'])
    pinned = {key: sha(Path(state[key])) for key in ['_case_memory_file', '_case_memory_index']}
    for key, digest_key in [('_case_memory_file', '_case_memory_sha256'), ('_case_memory_index', '_case_memory_index_sha256')]:
        if pinned[key] != state[digest_key]:
            raise ValueError('Original case context or dynamic index changed')
    # Keep retry retrieval receipts separate; lookup contents and index remain exact.
    lookup = retry / 'case_memory/retrieved_cases.json'
    lookup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(state['_case_memory_file'], lookup)
    state['_case_memory_file'] = str(lookup.resolve())
    receipt = {'state': 'running', 'policy': 'user-authorized infrastructure-failure-only retry',
        'task_ids': ids, 'retained_tasks': len(original) - len(ids),
        'original_results_sha256': sha(test / 'results.json'), 'pinned': pinned,
        'api_base': api_base, 'started': time.time()}
    write(backup.parent / 'status.json', receipt)
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = api_base
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
    await arms.sample(retry, 'test', state, 1, task_ids=ids)
    replacements = read(retry / 'results.json')
    merged = merge(original, replacements)
    if sha(test / 'results.json') != receipt['original_results_sha256']:
        raise ValueError('Canonical results changed during retry')
    for key in pinned:
        if sha(Path(protocol['policy'][key])) != pinned[key]:
            raise ValueError('Frozen case configuration changed during retry')
    summary = read(backup / 'summary.json')
    summary.update(state='complete', errors=0, passed=sum(r['passed'] for r in merged),
        accuracy=sum(r['passed'] for r in merged) / len(merged),
        format_errors=sum(r.get('format_errors', 0) for r in merged),
        tasks_solved_at_least_once=sum(r['passed'] for r in merged), time=time.time(),
        infrastructure_retried_tasks=len(ids), retained_original_tasks=len(original)-len(ids),
        retry_provenance=str((backup.parent / 'status.json').resolve()))
    for tid in ids:
        folder = tid.replace(':', '_')
        shutil.copytree(retry / 'tasks' / folder, test / 'tasks' / folder, dirs_exist_ok=True)
    write(test / 'results.json', merged)
    write(test / 'summary.json', summary)
    write(test / 'status.json', summary)
    write(arm / 'summary.json', {'state': 'complete', 'arm': arm.name,
        'l1_skill_chars': len(state['skills']), 'test': summary,
        'retry_provenance': summary['retry_provenance'], 'updated_at': time.time()})
    receipt.update(state='complete', passed=summary['passed'], total=len(merged),
        accuracy=summary['accuracy'], retry_results=replacements, finished=time.time())
    write(backup.parent / 'status.json', receipt)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', type=Path, required=True)
    parser.add_argument('--api-base', default='http://127.0.0.1:18096/v1')
    args = parser.parse_args()
    with (args.arm / 'infrastructure_retry.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.arm.resolve(), args.api_base))

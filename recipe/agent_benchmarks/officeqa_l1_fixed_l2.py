"""One fresh L1 rule-edit epoch under a fixed L2, after both L3 jobs finish."""

import argparse
import asyncio
import fcntl
import logging
from pathlib import Path
import subprocess
import time

from layerevo.evolution.reflection import ModelSelfReflector
from recipe.agent_benchmarks.officeqa_combination_l3 import combined_policy
from recipe.agent_benchmarks.officeqa_l1_rules import update_rules
from recipe.agent_benchmarks.officeqa_onpolicy import policy_hash
from recipe.agent_benchmarks.optimize_officeqa_l1 import train_evidence, paired_test
from recipe.agent_benchmarks.run_suite import read, write, phase, analyze, load_tasks
from recipe.math_evolution.dual_backend import DualBackend


async def wait_for_l3(root, predecessor):
    while True:
        pending = predecessor / 'post_l3_queue.json'
        before_sft = pending.exists() and read(pending).get('before_sft')
        if before_sft:
            summary = predecessor / 'pure_l3_rl/test/summary.json'
            queue_status = predecessor / 'status.json'
            if (summary.exists() and read(summary).get('complete') and not read(summary).get('errors')
                    and queue_status.exists() and read(queue_status).get('state') in {'waiting_for_l1', 'waiting_for_l2'}):
                return
            write(root / 'status.json', {'state': 'waiting_for_rl', 'predecessor': str(predecessor),
                'order': 'RL test, then this L1 epoch/test, then SFT', 'time': time.time()})
            await asyncio.sleep(15)
            continue
        summaries = [predecessor / name / 'test/summary.json' for name in ['pure_l3_rl', 'pure_l3_sft']]
        ready = all(p.exists() and read(p).get('complete') and not read(p).get('errors') for p in summaries)
        done = (predecessor / 'status.json').exists() and read(predecessor / 'status.json').get('state') == 'complete'
        active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
            'layerevo-officeqa-combination-l3.service']).returncode == 0
        if ready and done and not active:
            return
        write(root / 'status.json', {'state': 'waiting_for_l3', 'predecessor': str(predecessor),
            'order': 'RL training/test, then SFT training/test, then this L1 epoch', 'time': time.time()})
        await asyncio.sleep(15)


async def run(root, source, predecessor):
    if (root / 'epoch0001/complete.json').exists():
        return
    await wait_for_l3(root, predecessor)
    current = combined_policy(source / 'l1/epoch0005/complete.json', source / 'l2/epoch0006/complete.json')
    manifest = read(predecessor / 'manifest.json')
    manifest.update(layer='L1 explicit rule edits under fixed L2', epochs=1,
        l1_update_protocol='plan add/modify/delete, materialize exact edits, whole-rule consistency review',
        fixed_workflow=current['workflow'], initial_policy=current,
        evolution_protocol='Fresh full74 roll under combined input policy, update once, full172 test',
        selection='No performance gate or rollback; semantic consistency required before applying edits')
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Fixed-L2 rule-update protocol changed')
    write(root / 'manifest.json', manifest)
    write(root / 'adaptive_scheduling.json', read(predecessor / 'adaptive_scheduling.json'))
    await DualBackend(root, tool_calling=True).ensure(None)
    directory = root / 'epoch0001'
    roll = directory / 'roll'
    write(root / 'status.json', {'state': 'running', 'stage': 'fresh_combined_train_roll', 'time': time.time()})
    await phase(root, 'officeqa', 'train', current, roll, concurrency=24)
    allowed = [task.uid for task in load_tasks('officeqa', 'train')]
    records = train_evidence(roll, allowed)
    if read(roll / 'run_config.json')['policy'] != current:
        raise ValueError('Rule update requires fresh trajectories from exactly the fixed combined policy')
    update_file = directory / 'update.json'
    if update_file.exists():
        update = read(update_file)
        if update['input_state'] != current:
            raise ValueError('Cannot resume a different input policy')
    else:
        write(root / 'status.json', {'state': 'running', 'stage': 'analyze_and_edit_rules', 'time': time.time()})
        reflector = ModelSelfReflector(base_url='http://127.0.0.1:18092/v1', model='qwen3.5-4b',
            api_key='EMPTY', temperature=1., max_tokens=8192, timeout=1200)
        insights = await analyze(root, 'officeqa', roll, reflector)
        choice = await update_rules(reflector, current['skills'], current['workflow'], insights,
                                    directory / 'rule_update')
        output = {'skills': choice['skills'], 'workflow': dict(current['workflow']), 'adapter': None}
        update = {**choice, 'epoch': 1, 'input_state': current, 'output_state': output,
            'input_policy_sha256': policy_hash(current), 'output_policy_sha256': policy_hash(output),
            'train_source': str(roll), 'train_total': len(records),
            'train_passed': sum(row['passed'] for row in records), 'baseline_roll_reused': False,
            'fixed_l2': True, 'time': time.time()}
        write(update_file, update)
    output = update['output_state']
    if output['workflow'] != current['workflow'] or output['adapter'] is not None:
        raise ValueError('L1 experiment must preserve fixed L2 and original model weights')
    write(root / 'status.json', {'state': 'running', 'stage': 'test_updated_l1_fixed_l2', 'time': time.time()})
    await phase(root, 'officeqa', 'test', output, directory / 'test', concurrency=24)
    summary = read(directory / 'test/summary.json')
    if summary['errors']:
        raise RuntimeError('Updated L1 test contains infrastructure errors')
    comparison = paired_test(read(predecessor / 'combination/repeat1/test/results.json'),
                             read(directory / 'test/results.json'))
    write(directory / 'complete.json', {**update, 'test': summary, 'comparison_to_input_combination': comparison})
    write(root / 'status.json', {'state': 'complete', 'test_passed': summary['passed'], 'test_total': summary['total'],
        'comparison': 'against the existing seed6000 unmodified combination, not baseline30', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.getLogger().setLevel(logging.WARNING)
    asyncio.run(run(root, args.source.resolve(), args.after.resolve()))


if __name__ == '__main__':
    main()

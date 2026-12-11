import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.evolution.case_memory import render_compact_cases
from recipe.agent_benchmarks import pure_l2_case_memory_6bmk as pure_l2
from recipe.agent_benchmarks.alfworld_cloud_suite import DEFAULT_API_BASE, DEFAULT_OUTPUT
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS
from recipe.alfworld import arms
from recipe.alfworld import protocol as alf_protocol


STATIC_ROOT = DEFAULT_OUTPUT / 'l1_v17_plus_l2_v28_contrastive'
INDEX_SOURCE = DEFAULT_OUTPUT / 'l1_v17_plus_l2_v271_dynamic/case_memory/case_memory_index.json'
OUTPUT = RUNS / 'alfworld_l1_v17_dynamic_contrastive_20261210'
STATIC_LABEL = 'Static + Contrastive'
DYNAMIC_LABEL = 'Dynamic + Contrastive'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f'Cannot change a pinned experiment artifact: {path}')
    write(path, data)


def prepare_state(root, static_root=STATIC_ROOT, index_source=INDEX_SOURCE):
    protocol = read(static_root / 'test/arm_protocol.json')
    expected = {'max_environment_calls': alf_protocol.MAX_ENV_STEPS,
                'max_output_tokens': alf_protocol.MAX_OUTPUT_TOKENS, 'seed': alf_protocol.SEED,
                'temperature': alf_protocol.TEMPERATURE, 'thinking': alf_protocol.THINKING,
                'concurrency': alf_protocol.CONCURRENCY, 'samples_per_task': 1}
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError('Reference inference protocol differs from the current evaluator')
    state = deepcopy(protocol['policy'])
    if state.get('adapter') or state.get('_case_memory_dynamic'):
        raise ValueError('Reference must be the static contrastive base-model experiment')
    lookup_source = Path(state['_case_memory_file'])
    if digest(lookup_source) != state['_case_memory_sha256']:
        raise ValueError('Reference case lookup hash changed')
    lookup = read(lookup_source)
    if (lookup['selection_mode'] != 'contrastive-compact-v28'
            or not lookup['same_task_excluded'] or not lookup['training_identities_only']):
        raise ValueError('Invalid static contrastive reference')
    reference = read(index_source)
    train_ids = [task.task_id for task in load_benchmark_tasks('train')]
    test_ids = {task.task_id for task in load_benchmark_tasks('test')}
    cases = pure_l2.build_alfworld_cases(Path(lookup['seed_memory']), train_ids)
    if cases != reference['cases'] or len(cases) != len(reference['embeddings']):
        raise ValueError('Dynamic index must use exactly the original training case corpus')
    if set(reference['queries']) != test_ids or set(lookup['lookup']) != test_ids:
        raise ValueError('Reference must cover the complete 134-task test split')
    if any(len(vector) != 1024 for vector in reference['embeddings']):
        raise ValueError('Expected Qwen3 Embedding 1024-dimensional case vectors')
    by_id = {case['case_id']: case for case in cases}
    for task, rows in lookup['audit'].items():
        selected = [by_id[row['case_id']] for row in rows]
        if (len(selected) > 2 or any(row['task_id'] == task for row in selected)
                or sum(not row['passed'] for row in selected) > lookup['max_failed']
                or any(row['semantic_score'] < lookup['min_semantic'] for row in rows)
                or render_compact_cases(selected) != lookup['lookup'][task]):
            raise ValueError('Reference violates contrastive retrieval constraints')

    folder = root / 'case_memory'
    lookup_path = folder / 'retrieved_cases.json'
    freeze(lookup_path, lookup)
    index_path = folder / 'case_memory_index.json'
    freeze(index_path, {
        **reference, 'initial_lookup': str(lookup_path.resolve()),
        'selection_mode': 'contrastive-compact-v28',
        'min_semantic': lookup['min_semantic'], 'max_failed': lookup['max_failed'],
    })
    state.update(_case_memory_file=str(lookup_path.resolve()), _case_memory_sha256=digest(lookup_path),
                 _case_memory_dynamic=True, _case_memory_index=str(index_path.resolve()),
                 _case_memory_index_sha256=digest(index_path))
    freeze(root / 'manifest.json', {
        'benchmark': 'alfworld', 'display_name': DYNAMIC_LABEL,
        'l1': 'v1.7 (same skill as Static + Contrastive)',
        'l2': 'v2.8 contrastive selection with per-turn retrieval replacement',
        'retrieval_timing': 'dynamic', 'selection_mode': 'contrastive-compact-v28',
        'min_semantic': lookup['min_semantic'], 'max_failed': lookup['max_failed'],
        'same_task_excluded': True, 'training_identities_only': True,
        'static_reference': str(static_root.resolve()), 'static_reference_label': STATIC_LABEL,
        'static_protocol_sha256': digest(static_root / 'test/arm_protocol.json'),
        'index_source': str(index_source.resolve()), 'index_source_sha256': digest(index_source),
        'first_turn_contexts_identical': True, 'test_tasks': len(test_ids),
        'samples_per_task': protocol['samples_per_task'],
        'maximum_environment_calls': protocol['max_environment_calls'],
        'seed': protocol['seed'], 'temperature': protocol['temperature'], 'thinking': protocol['thinking'],
        'l3': False,
    })
    return state


def label_static_reference(static_root=STATIC_ROOT):
    path = static_root / 'summary.json'
    summary = read(path)
    summary.update(display_name=STATIC_LABEL, retrieval_timing='static',
                   selection_mode='contrastive-compact-v28')
    write(path, summary)


async def run(root=OUTPUT, api_base=DEFAULT_API_BASE):
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = api_base
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'status.json', {'state': 'preparing', 'display_name': DYNAMIC_LABEL, 'time': time.time()})
    try:
        state = await asyncio.to_thread(prepare_state, root)
        label_static_reference()
        freeze(root / 'execution.json', {'inference_api': api_base, 'embedding_backend': 'local-lab-cpu',
                                        'embedding_endpoint': os.environ['LAYEREVO_EMBEDDING_ENDPOINT']})
        write(root / 'status.json', {'state': 'running', 'display_name': DYNAMIC_LABEL, 'time': time.time()})
        result = await arms.sample(root / 'test', 'test', state, 1)
        summary = {'state': 'complete', 'display_name': DYNAMIC_LABEL,
                   'retrieval_timing': 'dynamic', 'selection_mode': 'contrastive-compact-v28',
                   'test': result, 'static_reference': str(STATIC_ROOT), 'time': time.time()}
        write(root / 'summary.json', summary)
        write(root / 'status.json', summary)
        return summary
    except Exception as exc:
        write(root / 'status.json', {'state': 'failed', 'display_name': DYNAMIC_LABEL,
                                    'error': f'{type(exc).__name__}: {exc}', 'time': time.time()})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--api-base', default=DEFAULT_API_BASE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'experiment.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.output, args.api_base))


if __name__ == '__main__':
    main()

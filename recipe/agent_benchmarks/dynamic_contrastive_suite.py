import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import os
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import alfworld_cloud_suite as cloud
from recipe.agent_benchmarks import alfworld_dynamic_contrastive as alf_dynamic
from recipe.agent_benchmarks import post_l1_grpo_queue as grpo
from recipe.agent_benchmarks.case_retrieval import prepare_lookup
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS


OUTPUT = RUNS / 'dynamic_contrastive_6bmk_cloud_20261210'
V29_ROOT = RUNS / 'alfworld_l1_v29_cloud_20261208'
BENCHMARKS = ('alfworld', 'officeqa', 'spreadsheetbench', 'livemathematicianbench', 'docvqa', 'searchqa')
STATIC_RUNS = {
    'officeqa': 'officeqa_l1_v28_40rounds_20261129',
    'spreadsheetbench': 'spreadsheetbench_l1_v28_20261128',
    'livemathematicianbench': 'livemathematicianbench_l1_v28_relay_20261202',
    'docvqa': 'docvqa_l1_v28_relay_20261202',
    'searchqa': 'searchqa_l1_v28_relay_20261202',
}
SINGLE_TURN = {'livemathematicianbench', 'docvqa', 'searchqa'}


def select_reference(benchmark):
    run = RUNS / STATIC_RUNS[benchmark]
    options = []
    for epoch in (1, 2, 3):
        folder = run / f'epoch{epoch:02d}/test'
        if (folder / 'summary.json').exists() and (folder / 'input.json').exists():
            summary = read(folder / 'summary.json')
            if summary.get('state') == 'complete':
                options.append((grpo._metric_key(benchmark, folder, summary, epoch), epoch, folder))
    if not options:
        raise ValueError(f'No complete static contrastive reference for {benchmark}')
    _, epoch, folder = max(options)
    policy = read(folder / 'input.json')['policy']
    case_policy = read(run / 'case_memory_policy.json')
    if policy.get('adapter') or policy.get('_case_memory_dynamic'):
        raise ValueError('Reference must use static cases with the base model')
    if case_policy.get('selection_mode') != 'contrastive-compact-v28':
        raise ValueError('Expected the original v2.8 contrastive policy')
    return {'benchmark': benchmark, 'run_dir': str(run), 'epoch': epoch,
            'test_dir': str(folder), 'policy': policy, 'case_policy': case_policy,
            'test': read(folder / 'summary.json')}


async def prepare_benchmark(root, benchmark):
    reference = select_reference(benchmark)
    alf_dynamic.freeze(root / 'source_spec.json', reference)
    run = Path(reference['run_dir'])
    splits = read(run / 'splits.json')
    train_ids, test_ids = splits['train'] + splits['val'], splits['test']
    state = deepcopy(reference['policy'])
    source_lookup = Path(state['_case_memory_file'])
    if alf_dynamic.digest(source_lookup) != state['_case_memory_sha256']:
        raise ValueError('Static reference context hash changed')
    lookup = read(source_lookup)
    if set(lookup['lookup']) != set(test_ids):
        raise ValueError('Reference lookup does not cover the exact test split')
    test_root = root / 'test'
    alf_dynamic.freeze(test_root / 'case_memory_context.json', lookup)
    fingerprint = source_lookup.parent / 'case_memory_fingerprint.json'
    alf_dynamic.freeze(test_root / fingerprint.name, read(fingerprint))
    state = {key: value for key, value in state.items() if not key.startswith('_')}
    adapter = grpo.ADAPTERS[benchmark]
    if benchmark == 'spreadsheetbench':
        all_items = {str(row['id']): row for row in read(
            grpo.sheet_mod.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')}
        query = lambda task: all_items[task]['instruction']
    else:
        all_items = adapter.items()
        query = lambda task: all_items[task]['question']
    case_policy = reference['case_policy']
    state = await prepare_lookup(
        test_root, test_ids, state, Path(case_policy['seed']), train_ids, query,
        RUNS / 'case_memory_setup_20261126/embedding_cache', dynamic=True,
        compact_contrastive=True, min_semantic=float(case_policy['min_semantic']),
    )
    alf_dynamic.freeze(root / 'manifest.json', {
        'benchmark': benchmark, 'display_name': alf_dynamic.DYNAMIC_LABEL,
        'static_reference': str(run), 'static_epoch': reference['epoch'],
        'static_reference_label': alf_dynamic.STATIC_LABEL, 'static_test': reference['test'],
        'test_tasks': len(test_ids), 'samples_per_task': 1, 'first_turn_contexts_identical': True,
        'skill_sha256': hashlib.sha256(state.get('skills', '').encode()).hexdigest(),
        'retrieval_timing': 'dynamic', 'selection_mode': 'contrastive-compact-v28',
        'min_semantic': case_policy['min_semantic'], 'max_failed': 1,
        'single_turn_protocol': benchmark in SINGLE_TURN,
        'effective_retrieval': ('one initial retrieval; no subsequent model turn in the original protocol'
                                if benchmark in SINGLE_TURN else 'per-model-call replacement'),
        'l3': False,
    })
    summary_path = run / 'summary.json'
    summary = read(summary_path)
    summary.update(display_name=alf_dynamic.STATIC_LABEL, retrieval_timing='static')
    write(summary_path, summary)
    return state, test_ids


async def run_benchmark(root, benchmark, api_base):
    if benchmark == 'alfworld':
        # A previously started arm owns live TextWorld sessions; let it finish and reuse its output.
        while True:
            active = await asyncio.create_subprocess_exec(
                'systemctl', '--user', 'is-active', '--quiet', 'layerevo-alfworld-dynamic-contrastive.service')
            if await active.wait() != 0:
                break
            await asyncio.sleep(15)
        if (alf_dynamic.OUTPUT / 'summary.json').exists():
            return read(alf_dynamic.OUTPUT / 'summary.json')
        return await alf_dynamic.run(alf_dynamic.OUTPUT, api_base)
    root = root / benchmark
    if (root / 'summary.json').exists() and read(root / 'summary.json').get('state') == 'complete':
        return read(root / 'summary.json')
    write(root / 'status.json', {'state': 'preparing', 'time': time.time()})
    state, test_ids = await prepare_benchmark(root, benchmark)
    write(root / 'status.json', {'state': 'running', 'time': time.time()})
    summary = await grpo.ADAPTERS[benchmark].phase(
        root / 'test', test_ids, state, 1, f'dynamic-contrastive-{benchmark}-20261210', api_base=api_base)
    result = {'state': 'complete', 'display_name': alf_dynamic.DYNAMIC_LABEL,
              'benchmark': benchmark, 'test': summary, 'time': time.time()}
    write(root / 'summary.json', result)
    write(root / 'status.json', result)
    return result


async def run(root=OUTPUT, api_base=cloud.DEFAULT_API_BASE):
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = api_base
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT', 'http://127.0.0.1:28197/v1/embeddings')
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    totals = {'alfworld': 134, 'officeqa': 172, 'spreadsheetbench': 280,
              'livemathematicianbench': 125, 'docvqa': 374, 'searchqa': 1400}
    status = {'state': 'running_v29', 'order': ['v2.9', *BENCHMARKS, 'v2.4', 'v2.6', 'v2.1'],
              'api_base': api_base, 'embedding_backend': 'local-lab-cpu',
              'jobs': {name: {'state': 'queued_after_v29', 'test_tasks': totals[name],
                             'output': str(alf_dynamic.OUTPUT if name == 'alfworld' else root / name)}
                       for name in BENCHMARKS}}
    if (alf_dynamic.OUTPUT / 'test/status.json').exists():
        status['jobs']['alfworld'].update(state='existing_run_preserved',
            progress_status=str(alf_dynamic.OUTPUT / 'test/status.json'))
    def flush():
        status['time'] = time.time()
        write(root / 'status.json', status)
    flush()
    if not (V29_ROOT / 'summary.json').exists():
        result = await cloud.run_suite(phase1_arms=(), phase2_variants=('v2.9',), api_base=api_base)
        if result.get('errors') or not (V29_ROOT / 'summary.json').exists():
            status['state'] = 'failed_v29'; flush()
            raise RuntimeError('v2.9 must complete before priority benchmark experiments')
    status['state'] = 'running_dynamic_contrastive'
    flush()
    errors = {}
    for benchmark in BENCHMARKS:
        status['jobs'][benchmark] = {'state': 'running'}
        flush()
        try:
            result = await run_benchmark(root, benchmark, api_base)
            status['jobs'][benchmark] = {'state': 'complete', 'test': result['test']}
        except Exception as exc:
            errors[benchmark] = f'{type(exc).__name__}: {exc}'
            status['jobs'][benchmark] = {'state': 'failed', 'error': errors[benchmark]}
            traceback.print_exc()
        flush()
    status['state'] = 'running_remaining_l1'
    flush()
    remainder = await cloud.run_suite(phase1_arms=(), phase2_variants=('v2.4', 'v2.6', 'v2.1'),
                                     api_base=api_base, reuse_source=V29_ROOT)
    status['state'] = 'complete_with_errors' if errors or remainder.get('errors') else 'complete'
    status['errors'] = errors
    flush()
    write(root / 'summary.json', status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--api-base', default=cloud.DEFAULT_API_BASE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.output, args.api_base))


if __name__ == '__main__':
    main()

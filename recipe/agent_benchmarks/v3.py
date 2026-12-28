"""Six independent v2.1 L1 runs with cold-start reuse and gated evolving L2."""
import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import isolated_l1, skillopt_v21
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted, POLICY, skip_update
from recipe.agent_benchmarks.case_retrieval import prepare_lookup
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import compact_l1
from recipe.math_evolution.dual_backend import DualBackend, health

REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / 'runs/v3_six_benchmarks_20261210'
SOURCES = {
    'alfworld': 'alfworld_l1_v29_cloud_20261208',
    'spreadsheetbench': 'spreadsheetbench_l1_v21_20261122',
    'officeqa': 'officeqa_l1_v24_40rounds_20261125',
    'docvqa': 'docvqa_l1_v21_relay_20261202',
    'livemathematicianbench': 'livemathematicianbench_l1_v21_relay_20261202',
    'searchqa': 'searchqa_l1_v21_relay_20261202',
}
SINGLE_TURN = {'docvqa', 'livemathematicianbench', 'searchqa'}
INITIAL = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'Refusing changed experiment specification: {path}')
    write(path, value)


def prepare(root, benchmark):
    source = REPO / 'runs' / SOURCES[benchmark]
    splits = read(source / 'splits.json')
    adapter = skillopt_v21.ADAPTERS[benchmark]
    adapter.validate_splits(splits)
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / 'splits.json', splits)
    # This validates exact IDs, eight samples, empty initial policy and complete results.
    skillopt_v21.reuse_initial(root, source)
    files = [Path(__file__), Path(isolated_l1.__file__)]
    freeze(root / 'manifest.json', {
        'version': 'v3', 'benchmark': benchmark, 'epochs': 3,
        'l1': 'v2.1 isolated success-only skill evolution',
        'cold_start': 'reuse no-skill/no-case train+val trajectories; update L1 only; no test',
        'joint_epochs': [2, 3], 'samples_per_training_task': 8,
        'selection': 'fixed schedule; test reporting only, no test-based rollback',
        'l2': {'timing': 'initial' if benchmark in SINGLE_TURN else 'per-model-call replacement',
               'selection_mode': 'contrastive-compact-v28', 'min_semantic': 0.48,
               'same_task_excluded': True, 'test_trajectories_indexed': False,
               'update': 'cumulative training reflections and verified trajectory evidence each epoch'},
        'cold_source': str(source), 'gpus': ['local', 'lab'], 'external_generation_api': False,
        'source_sha256': {str(p.relative_to(REPO)): digest(p) for p in files},
    })
    freeze(root / 'empty_seed.json', [])
    return splits


def reflector(benchmark, base_url):
    model = compact_l1.reflector(base_url=base_url, model='qwen35-raw', api_key='EMPTY',
                                temperature=1., max_tokens=4096, timeout=1200)
    model.base_protocol = skillopt_v21.ADAPTERS[benchmark].PROTOCOL
    model.allow_no_op = False
    model.max_evolution_attempts = POLICY['max_attempts']
    model.max_skill_characters = 24000
    model.reflection_concurrency = 8
    model.skill_uses_failure_lessons = False
    return model


async def update_l1(root, epoch, train, current, model, status):
    out = root / f'epoch{epoch:02d}'
    status(stage='reflection', epoch=epoch)
    insights = await isolated_l1.reflect(model, out / 'train', train, out / 'analyses')
    for index, insight in enumerate(insights, 1):
        step = out / f'task{index:03d}'
        path = step / 'update.json'
        status(stage='serial_skill_update', epoch=epoch, task_index=index, total=len(train))
        if path.exists():
            current = read(path)
            continue
        try:
            if insight.get('_reflection_failure'):
                raise ModelAttemptsExhausted(insight['_reflection_failure'])
            enriched = {**insight, 'source_phase': str((out / 'train').resolve()), 'training_epoch': epoch}
            current = await isolated_l1.evolve('L1', model, [enriched], step,
                                              current=current, experience_epoch=epoch)
        except ModelAttemptsExhausted as error:
            current, _ = skip_update(current, step, error)
        write(path, current)
    return current


async def augmented_phase(root, benchmark, ids, train, state, samples, label, api_base):
    adapter = skillopt_v21.ADAPTERS[benchmark]
    if benchmark == 'spreadsheetbench':
        items = {str(row['id']): row for row in read(
            adapter.BENCH / 'data/spreadsheetbench_verified_400/dataset.json')}
        query = lambda tid: items[tid]['instruction']
    else:
        items = adapter.items()
        query = lambda tid: items[tid]['question']
    # Always derive L2 from this run's latest cumulative training bank, never an old v2 bank.
    bank = state.get('skill_memory_path')
    if not bank:
        raise ValueError('Joint iteration requires a completed cold-start training bank')
    augmented = await prepare_lookup(root, ids, {**state, 'case_memory_bank_path': bank},
        root.parents[1] / 'empty_seed.json', train, query,
        root.parents[2] / 'embedding_cache', dynamic=benchmark not in SINGLE_TURN,
        compact_contrastive=True, min_semantic=0.48)
    # Explicit API argument only where supported; ALFWorld obtains it from the environment.
    if benchmark == 'alfworld':
        return await adapter.phase(root, ids, augmented, samples, label)
    return await adapter.phase(root, ids, augmented, samples, label, api_base=api_base)


async def run_benchmark(root, benchmark, api_base, on_update):
    splits = prepare(root, benchmark)
    train = splits['train'] + splits['val']
    def status(**kwargs):
        value = {'state': 'running', 'benchmark': benchmark, 'time': time.time(), **kwargs}
        write(root / 'status.json', value)
        on_update(benchmark, value)
    if (root / 'summary.json').exists():
        result = read(root / 'summary.json')
        if result.get('state') == 'complete':
            on_update(benchmark, {'state': 'complete'})
            return result
    current = deepcopy(INITIAL)
    model = reflector(benchmark, api_base)
    epochs = []
    for epoch in (1, 2, 3):
        out = root / f'epoch{epoch:02d}'
        receipt = out / 'result.json'
        if receipt.exists():
            result = read(receipt)
            current = result['state']
            epochs.append(result)
            continue
        if epoch > 1:
            status(stage='joint_train_roll', epoch=epoch)
            await augmented_phase(out / 'train', benchmark, train, train, current, 8,
                                  f'v3-{benchmark}-e{epoch}-train', api_base)
        current = await update_l1(root, epoch, train, current, model, status)
        if benchmark == 'alfworld' and not current.get('skills', '').strip():
            raise ValueError('ALFWorld L1 is empty after skill updates; refusing an L2-only run')
        if not current.get('skill_memory_path'):
            raise ValueError('No training experience bank produced; refusing to silently omit L2')
        test = None
        if epoch > 1:
            status(stage='joint_test', epoch=epoch)
            test = await augmented_phase(out / 'test', benchmark, splits['test'], train, current, 1,
                                         f'v3-{benchmark}-e{epoch}-test', api_base)
            if test.get('state') != 'complete' or test.get('errors'):
                raise ValueError('Refuse incomplete or infrastructure-error test results')
        result = {'epoch': epoch, 'state': deepcopy(current), 'test': test,
                  'cold_start': epoch == 1, 'test_used_for_selection': False}
        write(receipt, result)
        (root / 'skill.md').write_text(current['skills'])
        epochs.append(result)
    result = {'state': 'complete', 'benchmark': benchmark, 'epochs': epochs,
              'final_state': current, 'test': epochs[-1]['test'], 'test_selected': False}
    write(root / 'summary.json', result)
    status(state='complete', stage='complete', epoch=3)
    return result


async def run(root=OUTPUT, api_base='http://127.0.0.1:28095/v1', prepare_only=False,
              benchmarks=None, shared_backend=False):
    benchmarks = tuple(SOURCES) if benchmarks is None else tuple(benchmarks)
    if not benchmarks or len(set(benchmarks)) != len(benchmarks) or set(benchmarks) - set(SOURCES):
        raise ValueError('Select unique supported benchmarks')
    root = root.resolve()
    for b in benchmarks:
        prepare(root / b, b)
    if prepare_only:
        print('Validated and pinned all six cold-start sources', flush=True)
        return
    if shared_backend:
        if not all(await asyncio.gather(*(asyncio.to_thread(health, port) for port in (18090, 18091)))):
            raise RuntimeError('Shared backend requires two healthy replicas; never restart another run')
        write(root / 'backend_state.json', {'adapter': '', 'gpus': 2, 'tool_calling': True,
                                           'shared': True, 'ready_at': time.time()})
    else:
        await DualBackend(root, tool_calling=True).ensure(None)
    backend = read(root / 'backend_state.json')
    if backend.get('gpus') != 2:
        raise RuntimeError('v3 requires both local and lab GPU replicas')
    os.environ['LAYEREVO_EXTERNAL_BACKEND'] = '1'
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = api_base
    jobs = {}
    def update(b, value):
        jobs[b] = value
        write(root / 'status.json', {'state': 'running', 'jobs': jobs, 'time': time.time()})
    async def one(b):
        try:
            return await run_benchmark(root / b, b, api_base, update)
        except Exception as exc:
            value = {'state': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'time': time.time()}
            write(root / b / 'status.json', value)
            update(b, value)
            traceback.print_exc()
            return value
    results = await asyncio.gather(*(one(b) for b in benchmarks))
    write(root / 'summary.json', {'state': 'complete' if all(r['state'] == 'complete' for r in results)
                                 else 'complete_with_errors', 'jobs': dict(zip(benchmarks, results))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--api-base', default='http://127.0.0.1:28095/v1')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--benchmarks', nargs='+', choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument('--shared-backend', action='store_true', help='Use healthy replicas without restarting them')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.output, args.api_base, args.prepare_only, args.benchmarks, args.shared_backend))


if __name__ == '__main__':
    main()

"""Run the pinned pure-4B baselines in benchmark-priority order."""
import os

# OfficeQA's existing adapter reads this setting during import.
if __name__ == '__main__':
    os.environ['OFFICEQA_MAX_TOOL_TURNS'] = '40'

import argparse
import asyncio
import fcntl
import logging
from pathlib import Path
import random

from recipe.agent_benchmarks.run_suite import read, write
from recipe.baselines import skillopt_pure4b as skillopt, trace2skill, wikiskill
from recipe.baselines.common import ADAPTERS, ENDPOINTS, METRIC, Benchmark, Inference, benchmark_digest, connect, json_text

METHODS = {'trace2skill': trace2skill, 'skillopt': skillopt, 'wikiskill': wikiskill}
SEED = 42


def validate_manifest(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'Run protocol changed in {path}')
    write(path, value)


async def run_method(benchmark, model, name, root, initial_metrics, smoke):
    method = METHODS[name]
    rounds = 1 if smoke else method.ROUNDS
    manifest = {**benchmark.manifest, 'method': name, 'rounds': rounds, 'seed': SEED,
                'batch_size': skillopt.BATCH_SIZE[benchmark.name] if name == 'skillopt'
                else len(benchmark.splits['train']),
                'optimizer_sha256': benchmark_digest(method.__file__),
                'selection': 'strict improvement on full validation main metric',
                'test_policy': 'only the final validation-selected skill',
                'rejection_feedback': 'binary rejection and train-based hypothesis only',
                'wiki_inference_access': False}
    validate_manifest(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')

    metric = METRIC[benchmark.name]
    best_val = initial_metrics[metric]
    incumbent = ''
    checkpoint = 0
    rejected = []
    wiki = {}
    stalled = 0
    records = []
    for epoch in range(1, rounds + 1):
        stage = root / f'round{epoch:02d}'
        ids = benchmark.splits['train']
        if name == 'skillopt':
            ids = random.Random(SEED + epoch).sample(ids, min(len(ids), manifest['batch_size']))
        write(root / 'status.json', {'stage': 'training_rollouts', 'round': epoch, 'total_rounds': rounds})
        train = await benchmark.phase(stage / 'train', 'train', incumbent, selected=ids)
        views = benchmark.training_view(train)

        write(root / 'status.json', {'stage': 'optimizer', 'round': epoch, 'total_rounds': rounds})
        if name == 'wikiskill':
            candidate, wiki = await wikiskill.propose(model, benchmark.contract, views, incumbent, wiki, stage)
        else:
            candidate = await method.propose(model, benchmark.contract, views, incumbent, rejected, stage, epoch)

        write(root / 'status.json', {'stage': 'validation', 'round': epoch, 'total_rounds': rounds})
        variants = [('proposal', candidate)]
        if name == 'skillopt' and epoch % 2 == 0:
            compressed = await skillopt.compress(model, benchmark.contract, candidate, stage)
            variants.append(('slow_compression', compressed))
        winner = incumbent
        accepted_variant = None
        before = best_val
        candidates = []
        for label, skill in variants:
            if skill == winner:
                value = best_val
            elif skill == incumbent:
                value = before
            else:
                val = await benchmark.phase(stage / label, 'val', skill)
                value = benchmark.metrics(val)[metric]
            candidates.append({'variant': label, 'validation': value})
            if value > best_val:
                best_val, winner, accepted_variant = value, skill, label

        accepted = accepted_variant is not None
        if accepted:
            incumbent, checkpoint, stalled = winner, epoch, 0
        else:
            stalled += 1
        if name == 'skillopt':
            edit = read(stage / 'edits.json')['payload']
            for trial in candidates:
                if trial['variant'] != accepted_variant:
                    reason = ('Reconsider the edit scope using the following training-based diagnosis: '
                              + edit['diagnosis'][:600])
                    proposal = next(skill for label, skill in variants if label == trial['variant'])
                    if trial['variant'] == 'proposal' and 'edits' in edit:
                        proposal = json_text(edit['edits'])
                    rejected.append({'variant': trial['variant'], 'proposal': proposal,
                                     'gate': 'not selected', 'reason': reason})
            write(stage / 'rejected_buffer.json', rejected)
        record = {'round': epoch, 'accepted': accepted, 'accepted_variant': accepted_variant,
                  'previous_best_val': before, 'candidates': candidates, 'best_val': best_val,
                  'best_checkpoint': checkpoint, 'train': benchmark.metrics(train), 'wiki_cards': len(wiki)}
        write(stage / 'decision.json', record)
        (stage / 'SKILL.md').write_text(incumbent)
        records.append(record)
        if name == 'skillopt' and stalled >= skillopt.PATIENCE:
            break

    (root / 'SKILL.md').write_text(incumbent)
    write(root / 'selection.json', {'round': checkpoint, 'best_val': best_val, 'skill': incumbent,
                                     'initial_validation': initial_metrics})
    write(root / 'status.json', {'stage': 'test', 'selected_round': checkpoint})
    tests = await benchmark.phase(root / 'test', 'test', incumbent)
    summary = {'state': 'complete', 'benchmark': benchmark.name, 'method': name, 'smoke': smoke,
               'primary_metric': metric, 'initial_validation': initial_metrics, 'best_val': best_val,
               'best_checkpoint': checkpoint, 'rounds': records, 'test': benchmark.metrics(tests)}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'stage': 'complete', 'selected_round': checkpoint})
    return summary


async def run(args):
    output = args.output.resolve()
    queue = {'benchmarks': args.benchmarks, 'methods': args.methods, 'limit': args.limit, 'backend': args.backend}
    validate_manifest(output / 'queue.json', queue)
    client, budget = connect(args.backend)
    async with client:
        model = Inference(client, args.concurrency, args.backend, budget, args.episode_concurrency)
        await model.preflight()
        active = {}
        failures = {}
        results = {}
        initial_tasks = {}
        slots = asyncio.Semaphore(args.parallel_runs)
        write(output / 'scheduling.json', {'parallel_runs': args.parallel_runs,
                                          'request_limit': args.concurrency,
                                          'per_phase_episode_limit': model.episode_concurrency})

        def report(stage):
            write(output / 'status.json', {'stage': stage, 'active': active, 'failures': failures})
            write(output / 'results.json', results)

        async def initial(benchmark, location):
            validate_manifest(location / 'manifest.json', benchmark.manifest)
            rows = await benchmark.phase(location / 'initial_validation', 'val', '')
            return benchmark.metrics(rows)

        async def one(name, method):
            key = f'{name}/{method}'
            location = output / name
            async with slots:
                active[key] = 'initial_validation'
                report('running')
                try:
                    if name not in initial_tasks:
                        benchmark = Benchmark(name, model, args.limit)
                        initial_tasks[name] = (benchmark, asyncio.create_task(initial(benchmark, location)))
                    benchmark, initial_task = initial_tasks[name]
                    initial_metrics = await initial_task
                    active[key] = 'evolving'
                    report('running')
                    result = await run_method(benchmark, model, method, location / method,
                                              initial_metrics, args.limit is not None)
                    results.setdefault(name, {})[method] = result
                except Exception as error:
                    failures[key] = f'{type(error).__name__}: {error}'
                    logging.exception('Experiment %s failed', key)
                finally:
                    active.pop(key)
                    report('running')

        await asyncio.gather(*(one(name, method) for name in args.benchmarks for method in args.methods))
        if failures:
            report('failed')
            raise RuntimeError(f'{len(failures)} experiments failed, see status.json')
        write(output / 'summary.json', {'state': 'complete', 'results': results})
        report('complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', default=','.join(ADAPTERS))
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--backend', choices=ENDPOINTS, default='local')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--parallel-runs', type=int, default=1)
    parser.add_argument('--episode-concurrency', type=int)
    parser.add_argument('--limit', type=int, help='Smoke only. Restricts each split and method to one round.')
    args = parser.parse_args()
    args.benchmarks = args.benchmarks.split(',')
    args.methods = args.methods.split(',')
    for values, allowed in [(args.benchmarks, ADAPTERS), (args.methods, METHODS)]:
        if not values or set(values) - allowed.keys() or len(set(values)) != len(values):
            parser.error(f'Choose unique values from {", ".join(allowed)}')
    for value in (args.concurrency, args.parallel_runs, args.episode_concurrency, args.limit):
        if value is not None and value < 1:
            parser.error('Concurrency, parallel runs and smoke limit must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args))


if __name__ == '__main__':
    main()

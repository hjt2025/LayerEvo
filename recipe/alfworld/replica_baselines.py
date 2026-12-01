"""Low-concurrency, paired baseline repeats on explicitly isolated GPU endpoints."""

import argparse
import asyncio
import fcntl
import hashlib
import os
from pathlib import Path
import statistics
import time

from recipe.alfworld import arms, text_baseline
from recipe.alfworld.online_l1 import checked_record
from recipe.alfworld.baseline_capacity import EpisodeAdmission
from recipe.alfworld.protocol import OBSERVATION_TEMPLATE, PROTOCOL_VERSION
from recipe.agent_benchmarks.run_suite import read, write


def compare(root):
    with (root / 'comparison.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        groups = {group: read(root / group / 'summary.json')
            for group in ['dual4090d', 'single4090'] if (root / group / 'summary.json').exists()}
        result = {'complete': len(groups) == 2, 'groups': groups}
        if len(groups) == 2:
            result['dual_minus_single_percentage_points'] = (
                groups['dual4090d']['mean_accuracy'] - groups['single4090']['mean_accuracy']) * 100
            result['paired_passed_differences'] = [a['passed'] - b['passed'] for a, b in zip(
                groups['dual4090d']['runs'], groups['single4090']['runs'])]
        write(root / 'comparison.json', result)


async def run(root, group, base_url, seeds=(6000, 6001, 6002), concurrency=2, adaptive=False):
    folder = root / group
    folder.mkdir(parents=True, exist_ok=True)
    state = {**arms.RAW, 'omit_initial_skill': True}
    manifest = {'group': group, 'base_url': base_url, 'paired_seeds': list(seeds),
        'adaptive_concurrency': adaptive,
        'concurrency': concurrency, 'test_tasks': 134, 'initial_skill': None, 'evolved_layers': [],
        'protocol_version': PROTOCOL_VERSION, 'temperature': arms.TEMPERATURE, 'thinking': False,
        'max_environment_calls': 50, 'max_output_tokens': 4096, 'samples_per_task': 1,
        'prompt_sha256': hashlib.sha256(arms.system_prompt(False).encode()).hexdigest(),
        'observation_template_sha256': hashlib.sha256(OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'api_enabled': False, 'fallback_to_other_group': False,
        'hardware': ['local RTX4090D', 'lab RTX4090D'] if group == 'dual4090d' else ['cloud RTX4090'],
        'scope': 'comparison of current deployments under shared background load',
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [
            Path('recipe/alfworld/text_baseline.py'), Path('recipe/alfworld/protocol.py'),
            Path('recipe/agent_benchmarks/provider.py'), Path('recipe/math_evolution/dual_proxy.py')]},
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    checked_record(folder / 'manifest.json', manifest)
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = base_url
    runs = []
    for index, seed in enumerate(seeds, 1):
        output = folder / f'run{index:02d}'
        record = output / 'result.json'
        if not record.exists():
            for attempt in range(1, 3):
                phase = output / f'attempt{attempt:02d}'
                status = {'state': 'running', 'run': index, 'total_runs': len(seeds),
                    'seed': seed, 'attempt': attempt, 'phase': str(phase), 'time': time.time()}
                write(folder / 'status.json', status)
                limiter = EpisodeAdmission(root / f'{group}_admission.json',
                    phase / 'episode_admission.json', concurrency) if adaptive else None
                if limiter:
                    limiter.start()
                    await limiter.refresh()
                try:
                    await text_baseline.evaluate(phase, concurrency=concurrency, shared=True,
                        split='test', samples_per_task=1, max_output_tokens=4096, seed=seed, state=state,
                        **({'episode_limiter': limiter} if limiter else {}))
                finally:
                    if limiter:
                        await limiter.stop()
                summary = read(phase / 'summary.json')
                if summary.get('errors'):
                    continue  # Preserve the failed whole phase; replay all 134, never selected questions.
                if summary.get('state') != 'complete' or summary.get('total') != 134:
                    raise ValueError('Baseline requires all 134 test tasks')
                write(record, {'run': index, 'seed': seed, 'passed': summary['passed'],
                    'total': 134, 'accuracy': summary['accuracy'], 'source': str(phase)})
                break
            if not record.exists():
                write(folder / 'status.json', {**status, 'state': 'failed_infrastructure_replay_limit'})
                return
        runs.append(read(record))
        write(folder / 'progress.json', {'completed_runs': len(runs), 'total_runs': len(seeds), 'runs': runs})
    values = [row['accuracy'] for row in runs]
    summary = {'state': 'complete', 'group': group, 'runs': runs,
        'mean_accuracy': statistics.mean(values), 'std_accuracy': statistics.stdev(values),
        'mean_passed': statistics.mean(row['passed'] for row in runs),
        'min_passed': min(row['passed'] for row in runs), 'max_passed': max(row['passed'] for row in runs)}
    write(folder / 'summary.json', summary)
    write(folder / 'status.json', {'state': 'complete', 'completed_runs': len(runs), 'time': time.time()})
    compare(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--group', choices=['dual4090d', 'single4090'], required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--concurrency', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f'{args.group}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(args.output.resolve(), args.group, args.base_url,
            concurrency=args.concurrency, adaptive=args.adaptive))


if __name__ == '__main__':
    main()

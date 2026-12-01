"""Paired repeats with the unmodified, vendored SkillOpt initial skill."""

import argparse
import asyncio
import fcntl
import hashlib
import os
from pathlib import Path
import statistics
import time

from recipe.alfworld import arms, text_baseline
from recipe.alfworld.baseline_capacity import EpisodeAdmission
from recipe.alfworld.online_l1 import checked_record
from recipe.agent_benchmarks.run_suite import read, write


async def run(root, baseline, base_url, admission_config, group='single4090'):
    if group not in {'single4090', 'dual4090d'}:
        raise ValueError('Choose an explicitly isolated GPU group')
    seeds = (6000, 6001, 6002)
    skill = text_baseline.initial_skill()
    skill_hash = hashlib.sha256(text_baseline.INITIAL_SKILL.read_bytes()).hexdigest()
    manifest = {'method': 'verbatim SkillOpt official initial skill; no evolution',
        'model': 'Qwen3.5-4B Instruct',
        'hardware': 'cloud RTX4090' if group == 'single4090' else ['local RTX4090D', 'lab RTX4090D'],
        'baseline': str(baseline),
        'base_url': base_url, 'admission_config': str(admission_config),
        'initial_skill_sha256': skill_hash, 'skill_source': read(text_baseline.INITIAL_SKILL.with_suffix('.source.json')),
        'paired_seeds': list(seeds), 'test_tasks': 134, 'samples_per_task': 1,
        'max_environment_calls': 50, 'max_output_tokens': 4096, 'temperature': arms.TEMPERATURE,
        'thinking': False, 'evolved_layers': [], 'training_tasks_used': 0,
        'prompt_sha256': hashlib.sha256(text_baseline.system_prompt(True).encode()).hexdigest(),
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            Path(__file__), Path(text_baseline.__file__), Path('recipe/alfworld/protocol.py')]}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    (root / 'official_skill.md').write_text(text_baseline.INITIAL_SKILL.read_text())
    assert skill
    while not (baseline / 'summary.json').exists():
        status = read(baseline / 'status.json') if (baseline / 'status.json').exists() else {}
        if status.get('state') == 'failed_infrastructure_replay_limit':
            write(root / 'status.json', {'state': 'failed_dependency', 'baseline': str(baseline)})
            return
        write(root / 'status.json', {'state': 'waiting_for_no_skill_baseline', 'baseline': str(baseline), 'time': time.time()})
        await asyncio.sleep(15)
    reference = read(baseline / 'summary.json')
    if reference.get('state') != 'complete' or [r['seed'] for r in reference['runs']] != list(seeds):
        raise ValueError('Expert comparison needs the three matching, clean baseline repeats')
    os.environ['LAYEREVO_INFERENCE_BASE_URL'] = base_url
    state = {**arms.RAW, 'omit_initial_skill': False}
    runs = []
    for index, seed in enumerate(seeds, 1):
        if hashlib.sha256(text_baseline.INITIAL_SKILL.read_bytes()).hexdigest() != skill_hash:
            raise ValueError('Official initial skill changed during the experiment')
        output = root / f'run{index:02d}'
        result = output / 'result.json'
        if not result.exists():
            for attempt in range(1, 3):
                phase = output / f'attempt{attempt:02d}'
                write(root / 'status.json', {'state': 'running', 'run': index, 'total_runs': 3,
                    'seed': seed, 'attempt': attempt, 'phase': str(phase), 'time': time.time()})
                limiter = EpisodeAdmission(admission_config, phase / 'episode_admission.json', 8)
                limiter.start()
                await limiter.refresh()
                try:
                    await text_baseline.evaluate(phase, concurrency=8, shared=True, split='test',
                        samples_per_task=1, max_output_tokens=4096, seed=seed, state=state,
                        episode_limiter=limiter)
                finally:
                    await limiter.stop()
                summary = read(phase / 'summary.json')
                if summary.get('errors'):
                    continue
                if summary.get('state') != 'complete' or summary.get('total') != 134:
                    raise ValueError('Expert baseline requires all 134 test questions')
                write(result, {'run': index, 'seed': seed, 'passed': summary['passed'],
                    'total': 134, 'accuracy': summary['accuracy'], 'source': str(phase)})
                break
            if not result.exists():
                write(root / 'status.json', {'state': 'failed_infrastructure_replay_limit', 'run': index})
                return
        runs.append(read(result))
        write(root / 'progress.json', {'completed_runs': len(runs), 'total_runs': 3, 'runs': runs})
    values = [r['accuracy'] for r in runs]
    paired = [a['passed'] - b['passed'] for a, b in zip(runs, reference['runs'])]
    write(root / 'summary.json', {'state': 'complete', 'runs': runs,
        'mean_accuracy': statistics.mean(values), 'std_accuracy': statistics.stdev(values),
        'mean_passed': statistics.mean(r['passed'] for r in runs),
        'baseline_mean_accuracy': reference['mean_accuracy'],
        'expert_minus_no_skill_percentage_points': (statistics.mean(values) - reference['mean_accuracy']) * 100,
        'paired_passed_differences': paired, 'initial_skill_sha256': skill_hash})
    write(root / 'status.json', {'state': 'complete', 'completed_runs': 3, 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--admission-config', type=Path, required=True)
    parser.add_argument('--group', choices=['single4090', 'dual4090d'], default='single4090')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(root, args.baseline.resolve(), args.base_url, args.admission_config.resolve(), args.group))


if __name__ == '__main__':
    main()

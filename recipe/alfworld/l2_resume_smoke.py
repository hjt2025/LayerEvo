"""Resume one pending episode from each L2 arm at a durable RL handoff."""

import argparse
import asyncio
from pathlib import Path
import subprocess
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.agent_benchmarks.run_suite import read, write
from recipe.environment_harness.runtime import trial
from recipe.math_evolution.dual_backend import DualBackend, REPO, REMOTE


def pending_episode(root):
    phase = root / read(root / 'status.json')['phase']
    descriptor = read(phase / 'input.json')
    tasks = {t.task_id: t for split in ['train', 'val'] for t in load_benchmark_tasks(split)}
    for task_id in descriptor['task_ids']:
        for sample in range(descriptor['samples']):
            path = phase / 'episodes' / f'{task_id.replace(":", "_")}_{sample:02d}.json'
            if not path.exists() or read(path).get('error'):
                task = tasks[task_id]
                spec = {'benchmark': 'alfworld', 'evaluation_split': task.split,
                    'merge_validation': True, 'task_id': task_id, 'seed': descriptor['seed'] + sample,
                    'mode': descriptor.get('mode', 'environment_optimization'), 'skill': descriptor['skill'],
                    'policy': {'base_url': descriptor['endpoint'], 'model': 'qwen3.5-4b'}}
                return phase, descriptor, task, sample, path, spec
    raise ValueError('Paused L2 phase has no pending episodes')


async def run(root, rl):
    write(root / 'status.json', {'state': 'running', 'stage': 'switch_to_l2', 'time': time.time()})
    write(rl / 'status.json', {'state': 'running', 'stage': 'l2_resume_smoke_before_final_test', 'time': time.time()})
    subprocess.run(['systemctl', '--user', 'stop', 'layerevo-mathrl-ray-head.service'], check=False)
    subprocess.run(['ssh', '-o', 'ConnectTimeout=15', REMOTE,
                    'systemctl --user stop layerevo-mathrl-ray-worker.service'], check=True)
    await DualBackend(root, tool_calling=True).ensure(None)
    disabled = root / 'disabled.json'; write(disabled, {'enabled': False})
    unit = Path.home() / '.config/systemd/user/layerevo-l2-dual4090d-proxy.service'
    unit.write_text(f'''[Unit]
Description=L2 dual4090D routing without API
[Service]
WorkingDirectory={REPO}
ExecStart={REPO}/.venv/bin/python -m recipe.math_evolution.dual_proxy --port 18093 --endpoints http://127.0.0.1:18090 http://127.0.0.1:18091 --replica-config {disabled} --supplement-config {disabled}
Restart=on-failure
RestartSec=5
''')
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'start', unit.name], check=True)
    results = []
    try:
        # Allow the local proxy to bind before the first worker's API call.
        await asyncio.sleep(2)
        for name in ['alfworld_l2_v10_envharness_two_stage_20261116', 'alfworld_l2_v20_align_20261116']:
            arm = REPO / 'runs' / name
            record = {'arm': str(arm)}
            try:
                phase, descriptor, task, sample, path, spec = pending_episode(arm)
                row = await asyncio.to_thread(trial, descriptor['candidate'], spec, timeout=600)
                if row.get('error') or not row.get('steps'):
                    raise RuntimeError('L2 worker did not complete a clean environment trajectory')
                row['sample'] = sample
                write(path, row)
                cached = [read(f) for f in (phase / 'episodes').glob('*.json') if not f.name.endswith('.attempt_errors.json')]
                clean = [r for r in cached if not r.get('error')]
                write(arm / 'status.json', {'phase': str(phase.relative_to(arm)), 'time': time.time(),
                    'completed': len(clean), 'total': len(descriptor['task_ids']) * descriptor['samples'],
                    'passed': sum(bool(r['success']) for r in clean), 'errors': 0,
                    'state': 'paused_after_resume_smoke'})
                record.update(passed=True, task_id=task.task_id, sample=sample,
                              environment_steps=len(row['steps']), task_solved=bool(row['success']))
            except Exception as error:
                record.update(passed=False, error=f'{type(error).__name__}: {error}')
            results.append(record)
            write(root / 'results.json', results)
    finally:
        subprocess.run(['systemctl', '--user', 'stop', unit.name], check=False)
        write(rl / 'status.json', {'state': 'running', 'stage': 'restore_rl_final_evaluation', 'time': time.time()})
    write(root / 'summary.json', {'state': 'complete', 'passed': all(r['passed'] for r in results),
        'arms': results, 'handoff': 'return to existing RL export and final evaluation; no training rollback'})
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rl-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(root, args.rl_root.resolve()))


if __name__ == '__main__':
    main()

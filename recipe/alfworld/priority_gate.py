"""Yield both training GPUs to a queued experiment at an arm boundary."""

import argparse
import asyncio
from pathlib import Path
import time

from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend


def epoch_intermission(job):
    root = job.parent
    control = root / 'priority_after_epoch3.json'
    if (not control.exists() or not (root / 'epoch03/result.json').exists()
            or (root / 'l1_intermission_complete.json').exists()):
        return False
    priority = Path(read(control)['priority_root'])
    write(priority / 'gate_entered.json', {'job': str(job), 'after_rl_epoch': 3, 'time': time.time()})
    write(root / 'status.json', {'state': 'waiting_for_l1', 'stage': 'intermission_after_epoch3',
        'priority_root': str(priority), 'time': time.time()})
    while not (priority / 'summary.json').exists():
        time.sleep(5)
    if read(priority / 'summary.json').get('state') != 'complete':
        raise RuntimeError('Priority L1 experiment did not finish cleanly')
    asyncio.run(DualBackend(root, tool_calling=True).stop())
    write(root / 'l1_intermission_complete.json', {'priority_root': str(priority), 'time': time.time()})
    write(root / 'status.json', {'state': 'running', 'stage': 'epoch_train', 'epoch': 4, 'time': time.time()})
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job.resolve()
    if epoch_intermission(job):
        return
    root = job.parents[2]
    control = root / 'priority_before_L2_history.json'
    if job.parents[1].name != 'L2_history' or not control.exists():
        return
    priority = Path(read(control)['priority_root'])
    write(priority / 'gate_entered.json', {'job': str(job), 'time': time.time()})
    while not (priority / 'summary.json').exists():
        time.sleep(5)
    if read(priority / 'status.json').get('state') != 'complete':
        raise RuntimeError('Priority experiment did not finish cleanly')
    # The priority evaluator has inference replicas resident on both GPUs.
    asyncio.run(DualBackend(root, tool_calling=True).stop())


if __name__ == '__main__':
    main()

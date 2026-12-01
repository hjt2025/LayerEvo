"""Release one pending 40-round OfficeQA arm whenever one watched benchmark task finishes."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from recipe.agent_benchmarks.run_suite import read, write

WATCHED_TASKS = [
    ('officeqa_v28', Path('/home/tsinghua/LayerEvo/runs/officeqa_l1_v28_20261128/summary.json')),
    ('spreadsheetbench_v26', Path('/home/tsinghua/LayerEvo/runs/spreadsheetbench_l1_v26_20261128/summary.json')),
    ('officeqa_v26', Path('/home/tsinghua/LayerEvo/runs/officeqa_l1_v26_20261128/summary.json')),
    ('spreadsheetbench_v28', Path('/home/tsinghua/LayerEvo/runs/spreadsheetbench_l1_v28_20261128/summary.json')),
]

RELEASE_QUEUE = [
    'layerevo-officeqa-v25-40rounds.service',
    'layerevo-officeqa-v24-40rounds.service',
    'layerevo-officeqa-v26-40rounds.service',
    'layerevo-officeqa-v28-40rounds.service',
]


def is_complete(summary_path: Path) -> bool:
    if not summary_path.exists():
        return False
    try:
        return read(summary_path).get('state') == 'complete'
    except (OSError, ValueError):
        return False


def start_unit(unit: str) -> None:
    subprocess.run(['systemctl', '--user', 'enable', '--now', unit], check=True)


def run(state_path: Path, poll_seconds: int = 30) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    if state_path.exists():
        state = read(state_path)
    else:
        state = {'completed_watched': [], 'released': [], 'releases': [], 'status': 'watching'}
    write(state_path, {**state, 'updated_at': time.time()})

    while len(state['released']) < len(RELEASE_QUEUE):
        newly_completed = [
            name for name, path in WATCHED_TASKS
            if name not in state['completed_watched'] and is_complete(path)
        ]
        for trigger in newly_completed:
            state['completed_watched'].append(trigger)
            pending = [u for u in RELEASE_QUEUE if u not in state['released']]
            if not pending:
                break
            unit = pending[0]
            print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] Watched task completed: {trigger} -> releasing {unit}', flush=True)
            start_unit(unit)
            state['released'].append(unit)
            state['releases'].append({'trigger': trigger, 'unit': unit, 'time': time.time()})
            state['updated_at'] = time.time()
            write(state_path, state)
        if len(state['released']) >= len(RELEASE_QUEUE):
            break
        state['updated_at'] = time.time()
        write(state_path, state)
        time.sleep(poll_seconds)

    state['status'] = 'complete'
    state['updated_at'] = time.time()
    write(state_path, state)
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] All {len(RELEASE_QUEUE)} queued 40-round tasks released.', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path,
                        default=Path('/home/tsinghua/LayerEvo/runs/officeqa_40rounds_20261125/auto_queue_state.json'))
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    lock_path = args.state.with_suffix('.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.state, args.poll_seconds)


if __name__ == '__main__':
    main()

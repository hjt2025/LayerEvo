"""Run a queued experiment after complete evaluation and service cleanup."""

import argparse
import json
from pathlib import Path
import subprocess
import time

from recipe.verl.after_train import write_status


def ready(previous, properties):
    status_path = previous / 'after_train_status.json'
    if not status_path.exists():
        return False
    status = json.loads(status_path.read_text())
    if status['stage'] == 'failed' or properties.get('ActiveState') == 'failed':
        raise RuntimeError('Previous evaluation failed; queued training will not take its GPUs')
    if status['stage'] != 'complete' or properties.get('ActiveState') in (
            'active', 'activating', 'deactivating'):
        return False
    if properties.get('Result') not in (None, '', 'success'):
        raise RuntimeError('Previous evaluation service did not exit successfully')
    summary = json.loads((previous / 'evaluation/summary.json').read_text())
    for metric, total in [('vrf', 200), ('soft', 2131), ('hard', 712)]:
        if summary[metric]['total'] != total:
            raise RuntimeError('Previous evaluation coverage is incomplete')
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', type=Path, required=True)
    args = parser.parse_args()
    queue = json.loads(args.queue.read_text())
    root, previous = Path(queue['root']), Path(queue['previous_root'])
    status_path = root / 'queue_status.json'
    try:
        while True:
            result = subprocess.run(['systemctl', '--user', 'show', queue['previous_service'],
                                     '-p', 'ActiveState', '-p', 'Result'],
                                    capture_output=True, text=True)
            properties = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            if ready(previous, properties):
                break
            write_status(status_path, 'waiting_for_previous_evaluation', previous_root=str(previous))
            time.sleep(30)
        write_status(status_path, 'running_next_experiment', command=queue['command'])
        subprocess.run(queue['command'], check=True)
        write_status(status_path, 'complete', summary=str(root / 'evaluation/summary.json'))
    except BaseException as error:
        write_status(status_path, 'failed', error=str(error))
        raise


if __name__ == '__main__':
    main()

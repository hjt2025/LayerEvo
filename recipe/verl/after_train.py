"""Attach a durable post-training command to an already running verl service."""

import argparse
import json
from pathlib import Path
import subprocess
import time


def write_status(path, stage, **extra):
    value = {'stage': stage, 'updated_at': time.time(), **extra}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def completed_step(root):
    step = 0
    path = root / 'metrics.jsonl'
    if path.exists():
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    step = max(step, int(json.loads(line)['step']))
    return step


def check_finished(root, expected, properties):
    if properties.get('ActiveState') == 'failed' or properties.get('Result') not in (None, '', 'success'):
        raise RuntimeError(f'Training did not exit successfully: {properties}')
    if properties.get('ExecMainStatus') not in (None, '', '0'):
        raise RuntimeError(f'Training returned a nonzero exit status: {properties}')
    metrics_source = root / 'metrics_source.json'
    if metrics_source.exists():
        source = json.loads(metrics_source.read_text())
        temporary = root / 'metrics.remote.jsonl'
        subprocess.run(['rsync', '-az', '--', source['remote_file'], str(temporary)], check=True)
        remote_step = 0
        with temporary.open() as handle:
            for line in handle:
                if line.strip():
                    remote_step = max(remote_step, int(json.loads(line)['step']))
        if remote_step > completed_step(root):
            temporary.replace(root / 'metrics.jsonl')
    if completed_step(root) != expected:
        raise RuntimeError(f'Training stopped before expected update {expected}')
    checkpoint = root / 'checkpoints' / f'global_step_{expected}' / 'actor'
    if not any(checkpoint.glob('model_world_size_*_rank_*.pt')):
        raise RuntimeError('Final checkpoint is missing on the local node')
    action = root / 'post_checkpoint_action.json'
    receipt = root / 'post_checkpoint_action_done.json'
    if action.exists() and not receipt.exists():
        request = json.loads(action.read_text())
        if request['at_step'] == expected:
            result = subprocess.run(request['command'], check=False)
            receipt.write_text(json.dumps({'step': expected, 'returncode': result.returncode,
                                           'time': time.time()}) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--service', required=True)
    parser.add_argument('--expected-step', type=int, required=True)
    parser.add_argument('--action', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    status = root / 'after_train_status.json'
    try:
        while True:
            result = subprocess.run(['systemctl', '--user', 'show', args.service,
                                     '-p', 'ActiveState', '-p', 'Result', '-p', 'ExecMainStatus'],
                                    capture_output=True, text=True)
            properties = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            if properties.get('ActiveState') not in ('active', 'activating', 'deactivating'):
                break
            write_status(status, 'waiting_for_training', completed_step=completed_step(root),
                         expected_step=args.expected_step, training_service=args.service)
            time.sleep(30)
        check_finished(root, args.expected_step, properties)
        command = json.loads(args.action.read_text())['command']
        write_status(status, 'running_evaluation', completed_step=args.expected_step, command=command)
        subprocess.run(command, check=True)
        write_status(status, 'complete', completed_step=args.expected_step,
                     evaluation_summary=str(root / 'evaluation' / 'summary.json'))
    except BaseException as error:
        write_status(status, 'failed', error=str(error))
        raise


if __name__ == '__main__':
    main()

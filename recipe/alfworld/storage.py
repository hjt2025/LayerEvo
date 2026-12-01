"""Bound debug logs and remove verified redundant experiment artifacts."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import time

LOG_LIMIT = 8 * 1024**2
LOG_TAIL = 256 * 1024


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def exported_checkpoint_is_redundant(job):
    if (job / 'preserve_checkpoints.json').exists():
        return False
    export = job / 'final_export/export.json'
    config = job / 'config.json'
    metrics = job / 'metrics.jsonl'
    if not all(path.is_file() for path in (export, config, metrics)):
        return False
    try:
        receipt = json.loads(export.read_text())
        adapter = Path(receipt['adapter']).resolve()
        adapter.relative_to((job / 'final_export').resolve())
        if not (adapter / 'adapter_config.json').is_file():
            return False
        if digest(adapter / 'adapter_model.safetensors') != receipt['weights_sha256']:
            return False
        expected = int(json.loads(config.read_text())['total_training_steps'])
        if expected < 1 or f'global_step_{expected}' not in Path(receipt['checkpoint']).parts:
            return False
        last = 0
        with metrics.open() as stream:
            for line in stream:
                if line.strip():
                    last = max(last, int(json.loads(line)['step']))
        return last >= expected
    except (OSError, KeyError, ValueError, TypeError):
        return False


def tree_bytes(path):
    total = 0
    for folder, _, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                target = Path(folder) / name
                if not target.is_symlink():
                    total += target.stat().st_size
            except OSError:
                pass
    return total


def _clean(root, all_runs=False):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError('Experiment root does not exist')
    changes = []
    for folder, dirs, files in os.walk(root, topdown=True, followlinks=False):
        path = Path(folder)
        # Every deletion is confined to the supplied experiment tree.
        dirs[:] = [name for name in dirs if not (path / name).is_symlink()]
        relative = path.relative_to(root)
        alfworld = any(part.startswith('alfworld') for part in relative.parts) or root.name.startswith('alfworld')
        selected = all_runs or alfworld
        if not selected and path != root:
            dirs[:] = []
            continue
        for name in list(dirs):
            candidate = path / name
            if name in ('calls', 'management_calls'):
                # Outside ALFWorld, exact captured contexts can be training data.
                # Keep those; ALFWorld attempt.json already stores the full actions.
                if alfworld and (path / 'attempt.json').is_file() and (path / 'result.json').is_file():
                    try:
                        attempt = json.loads((path / 'attempt.json').read_text())
                        result = json.loads((path / 'result.json').read_text())
                        safe = not result.get('error') and 'actions' in attempt
                        safe &= name != 'management_calls' or (path / 'management.jsonl').is_file()
                    except (OSError, ValueError):
                        safe = False
                    if safe:
                        size = tree_bytes(candidate)
                        shutil.rmtree(candidate)
                        changes.append({'path': str(candidate), 'bytes': size, 'reason': 'redundant cumulative call contexts; episode trace retained'})
                dirs.remove(name)
            elif name == 'checkpoints':
                if selected and exported_checkpoint_is_redundant(path):
                    size = tree_bytes(candidate)
                    shutil.rmtree(candidate)
                    changes.append({'path': str(candidate), 'bytes': size, 'reason': 'completed verl job; final adapter verified by SHA256, configs and metrics retained'})
                dirs.remove(name)
            elif name in ('source_snapshot', '__pycache__', '.git'):
                dirs.remove(name)
        for name in files:
            log = path / name
            if not selected or not name.endswith('.log') or log.is_symlink():
                continue
            try:
                before = log.stat()
                if not stat.S_ISREG(before.st_mode) or before.st_size <= LOG_LIMIT:
                    continue
                with log.open('r+b') as handle:
                    handle.seek(-LOG_TAIL, 2)
                    tail = handle.read(LOG_TAIL)
                    handle.seek(0)
                    handle.write(b'[Older debug output removed by authorized storage cleanup; key artifacts retained.]\n' + tail)
                    handle.truncate()
                changes.append({'path': str(log), 'bytes': before.st_size - log.stat().st_size,
                                'reason': 'bounded debug log, latest diagnostics retained'})
            except (FileNotFoundError, PermissionError):
                pass
    receipt = {'time': time.time(), 'root': str(root), 'changes': changes,
               'logical_bytes_removed': sum(row['bytes'] for row in changes),
               'free_bytes': shutil.disk_usage(root).free}
    if changes:
        with (root / 'storage_cleanup_history.jsonl').open('a') as handle:
            handle.write(json.dumps(receipt) + '\n')
    (root / 'storage_cleanup_latest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def clean(root, all_runs=False):
    root = Path(root).resolve()
    lock_root = root.parent if root.name.startswith('alfworld') else root
    with (lock_root / '.experiment_storage.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return _clean(root, all_runs=all_runs)


def require_space(root, minimum_gib=12):
    receipt = clean(Path(root).resolve().parents[0] if Path(root).name.startswith('alfworld') else root)
    if receipt['free_bytes'] < minimum_gib * 1024**3:
        raise RuntimeError(f'Disk guard: need {minimum_gib} GiB free before starting another phase')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--all-runs', action='store_true')
    args = parser.parse_args()
    result = clean(args.root, all_runs=args.all_runs)
    print(json.dumps({'removed_gib': round(result['logical_bytes_removed'] / 1024**3, 2),
                      'free_gib': round(result['free_bytes'] / 1024**3, 2),
                      'changes': len(result['changes'])}))


if __name__ == '__main__':
    main()

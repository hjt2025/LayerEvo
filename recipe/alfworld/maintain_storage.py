"""Periodic local runs cleanup and matching ALFWorld cleanup on the training node."""

import json
from pathlib import Path
import subprocess

from recipe.alfworld.storage import clean


def main():
    root = Path('/home/tsinghua/LayerEvo/runs')
    local = clean(root, all_runs=True)
    remote = 'tsinghua@219.223.185.205'
    # Export receipts let the second node verify the retained adapter before
    # removing its duplicated training checkpoints. Missing weights stay safe.
    for receipt in root.glob('alfworld*/**/final_export/export.json'):
        subprocess.run(['rsync', '-az', '--mkpath', str(receipt), f'{remote}:{receipt}'], check=True)
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', remote,
        'cd /home/tsinghua/LayerEvo && /home/tsinghua/LayerEvo/.venv/bin/python -m recipe.alfworld.storage --root /home/tsinghua/LayerEvo/runs'],
        capture_output=True, text=True, check=True)
    print(json.dumps({'local_removed_gib': round(local['logical_bytes_removed'] / 1024**3, 2),
                      'local_free_gib': round(local['free_bytes'] / 1024**3, 2),
                      'remote': result.stdout.strip()}))


if __name__ == '__main__':
    main()

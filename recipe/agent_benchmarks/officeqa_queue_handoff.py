"""Reload a changed queue only after the in-flight RL test has finished."""

import argparse
import subprocess
import time
from pathlib import Path

from recipe.agent_benchmarks.run_suite import read, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    summary = root / 'pure_l3_rl/test/summary.json'
    marker = root / 'reorder_handoff.json'
    if marker.exists():
        return
    while not (summary.exists() and read(summary).get('complete') and not read(summary).get('errors')):
        time.sleep(.2)
    subprocess.run(['systemctl', '--user', 'stop', 'layerevo-officeqa-combination-l3.service'], check=True)
    # The preceding process may have reached SFT preparation just after writing
    # the RL summary. Stop any SFT workers before releasing the GPUs to L1.
    active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                             'layerevo-math256-training-local.service']).returncode == 0
    if active:
        subprocess.run(['systemctl', '--user', 'stop', 'layerevo-math256-training-local.service'], check=True)
        subprocess.run(['ssh', '-o', 'ConnectTimeout=10', 'tsinghua@219.223.185.205',
            'systemctl --user stop layerevo-math256-training.service'], check=True)
    subprocess.run(['systemctl', '--user', 'start', 'layerevo-officeqa-combination-l3.service'], check=True)
    write(marker, {'time': time.time(), 'rl_test_preserved': read(summary),
                   'order': ['RL test complete', 'fixed L2 L1 epoch and test', 'SFT training and test']})


if __name__ == '__main__':
    main()

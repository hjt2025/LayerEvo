"""Alternate continuous L1/L2 epochs without score gates or champion rollback."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.officeqa_search_queue import adopt_raw_phase


def prepare(root, source):
    for layer in ['L1', 'L2']:
        output = root / layer.lower()
        manifest = read(source / 'manifest.json')
        manifest.update(evolution_layer=layer,
            layer=f'{layer} only; other layers and model weights unchanged',
            evolution_protocol='baseline reused in epoch1; subsequent epochs reroll current policy before unconditional update',
            selection='No score gate, no champion rollback; test is reporting only')
        if (output / 'manifest.json').exists() and read(output / 'manifest.json') != manifest:
            raise ValueError('Continuous on-policy protocol changed')
        write(output / 'manifest.json', manifest)
        if (source / 'adaptive_scheduling.json').exists():
            write(output / 'adaptive_scheduling.json', read(source / 'adaptive_scheduling.json'))
        adopt_raw_phase(source, output, 'baseline_train')
        adopt_raw_phase(source, output, 'paired_baseline_test')
        if not (output / 'baseline_train/summary.json').exists() or not (output / 'paired_baseline_test/summary.json').exists():
            raise ValueError('Require existing complete matched baselines; never recollect epoch1')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-source', type=Path, required=True)
    parser.add_argument('--wait-phase', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare(root, args.baseline_source.resolve())
    marker = root / 'handoff.json'
    if not marker.exists():
        while not (args.wait_phase / 'summary.json').exists():
            write(root / 'status.json', {'state': 'waiting_for_legacy_roll_completion',
                                        'phase': str(args.wait_phase), 'time': time.time()})
            time.sleep(5)
        subprocess.run(['systemctl', '--user', 'disable', '--now',
                        'layerevo-officeqa-layer-search-queue.service'], check=True)
        write(marker, {'time': time.time(), 'old_results_preserved': True,
                       'new_protocol': 'continuous on-policy; no best-candidate search'})
    cursor = root / 'cursor.json'
    state = read(cursor) if cursor.exists() else {'layer': 'L1', 'epochs': {'L1': 1, 'L2': 1}}
    while True:
        layer = state['layer']
        epoch = state['epochs'][layer]
        output = root / layer.lower()
        write(root / 'status.json', {'state': 'running', 'layer': layer, 'epoch': epoch,
                                    'time': time.time()})
        with (root / f'{layer.lower()}.log').open('a') as log:
            result = subprocess.run([sys.executable, '-u', '-m', 'recipe.agent_benchmarks.officeqa_onpolicy',
                '--output', str(output), '--layer', layer, '--epoch', str(epoch)],
                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{layer} epoch{epoch} failed; retry cached stage without rolling back policy')
        state['epochs'][layer] += 1
        state['layer'] = 'L2' if layer == 'L1' else 'L1'
        write(cursor, state)


if __name__ == '__main__':
    main()

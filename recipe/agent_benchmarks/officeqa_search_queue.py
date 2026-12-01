"""Alternate independent OfficeQA L1 and L2 search turns on the same two GPUs."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from recipe.agent_benchmarks.run_suite import read, write, runtime


def adopt_raw_phase(source_root, target_root, name):
    source, target = source_root / name, target_root / name
    if target.exists() or not (source / 'summary.json').exists():
        return
    config = read(source / 'run_config.json')
    left, right = read(source_root / 'manifest.json'), read(target_root / 'manifest.json')
    if (left['model'] != right['model'] or left['generation'] != right['generation']
            or left['budgets'] != right['budgets'] or left['benchmarks'] != right['benchmarks']
            or left['context_policy_version'] != right['context_policy_version']):
        raise ValueError('Cannot share baselines from different protocols')
    raw = {'skills': '', 'workflow': {}, 'adapter': None}
    if config['policy'] != raw or config['split'] != ('train' if name == 'baseline_train' else 'test'):
        raise ValueError('Only matching raw baselines may be reused')
    if (config['budgets'] != left['budgets'] or config['generation'] != left['generation']
            or set(config['ids']) != set(left['benchmarks']['officeqa'][config['split']])):
        raise ValueError('Phase protocol differs from its baseline manifest')
    summary = read(source / 'summary.json')
    if not summary['complete'] or summary['errors']:
        raise ValueError('Cannot reuse incomplete or erroneous baselines')
    rows = read(source / 'results.json')
    if {row['uid'] for row in rows} != set(config['ids']) or any(row['split'] != config['split'] for row in rows):
        raise ValueError('Baseline records do not match the phase partition')
    if any(row.get('execution_budgets') != config['budgets'] for row in rows):
        raise ValueError('Baseline contains mixed or unaudited execution budgets')
    temporary = target.with_name(name + '_adopting')
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary, copy_function=os.link)
    # Hard links preserve original records; replace only target-local metadata atomically.
    config['runtime_sha256'] = hashlib.sha256(runtime('officeqa', raw, target).to_yaml().encode()).hexdigest()
    write(temporary / 'run_config.json', config)
    write(temporary / 'reuse_provenance.json', {'source': str(source), 'model': left['model'],
          'generation': left['generation'], 'budgets': left['budgets'], 'split': config['split'],
          'scope': 'Matched raw baseline; test baseline is comparison only, never synthesis evidence',
          'records': len(rows), 'time': time.time()})
    temporary.rename(target)


def prepare_l2(l1, l2):
    l2.mkdir(parents=True, exist_ok=True)
    manifest = read(l1 / 'manifest.json')
    manifest['layer'] = 'L2 only; skills="", adapter=None; history_turns and loop_threshold'
    if (l2 / 'manifest.json').exists() and read(l2 / 'manifest.json') != manifest:
        raise ValueError('L2 search protocol changed')
    write(l2 / 'manifest.json', manifest)
    if (l1 / 'adaptive_scheduling.json').exists():
        write(l2 / 'adaptive_scheduling.json', read(l1 / 'adaptive_scheduling.json'))
    adopt_raw_phase(l1, l2, 'baseline_train')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--l1', type=Path, required=True)
    parser.add_argument('--l2', type=Path, required=True)
    parser.add_argument('--wait-phase', type=Path, required=True)
    args = parser.parse_args()
    root, l1, l2 = args.output.resolve(), args.l1.resolve(), args.l2.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = root / 'legacy_handoff.json'
    if not marker.exists():
        while not (args.wait_phase / 'summary.json').exists():
            write(root / 'status.json', {'state': 'waiting_for_current_L1_rollout',
                                         'phase': str(args.wait_phase), 'time': time.time()})
            time.sleep(5)
        subprocess.run(['systemctl', '--user', 'disable', '--now', 'layerevo-officeqa-l1-search.service'], check=True)
        # Resume from the last fully selected champion, then finish the interrupted iteration.
        if not (l1 / 'search_checkpoint.json').exists():
            history = read(l1 / 'train_history.json')
            current = int(args.wait_phase.parent.name.removeprefix('candidate'))
            history = [row for row in history if row['iteration'] < current]
            write(l1 / 'search_checkpoint.json', {'best': read(l1 / 'champion.json'), 'history': history,
                  'last_tested_rank': -1, 'next_iteration': current})
        write(marker, {'time': time.time(), 'policy': 'Independent layers; one search turn at a time; two GPUs per turn'})
    prepare_l2(l1, l2)
    state = read(root / 'cursor.json') if (root / 'cursor.json').exists() else {'next_layer': 'L2', 'turn': 1}
    terminal = ['improvement_confirmed', 'search_space_exhausted']
    while True:
        layer = state['next_layer']
        output, other = (l1, l2) if layer == 'L1' else (l2, l1)
        status = read(output / 'optimizer_status.json') if (output / 'optimizer_status.json').exists() else {}
        if status.get('state') not in terminal:
            adopt_raw_phase(other, output, 'paired_baseline_test')
            write(root / 'status.json', {'state': 'running', 'layer': layer, 'turn': state['turn'],
                  'output': str(output), 'time': time.time()})
            with (root / f'{layer.lower()}_turns.log').open('a') as log:
                result = subprocess.run([sys.executable, '-u', '-m', 'recipe.agent_benchmarks.optimize_officeqa_l1',
                    '--output', str(output), '--layer', layer, '--max-new-candidates', '1'],
                    stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                write(root / 'last_error.json', {'layer': layer, 'returncode': result.returncode, 'time': time.time()})
                # Preserve the cursor and checkpoint: the service retries the same interrupted turn.
                raise RuntimeError(f'{layer} search turn failed; resume from checkpoint')
        state = {'next_layer': 'L2' if layer == 'L1' else 'L1', 'turn': state['turn'] + 1}
        write(root / 'cursor.json', state)
        statuses = [read(p / 'optimizer_status.json').get('state')
                    if (p / 'optimizer_status.json').exists() else None for p in [l1, l2]]
        if all(value in terminal for value in statuses):
            write(root / 'status.json', {'state': 'finished', 'layers': statuses, 'time': time.time()})
            return


if __name__ == '__main__':
    main()

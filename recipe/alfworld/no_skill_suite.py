"""Repeat the complete evolution suite from the format-only, no-skill baseline."""

import argparse
import asyncio
import fcntl
import hashlib
import logging
from pathlib import Path
import shutil
import subprocess
import time

from recipe.alfworld import arms
from recipe.alfworld.extended import sequence, best_epoch
from recipe.alfworld.organization_evolution import evolve as evolve_organization
from recipe.alfworld.storage import clean
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend


async def disk_guard(root):
    while True:
        await asyncio.to_thread(clean, root.parent)
        local = shutil.disk_usage(root).free
        remote = int(await asyncio.to_thread(subprocess.check_output,
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'tsinghua@219.223.185.205',
             "python3 -c 'import shutil; print(shutil.disk_usage(\"/home/tsinghua/LayerEvo/runs\").free)'"], text=True))
        if min(local, remote) >= 12 * 1024**3:
            return
        write(root / 'status.json', {'state': 'waiting_for_disk_space', 'local_free': local,
                                     'remote_free': remote, 'required_gib': 12, 'time': time.time()})
        await asyncio.sleep(30)


async def run(root, wait_for, baseline):
    raw = {**arms.RAW, 'omit_initial_skill': True}
    manifest = {'experiment': 'complete no-initial-skill reproduction', 'wait_for': str(wait_for),
        'baseline_source': str(baseline), 'initial_skill': None, 'omit_initial_skill': True,
        'prompt_sha256': hashlib.sha256(arms.system_prompt(include_initial_skill=False).encode()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'epochs': {'L1': 6, 'L2_history': 6, 'L3_RL': 6, 'best_L1_then_L2_history': 6,
                   'best_L2_history_then_L1': 6, 'L2_organization': 6},
        'train_tasks': 39, 'samples_per_task': 8, 'test_tasks': 134, 'gpus': 2,
        'temperature': 1., 'thinking': False, 'max_environment_calls': 50,
        'max_action_tokens': 4096, 'on_policy': True, 'early_stopping': False,
        'selection': '134-test maximum, earliest epoch tie break; exploratory',
        'storage_policy': 'bounded logs, remove redundant captures and verified exported checkpoints; preserve full episode traces, policies, metrics and final adapters'}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('No-skill suite protocol changed')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    while not (wait_for / 'summary.json').exists():
        write(root / 'status.json', {'state': 'waiting_for_previous_experiments', 'source': str(wait_for), 'time': time.time()})
        await asyncio.sleep(15)
    reference = read(baseline / 'manifest.json')
    for key in ('prompt_sha256', 'split_sha256'):
        if manifest[key] != reference[key]:
            raise ValueError('No-skill baseline protocol mismatch: ' + key)
    baseline_result = read(baseline / 'summary.json')
    if baseline_result.get('errors') or baseline_result.get('total') != 134 or reference.get('initial_skill_sha256') is not None:
        raise ValueError('Require the full no-initial-skill baseline without infrastructure errors')
    guard = lambda: disk_guard(root)
    await guard()
    await DualBackend(root, tool_calling=True).ensure(None)
    write(root / 'status.json', {'state': 'running', 'stage': 'baseline_train', 'time': time.time()})
    await arms.sample(root / 'baseline_train', 'train', raw, 8)
    arms.validate_training_actions(root / 'baseline_train')
    results = {'baseline': baseline_result}
    for name, layer in [('L1', 'L1'), ('L2_history', 'L2')]:
        results[name] = await sequence(root, name, layer, raw, 6, phase_guard=guard,
                                      first_train_source=root / 'baseline_train')
        write(root / 'comparison.json', results)
    adapter = None
    records = []
    for epoch in range(1, 7):
        await guard()
        output = root / 'L3_RL' / f'epoch{epoch:02d}'
        descriptor = {'epoch': epoch, 'initial_adapter': adapter, 'omit_initial_skill': True}
        if (output / 'input.json').exists() and read(output / 'input.json') != descriptor:
            raise ValueError('No-skill RL adapter lineage changed')
        write(output / 'input.json', descriptor)
        write(root / 'status.json', {'state': 'running', 'arm': 'L3_RL', 'epoch': epoch, 'stage': 'train_and_test', 'time': time.time()})
        summary = await arms.rl(root, root, output=output, initial_adapter=adapter, omit_initial_skill=True)
        if summary.get('errors') or summary.get('total') != 134:
            raise ValueError('Incomplete no-skill RL evaluation')
        adapter = read(output / 'train/result.json')['adapter']
        records.append({'epoch': epoch, 'source': str(output), 'state': {**raw, 'adapter': adapter}, 'test': summary})
        write(root / 'L3_RL/epochs.json', records)
        results['L3_RL'] = records
        write(root / 'comparison.json', results)
    for fixed, layer, name in [('L1', 'L2', 'best_L1_then_L2_history'),
                               ('L2_history', 'L1', 'best_L2_history_then_L1')]:
        best = best_epoch(results[fixed])
        provenance = {'fixed_layer': fixed, 'selected_epoch': best['epoch'], 'selected_source': best['source'],
                      'initial_state': best['state'], 'test_selected_exploratory': True}
        if (root / name / 'selection.json').exists() and read(root / name / 'selection.json') != provenance:
            raise ValueError('Cross-arm parent changed')
        write(root / name / 'selection.json', provenance)
        results[name] = await sequence(root, name, layer, best['state'], 6, phase_guard=guard)
        write(root / 'comparison.json', results)
    initial = {**raw, 'workflow': {'organization_version': 1, 'organization': {}}}
    async def organization_update(layer, reflector, insights, output, current=None):
        epoch = int(output.name[-2:])
        history = [read(root / 'L2_organization' / f'epoch{previous:02d}/organization_update.json')['plan']
                   for previous in range(1, epoch)]
        return await evolve_organization(reflector, insights, current, output, history=history)
    results['L2_organization'] = await sequence(root, 'L2_organization', 'L2', initial, 6,
                                               evolve_fn=organization_update, phase_guard=guard)
    write(root / 'comparison.json', results)
    write(root / 'summary.json', {'state': 'complete', 'results': results, 'epochs': manifest['epochs']})
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})
    await asyncio.to_thread(clean, root)


def main():
    logging.getLogger().setLevel(logging.WARNING)
    for logger in ('LiteLLM', 'httpx', 'httpcore'):
        logging.getLogger(logger).setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    for name in ['output', 'wait-for', 'baseline']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.wait_for.resolve(), args.baseline.resolve()))


if __name__ == '__main__':
    main()

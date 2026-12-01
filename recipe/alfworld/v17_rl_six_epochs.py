"""Continue the existing GRPO lineage through six epochs and compare epoch checkpoints."""

import argparse
import asyncio
import fcntl
from pathlib import Path
import time

from recipe.alfworld import arms
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.alfworld.test_gate_l1 import test_score
from recipe.agent_benchmarks.officeqa_combination_l3 import command
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend, REPO, REMOTE, ENV


def continuation_config(parent):
    config = read(parent / 'L3_RL/train/config.json')
    if config['total_training_steps'] != 57 or config['world_size'] != 2:
        raise ValueError('Expected the existing 57-step dual-GPU first epoch')
    result = {**config, 'total_epochs': 6, 'total_training_steps': 342,
        'save_freq': 57, 'max_actor_ckpt_to_keep': 6}
    if (parent / 'summary.json').exists() and not (parent / 'L3_RL/train/checkpoints/global_step_57').exists():
        first = read(parent / 'summary.json')
        if not first.get('adapter'):
            raise ValueError('Missing both original checkpoint and trained epoch-1 adapter')
        result.update(initial_adapter=first['adapter'], total_epochs=5, total_training_steps=285,
                      completed_epochs_before_job=1)
    return result


def best_epoch(rows):
    if {row['epoch'] for row in rows} != set(range(1, 7)) or len(rows) != 6:
        raise ValueError('Evaluate all six distinct epochs before selecting')
    for row in rows:
        test_score(row['test'])
    return max(rows, key=lambda row: (row['test']['passed'], -row['epoch']))


async def run(root, parent):
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    train = root / 'train'
    config = continuation_config(parent)
    overrides = root / 'training_overrides.json'
    if overrides.exists():
        changes = read(overrides)
        if set(changes) - {'max_context', 'max_response_length', 'enable_activation_offload',
                           'activation_offload_backend', 'save_freq'}:
            raise ValueError('Only trajectory length and activation offload may be overridden')
        config.update(changes)
    write(train / 'config.json', config)
    write(train / 'preserve_checkpoints.json', {'reason': 'all epoch checkpoints required for pending evaluation'})
    weights_only = bool(config.get('completed_epochs_before_job'))
    write(root / 'manifest.json', {'parent': str(parent), 'total_epochs': 6,
        'resume_step': 57, 'total_steps': 342, 'additional_steps': 285,
        'resume': 'epoch-1 LoRA weights; optimizer/scheduler reset because native checkpoint was cleaned' if weights_only else
                  'native model, optimizer, scheduler and dataloader checkpoint',
        'selection': 'immediate 134-task test after each epoch; highest score; earliest epoch breaks ties',
        'evaluation_schedule': 'train one epoch, test, resume native checkpoint; full LR horizon preserved',
        'test_selected_exploratory': True, 'fixed_skill': str(parent / 'fixed_skill.md'),
        'training_length_overrides': read(overrides) if overrides.exists() else {},
        'scheduler_note': 'epoch 1 used the original 57-step horizon; resumed scheduler uses a 342-step horizon'})
    while not (parent / 'summary.json').exists():
        status = read(parent / 'status.json')
        if status['state'] == 'failed':
            raise RuntimeError('First-epoch job failed; refusing to skip it')
        write(root / 'status.json', {'state': 'waiting_for_epoch1', 'parent_status': status, 'time': time.time()})
        await asyncio.sleep(30)
    first = read(parent / 'summary.json')
    state = read(parent / 'selected_skill.json')['state']
    backend = DualBackend(root, tool_calling=True)
    checkpoints = train / 'checkpoints'
    if not (checkpoints / 'latest_checkpointed_iteration.txt').exists():
        old = parent / 'L3_RL/train/checkpoints/global_step_57'
        if not old.exists() and not weights_only:
            raise RuntimeError('First epoch checkpoint 57 is required for exact continuation')
        if weights_only:
            adapter = config['initial_adapter']
            await command(['rsync', '-az', '--mkpath', adapter + '/', f'{REMOTE}:{adapter}/'])
            write(root / 'resume_provenance.json', {'adapter': adapter, 'completed_epochs': 1,
                'optimizer_restored': False, 'reason': 'native checkpoint cleaned after epoch 1 export'})
        else:
            await command(['rsync', '-az', str(old), str(checkpoints) + '/'])
            await command(['rsync', '-az', f'{REMOTE}:{old}/', str(checkpoints / 'global_step_57') + '/'])
            write(root / 'resume_provenance.json', {'source': str(old), 'step': 57})
            (checkpoints / 'latest_checkpointed_iteration.txt').write_text('57\n')
    rows = [{'epoch': 1, 'step': 57, 'test': first['test'], 'adapter': first['adapter']}]
    for epoch in range(2, 7):
        folder = root / f'epoch{epoch:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        completed = folder / 'result.json'
        if completed.exists():
            row = read(completed)
            if row['epoch'] != epoch:
                raise ValueError('Epoch result belongs to another checkpoint')
            test_score(row['test'])
            rows.append(row)
            continue
        checkpoint_step = 57 * (epoch - 1 if weights_only else epoch)
        checkpoint = train / f'checkpoints/global_step_{checkpoint_step}'
        if not checkpoint.exists():
            await disk_guard(root)
            write(train / 'config.json', {**config, 'stop_after_step': checkpoint_step})
            await backend.stop()
            write(root / 'status.json', {'state': 'running', 'stage': 'epoch_train', 'epoch': epoch,
                'target_step': checkpoint_step, 'time': time.time()})
            try:
                await command(['bash', str(REPO / 'recipe/verl/run_dual_job.sh'), str(train)], train / 'train.log')
            except Exception:
                await backend.ensure(None)
                raise
        export = folder / 'export'
        if not (export / 'export.json').exists():
            await command([str(ENV / 'bin/python'), '-m', 'recipe.verl.export_adapter',
                '--checkpoint', str(checkpoint / 'actor'),
                '--output', str(export), '--base-model', config['base_model'], '--exclude-modules', '.*visual.*'],
                folder / 'export.log')
        adapter = read(export / 'export.json')['adapter']
        await backend.ensure(adapter)
        write(root / 'status.json', {'state': 'running', 'stage': 'epoch_test', 'epoch': epoch, 'time': time.time()})
        test = await arms.sample(folder / 'test', 'test', {**state, 'adapter': adapter}, 1)
        test_score(test)
        row = {'epoch': epoch, 'step': epoch * 57, 'test': test, 'adapter': adapter}
        write(completed, row)
        rows.append(row)
        write(root / 'epoch_results.json', rows)
    write(train / 'result.json', {'completed_step': 342, 'total_epochs': 6})
    selected = best_epoch(rows)
    await backend.ensure(selected['adapter'])
    result = {'state': 'complete', 'epochs': rows, 'selected_epoch': selected['epoch'],
        'adapter': selected['adapter'], 'test': selected['test'], 'before_rl': first['before_rl'],
        'test_selected_exploratory': True}
    write(root / 'summary.json', result)
    write(root / 'status.json', {'state': 'complete', 'selected_epoch': selected['epoch'], 'time': time.time()})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        asyncio.run(run(root, args.parent.resolve()))
    except Exception as error:
        write(root / 'status.json', {'state': 'failed', 'error': str(error), 'time': time.time()})
        raise


if __name__ == '__main__':
    main()

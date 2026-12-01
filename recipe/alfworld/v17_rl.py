"""Prepare GRPO on the retained v1.7 skill; start only after the L1 queue drains."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import time

from recipe.alfworld import arms
from recipe.alfworld.grpo_adapter import load_training_rows, runtime_prompt
from recipe.alfworld.merged_test_gate_l1 import training_tasks
from recipe.alfworld.online_l1 import checked_record
from recipe.alfworld.test_gate_l1 import test_score
from recipe.agent_benchmarks.officeqa_combination_l3 import command
from recipe.agent_benchmarks.provider import MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend, REPO, REMOTE


def pending_experiments(registry):
    pending = []
    for version, folder in read(registry)['experiments'].items():
        path = Path(folder) / 'status.json'
        state = read(path).get('state') if path.exists() else None
        if state not in {'complete', 'superseded', 'cancelled'}:
            pending.append(version)
    return pending


def selected_state(source):
    manifest, summary = read(source / 'manifest.json'), read(source / 'summary.json')
    if manifest.get('version') != 'v1.7' or summary.get('state') != 'complete':
        raise ValueError('RL requires completed v1.7')
    state = deepcopy(summary['selected_state'])
    score = test_score(summary['test'])
    if (score != summary['selected_test_score'] or not state['skills']
            or state['adapter'] or state['workflow'] or not state.get('omit_initial_skill')):
        raise ValueError('Use retained v1.7 skill with raw weights and no L2/expert skill')
    matches = [row['epoch'] for row in summary['epochs'] if row['accepted']
        and row['test']['passed'] == score and row['state']['skills'] == state['skills']]
    if not matches:
        raise ValueError('Selected skill has no accepted source epoch')
    return state, min(matches), score


def prepare(root, source, registry):
    state, epoch, score = selected_state(source)
    train = root / 'L3_RL/train'
    environment = {'training_splits': ['train', 'val'], 'omit_initial_skill': True,
        'fixed_skills': state['skills'], 'fixed_workflow': {}, 'terminal_decision_only': False,
        'catalog_path': str((train / 'catalog.json').resolve()),
        'sampling': {'temperature': 1., 'top_p': 1., 'top_k': 40, 'presence_penalty': 2.}}
    games, rows = [], []
    phase = source / 'L1/epoch01/train'
    for task in training_tasks():
        observation = read(phase / 'tasks' / task.task_id.replace(':', '_') /
            'sample01/initial_observation.json')['observation']
        games.append({'task_id': task.task_id, 'game_file': task.game_file, 'observation': observation})
        rows.append({'task_id': task.task_id, 'prompt': [
            {'role': 'system', 'content': runtime_prompt(environment)},
            {'role': 'user', 'content': observation}]})
    checked_record(train / 'catalog.json', games)
    data = train / 'train.jsonl'
    content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    if data.exists() and data.read_text() != content:
        raise ValueError('Prepared RL prompts changed')
    data.write_text(content)
    config = {'adapter_module': 'recipe.alfworld.grpo_adapter', 'base_model': MODEL,
        'initial_adapter': None, 'world_size': 2, 'train_batch_size': 1, 'train': str(data.resolve()),
        'environment_config': environment, 'max_context': 32768, 'max_action_tokens': 4096,
        'max_rounds': 50, 'max_prompt_length': 8192, 'max_response_length': 24576,
        'total_training_steps': 57, 'learning_rate': 1e-6, 'beta': .02,
        'lora_target_modules': 'all-linear', 'seed': arms.SEED,
        'ray_address': '219.223.187.24:6392', 'save_freq': 5,
        'project_name': 'layerevo_alfworld_v17_grpo', 'reward_mode': 'native_success'}
    checked_record(train / 'config.json', config)
    load_training_rows(config)
    manifest = {'source': str(source), 'source_epoch': epoch, 'source_score': score,
        'source_summary_sha256': hashlib.sha256((source / 'summary.json').read_bytes()).hexdigest(),
        'fixed_state': state, 'registry': str(registry), 'training_tasks': 57, 'test_tasks': 134,
        'epochs': 1, 'steps': 57, 'generations_per_task': 8, 'planned_episodes': 456,
        'reward': 'native environment success 1; otherwise 0', 'loss_scope': 'full trajectory assistant tokens; observations masked',
        'skill_updates': False, 'l2_updates': False, 'world_size': 2, 'api_enabled': False,
        'wait_for': 'all currently registered experiments, including future additions; ignore superseded/cancelled',
        'test_evaluation': 'full 134 after adapter export; same fixed skill',
        'config_sha256': hashlib.sha256((train / 'config.json').read_bytes()).hexdigest()}
    checked_record(root / 'manifest.json', manifest)
    checked_record(root / 'selected_skill.json', {'epoch': epoch, 'score': score, 'state': state})
    (root / 'fixed_skill.md').write_text(state['skills'] + '\n')
    return state


async def run(root, source, registry, prepare_only=False):
    state = prepare(root, source, registry)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    if prepare_only:
        write(root / 'status.json', {'state': 'prepared', 'training_started': False,
            'pending': pending_experiments(registry), 'time': time.time()})
        return
    while True:
        pending = pending_experiments(registry)
        if not pending:
            break
        write(root / 'status.json', {'state': 'waiting_for_all_experiments', 'pending': pending,
            'training_started': False, 'time': time.time()})
        await asyncio.sleep(30)
    output, train = root / 'L3_RL', root / 'L3_RL/train'
    backend = DualBackend(root, tool_calling=True)
    if not (train / 'result.json').exists():
        from recipe.alfworld.no_skill_suite import disk_guard
        await disk_guard(root)
        for folder in ['recipe/alfworld', 'recipe/agent_benchmarks', 'benchmarks/alfworld', 'data/alfworld']:
            await command(['rsync', '-az', '--exclude=__pycache__', str(REPO / folder) + '/',
                f'{REMOTE}:{REPO / folder}/'])
        if pending_experiments(registry):
            raise RuntimeError('New experiments appeared; training must wait')
        await backend.stop()
        write(root / 'status.json', {'state': 'running', 'stage': 'grpo_train', 'training_started': True, 'time': time.time()})
        try:
            await command(['bash', str(REPO / 'recipe/verl/run_dual_job.sh'), str(train)], train / 'train.log')
            adapter = None if (train / 'no_update.json').exists() else read(train / 'final_export/export.json')['adapter']
            write(train / 'result.json', {'adapter': adapter, 'updated': bool(adapter), 'epochs': 1,
                'training_tasks': 57, 'training_steps': 57, 'world_size': 2})
        except Exception:
            await backend.ensure(None)
            raise
    adapter = read(train / 'result.json')['adapter']
    await backend.ensure(adapter)
    write(root / 'status.json', {'state': 'running', 'stage': 'test', 'time': time.time()})
    test = await arms.sample(output / 'test', 'test', {**state, 'adapter': adapter}, 1)
    test_score(test)
    result = {'state': 'complete', 'test': test, 'adapter': adapter,
        'before_rl': read(root / 'selected_skill.json')['score'], 'fixed_skill_source': str(source)}
    write(root / 'summary.json', result)
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ['output', 'source', 'registry']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        asyncio.run(run(root, args.source.resolve(), args.registry.resolve(), args.prepare_only))
    except Exception as error:
        write(root / 'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}', 'time': time.time()})
        raise


if __name__ == '__main__': main()

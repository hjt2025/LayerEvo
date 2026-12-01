"""Sequential baseline train sampling and unseen evaluation on the original split."""

import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.provider import MODEL
from recipe.alfworld.text_baseline import INITIAL_SKILL, system_prompt
from recipe.alfworld.protocol import (
    API_MODEL, CONCURRENCY, MAX_ENV_STEPS, MAX_OUTPUT_TOKENS, SAMPLES_PER_TASK,
    OBSERVATION_TEMPLATE, PROTOCOL_VERSION, SEED, TEMPERATURE, TEST_TASKS, THINKING, TRAIN_TASKS,
)


def jobs(root):
    return [
        {'stage': 'baseline_train', 'split': 'train', 'tasks': TRAIN_TASKS, 'samples': SAMPLES_PER_TASK, 'trajectories': TRAIN_TASKS * SAMPLES_PER_TASK,
         'output': str(root / 'baseline_train')},
        {'stage': 'baseline_test', 'split': 'test', 'tasks': TEST_TASKS, 'samples': 1, 'trajectories': TEST_TASKS,
         'output': str(root / 'baseline_test')},
    ]


def command(job):
    return [sys.executable, '-u', '-m', 'recipe.alfworld.text_baseline',
        '--output', job['output'], '--split', job['split'], '--samples-per-task', str(job['samples']),
        '--concurrency', str(CONCURRENCY), '--max-output-tokens', str(MAX_OUTPUT_TOKENS), '--seed', str(SEED),
        *(['--shared-replicas'] if job['split'] == 'test' else [])]


def validate_training_actions(root):
    import json
    from collections import Counter

    files = sorted(root.glob('tasks/*/sample*/attempt.json')) or sorted(root.glob('tasks/*/attempt.json'))
    actions = Counter(step.get('action', '') for path in files
                      for step in json.loads(path.read_text()).get('actions', []))
    audit = {'trajectories': len(files), 'actions': dict(actions),
             'total_steps': sum(actions.values()), 'unique_actions': len(actions)}
    write(root / 'action_audit.json', audit)
    if not files or not actions:
        raise ValueError('No recorded training actions; refusing to trust summary metadata alone')
    if sum(actions.values()) >= 50 and len(files) >= 6 and set(actions) <= {'look', '', 'inventory'}:
        raise ValueError('ALFWorld action collapse: no task-directed action across training trajectories; '
                         'inspect the prompt and model transport before running evolution or held-out tests')
    return audit


def run(root, preflight_source=None):
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = jobs(root)
    manifest = {'protocol_version': PROTOCOL_VERSION,
        'observation_template_sha256': hashlib.sha256(OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'model': MODEL, 'adapter': None, 'arms': ['baseline'], 'jobs': plan,
        'api_model': API_MODEL, 'baseline_skill': 'Verbatim SkillOpt official initial skill',
        'initial_skill_sha256': hashlib.sha256(INITIAL_SKILL.read_bytes()).hexdigest(),
        'prompt_sha256': hashlib.sha256(system_prompt().encode()).hexdigest(),
        'environment_calls_per_trajectory': MAX_ENV_STEPS, 'max_output_tokens': MAX_OUTPUT_TOKENS,
        'temperature': TEMPERATURE, 'thinking': THINKING, 'concurrency': CONCURRENCY, 'inference_gpus': 2,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'no_legal_action_list': False, 'no_expert_plan': True, 'no_extra_tools': True,
        'training_samples_are_independent': True, 'test_attempts_per_task': 1}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('Reproduction protocol changed; use a new output root')
    write(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return
    if preflight_source is not None:
        while not (preflight_source / 'summary.json').exists():
            write(root / 'status.json', {'state': 'waiting_for_train_preflight',
                                        'source': str(preflight_source), 'time': time.time()})
            time.sleep(5)
        preflight = read(preflight_source / 'summary.json')
        if preflight['errors'] or preflight['total'] != 6:
            raise ValueError('Six-task training preflight must finish without infrastructure errors')
        expected = hashlib.sha256(OBSERVATION_TEMPLATE.encode()).hexdigest()
        protocol = read(preflight_source / 'manifest.json')
        if (protocol.get('protocol_version') != PROTOCOL_VERSION
                or protocol.get('observation_template_sha256') != expected):
            raise ValueError('Training preflight used a different action transport')
        if validate_training_actions(preflight_source)['trajectories'] != 6:
            raise ValueError('Training preflight must contain all six actual trajectory records')
    summaries = {}
    for job in plan:
        write(root / 'status.json', {'state': 'running', **job, 'time': time.time()})
        subprocess.run(command(job), check=True)
        summary = read(Path(job['output']) / 'summary.json')
        if summary['errors']:
            raise ValueError('Baseline phase contains infrastructure errors; inspect its saved attempts')
        if job['split'] == 'train':
            validate_training_actions(Path(job['output']))
        summaries[job['stage']] = summary
        if summary['total'] != job['trajectories']:
            raise ValueError('Incomplete trajectory collection')
    errors = sum(summary['errors'] for summary in summaries.values())
    result = {'state': 'complete' if not errors else 'complete_with_infrastructure_errors',
              'results': summaries, 'errors': errors, 'time': time.time()}
    write(root / 'summary.json', result)
    write(root / 'status.json', result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight-source', type=Path)
    args = parser.parse_args()
    run(args.output.resolve(), args.preflight_source.resolve() if args.preflight_source else None)


if __name__ == '__main__':
    main()

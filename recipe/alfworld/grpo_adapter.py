"""Strict text ALFWorld GRPO: native success only, public admissible commands, no expert plans."""

from functools import lru_cache
import json
from pathlib import Path

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.alfworld.official_session import OfficialSession
from recipe.alfworld.text_baseline import system_prompt, extract_action, public_observation
from recipe.alfworld.protocol import MAX_ENV_STEPS, SAMPLES_PER_TASK


def runtime_prompt(config):
    if config.get('runtime_system_prompt') is not None:
        return config['runtime_system_prompt']
    prompt = system_prompt(include_initial_skill=not config.get('omit_initial_skill', False))
    if config.get('fixed_skills'):
        prompt += f"\nEvolved reusable rules:\n{config['fixed_skills']}\n"
    return prompt


def native_observation(row):
    observation = row.get('native_observation', row['observation'])
    cases = row.get('retrieved_cases', '')
    if not isinstance(observation, str) or not isinstance(cases, str) or observation + cases != row['observation']:
        raise ValueError('Pinned training prompt must equal native observation plus fixed retrieved cases')
    return observation


@lru_cache(maxsize=4)
def catalog(path, training_splits=('train',)):
    if training_splits not in {('train',), ('train', 'val')}:
        raise ValueError('RL training may use train or train+val, never test')
    rows = json.loads(Path(path).read_text())
    result = {row['task_id']: row for row in rows}
    allowed = {task.task_id: task.game_file for split in training_splits for task in load_benchmark_tasks(split)}
    if len(rows) != len(result) or len(result) != len(allowed) or {row['task_id']: row['game_file'] for row in rows} != allowed:
        raise ValueError('RL catalog must contain exactly the configured training games')
    return result


def load_training_rows(config):
    environment = config['environment_config']
    private = catalog(environment['catalog_path'], tuple(environment.get('training_splits', ['train'])))
    rows = [json.loads(line) for line in Path(config['train']).read_text().splitlines() if line.strip()]
    if len(rows) != len(private) or {row['task_id'] for row in rows} != set(private):
        raise ValueError('RL must use each configured training game exactly once')
    for row in rows:
        if set(row) != {'task_id', 'prompt'}:
            raise ValueError('No expert actions, labels or held-out data in RL prompts')
        expected = private.get(row['task_id'])
        if expected is not None:
            native_observation(expected)
        if expected is None or expected['task_id'] != row['task_id'] or row['prompt'] != [
            {'role': 'system', 'content': runtime_prompt(config['environment_config'])}, {'role': 'user', 'content': expected['observation']}]:
            raise ValueError('RL input must match the native training reset and unchanged base prompt')
    return rows


class TextEnvironment:
    def __init__(self, messages, config):
        private = catalog(config['catalog_path'], tuple(config.get('training_splits', ['train'])))
        if config.get('task_id'):
            row = private.get(config['task_id'])
        else:
            matching = [row for row in private.values() if row['observation'] == messages[-1]['content']]
            if len(matching) != 1:
                raise ValueError('Ambiguous native observations require private task routing metadata')
            row = matching[0]
        if row is None or messages != [{'role': 'system', 'content': runtime_prompt(config)},
                                      {'role': 'user', 'content': row['observation']}]:
            raise ValueError('RL episode is outside the training partition')
        self.windowed_rollout = config.get('terminal_decision_only', False)
        self.rollout_history_turns = config.get('fixed_workflow', {}).get('history_turns', 0)
        self.task_id = row['task_id']
        self.session = OfficialSession(row['game_file'])
        self.conversation = list(messages)
        self.done = self.truncated = False
        self.truncation_reason = None
        try:
            if public_observation(self.session, self.session.reset()) != native_observation(row):
                raise ValueError('Native reset differs from pinned training prompt')
        except Exception:
            self.session.close()
            raise

    def observe_generation(self, ids, budget, eos, stop_reason):
        # Do not award a successful-looking partial action after output truncation.
        if stop_reason in {'aborted', 'length', 'max_tokens'} or (len(ids) >= budget and ids[-1] != eos):
            self.mark_truncated('generation_limit')

    def mark_truncated(self, reason):
        self.truncated = True
        self.truncation_reason = self.truncation_reason or reason

    def step(self, response):
        observation, reward, self.done = self.session.step(extract_action(response, xml_only=True))
        observation = public_observation(self.session, observation)
        self.conversation.extend([{'role': 'assistant', 'content': response}, {'role': 'user', 'content': observation}])
        return {'done': self.done, 'observation': observation}

    def score(self):
        passed = self.done and self.session.won and not self.truncated
        return {'reward': float(passed), 'passed': bool(passed), 'env_steps': self.session.n_steps,
                'truncated': self.truncated,
                'reason': 'native_environment_success' if passed else self.truncation_reason or
                          ('environment_step_limit' if self.session.n_steps >= MAX_ENV_STEPS else 'native_environment_failure')}

    def close(self):
        self.session.close()


def create_environment(messages, config):
    return TextEnvironment(messages, config)


def training_metadata(config):
    environment = config.get('environment_config', {})
    splits = tuple(environment.get('training_splits', ['train']))
    count = len(catalog(environment['catalog_path'], splits))
    return {'heldout_used': False, 'reward': 'native won=1, otherwise0; no shaping or expert information',
        'max_env_steps': MAX_ENV_STEPS, 'trajectories_per_task': SAMPLES_PER_TASK, 'training_tasks': count,
        'training_splits': list(splits),
        'policy': 'fresh online GRPO; fixed L1/L2 from configuration',
        'observations_masked_from_loss': True,
        'fixed_skills': config.get('environment_config', {}).get('fixed_skills', ''),
        'fixed_workflow': config.get('environment_config', {}).get('fixed_workflow', {}),
        'loss_scope': 'terminal_decision' if config.get('environment_config', {}).get('terminal_decision_only') else 'full_trajectory',
        'initial_skill': None if config.get('environment_config', {}).get('omit_initial_skill') else 'SkillOpt initial skill'}

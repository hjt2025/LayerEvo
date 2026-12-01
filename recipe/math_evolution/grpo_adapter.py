"""Answer-isolated integer math environment for the common GRPO backend."""

from functools import lru_cache
import json
from pathlib import Path

from recipe.math_evolution.tasks import IntegerMathEvaluator


@lru_cache(maxsize=16)
def catalog(path):
    rows = json.loads(Path(path).read_text())
    result = {row['question']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate RL questions')
    return result


def load_training_rows(config):
    manifest = json.loads(Path(config['suite_manifest']).read_text())
    allowed, heldout = set(manifest['evolution_ids']), set(manifest['acceptance_ids'])
    for ids in manifest['aime_ids'].values():
        heldout.update(ids)
    with Path(config['train']).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    ids = [row['task_id'] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != allowed or set(ids) & heldout:
        raise ValueError('GRPO must use exactly the evolution split, never acceptance or AIME tasks')
    private = catalog(config['environment_config']['catalog_path'])
    for row in rows:
        if set(row) != {'task_id', 'prompt'}:
            raise ValueError('RL prompts must not include labels or teacher answers')
        messages = row['prompt']
        if [m['role'] for m in messages] != ['system', 'user']:
            raise ValueError('Expected the original system and question only')
        task = private.get(messages[-1]['content'])
        if task is None or task['task_id'] != row['task_id']:
            raise ValueError('RL question does not match the private evaluator catalog')
    return rows


class IntegerEnvironment:
    def __init__(self, messages, task):
        self.task_id, self.label = task['task_id'], task['label']
        self.conversation = list(messages)
        self.response = ''
        self.done = self.truncated = False

    def observe_generation(self, ids, budget, eos, stop_reason):
        end_tokens = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.truncated = stop_reason == 'aborted' or (len(ids) >= budget and ids[-1] not in end_tokens)

    def step(self, response):
        if self.done:
            raise RuntimeError('Math RL is a single solver call')
        self.response = response
        self.conversation.append({'role': 'assistant', 'content': response})
        self.done = True
        return {'done': True, 'observation': ''}

    def score(self):
        if not self.done:
            raise RuntimeError('Cannot score an unfinished response')
        prediction = IntegerMathEvaluator.extract_answer(self.response)
        passed = not self.truncated and bool(prediction) and int(prediction) == int(self.label)
        return {'reward': float(passed), 'passed': bool(passed), 'prediction': prediction,
                'truncated': self.truncated, 'reason': 'correct_integer' if passed else 'incorrect_or_incomplete'}

    def close(self):
        pass


def create_environment(messages, config):
    task = catalog(config['catalog_path']).get(messages[-1]['content'])
    if task is None:
        raise ValueError('Question is outside the evolution-only evaluator catalog')
    return IntegerEnvironment(messages, task)


def training_metadata(config):
    return {'heldout_used': False, 'reward': '1 for correct final integer and complete output; otherwise 0',
            'rollout_policy': 'fresh online GRPO samples at every optimizer update',
            'scope': 'underlying single solver call with current L1 prompt; L2 runs at acceptance/AIME evaluation',
            'labels_in_prompts': False}

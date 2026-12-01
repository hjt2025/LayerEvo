import asyncio
from types import SimpleNamespace

import pytest

from recipe.verl.episode import run_episode


class Tokenizer:
    eos_token_id = 126

    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        value = ''.join(f'<{m["role"]}>{m["content"]}~\n' for m in messages) + '<assistant>'
        return [ord(c) for c in value] if tokenize else value

    def encode(self, value, **kwargs):
        return [ord(c) for c in value]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i != 126)


@pytest.mark.parametrize('success_at,expected_rounds', [(1, 1), (3, 3), (99, 5)])
def test_async_episode_stops_at_output_or_five_actions_and_masks_feedback(tmp_path, success_at, expected_rounds):
    class Environment:
        rounds = 0
        closed = False
        task_id = 'training-task'

        def step(self, response):
            self.rounds += 1
            return {'done': self.rounds >= success_at, 'observation': 'runtime error: fix this'}

        def score(self):
            return {'reward': float(self.rounds >= success_at)}

        def close(self):
            self.closed = True

    environment = Environment()
    prefixes = []

    async def generate(ids, budget, request_id):
        prefixes.append(list(ids))
        return SimpleNamespace(token_ids=[97, 126], log_probs=[-0.2, -0.3],
                               extra_fields={'global_steps': 7})

    result = asyncio.run(run_episode([{'role': 'user', 'content': 'task'}], Tokenizer(), generate,
                                     lambda _: environment, tmp_path, max_context=2048))
    assert environment.rounds == expected_rounds and environment.closed
    assert result['extra_fields']['min_global_steps'] == 7
    assert result['extra_fields']['max_global_steps'] == 7
    assert result['reward_score'] == float(success_at <= 5)
    ids, mask, probabilities = (result[k] for k in ['response_ids', 'response_mask', 'response_logprobs'])
    assert len(ids) == len(mask) == len(probabilities)
    assert sum(mask) == 2 * expected_rounds
    for index, supervised in enumerate(mask):
        if not supervised:
            assert probabilities[index] == 0.0
    for prefix in prefixes:
        assert (result['prompt_ids'] + ids)[:len(prefix)] == prefix
    assert len(list(tmp_path.glob('*.json'))) == 1


def test_async_episode_aborts_infrastructure_errors_and_releases_environment(tmp_path):
    class Environment:
        closed = False

        def step(self, response):
            raise RuntimeError('Docker daemon unavailable')

        def close(self):
            self.closed = True

    environment = Environment()

    async def generate(ids, budget, request_id):
        return SimpleNamespace(token_ids=[97, 126], log_probs=[-0.2, -0.3])

    with pytest.raises(RuntimeError, match='Docker daemon'):
        asyncio.run(run_episode([{'role': 'user', 'content': 'task'}], Tokenizer(), generate,
                                lambda _: environment, tmp_path))
    assert environment.closed
    assert not list(tmp_path.glob('*.json'))


@pytest.mark.parametrize('context,response,reason', [(1024, 90, 'response_limit'), (100, 1024, 'context_limit')])
def test_budget_termination_is_recorded_and_reported_to_environment(tmp_path, context, response, reason):
    import json
    class Environment:
        truncated = False
        def step(self, text): return {'done': False, 'observation': 'x' * 200}
        def mark_truncated(self, why): self.truncated, self.reason = True, why
        def score(self): return {'reward': 0., 'truncated': self.truncated}
        def close(self): pass
    env = Environment()
    async def generate(ids, budget, request_id):
        return SimpleNamespace(token_ids=[97, 126], log_probs=[-.2, -.3])
    result = asyncio.run(run_episode([{'role': 'user', 'content': 'task'}], Tokenizer(), generate,
        lambda _: env, tmp_path, max_context=context, max_response_tokens=response))
    record = json.loads(next(tmp_path.glob('*.json')).read_text())
    assert env.truncated and env.reason == reason
    assert record['termination_reason'] == reason and record['score']['truncated']
    assert record['rounds'] == 1 and result['reward_score'] == 0.


def test_alfworld_generation_truncation_is_sticky_and_eos_at_budget_is_valid():
    from recipe.alfworld.grpo_adapter import TextEnvironment
    env = TextEnvironment.__new__(TextEnvironment)
    env.truncated, env.truncation_reason = False, None
    env.observe_generation([97, 126], 2, 126, 'stop')
    assert not env.truncated
    env.observe_generation([97, 98], 2, 126, 'length')
    env.observe_generation([97, 126], 20, 126, 'stop')
    assert env.truncated and env.truncation_reason == 'generation_limit'

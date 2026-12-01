import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import fixed_layers_rl as suite
from recipe.agent_benchmarks.run_suite import read, write
from recipe.verl.windowed_episode import run_windowed_episode, actor_context


@pytest.mark.asyncio
async def test_fixed_rl_arms_reset_weights_then_continue_six_rounds(tmp_path, monkeypatch):
    root, source = tmp_path / 'output', tmp_path / 'source'
    write(source / 'summary.json', {'state': 'complete'})
    for name in ['L1', 'L2_history']:
        state = {'skills': 'Evolved rules' if name == 'L1' else '',
                 'workflow': {'history_turns': 16} if name != 'L1' else {},
                 'adapter': None, 'omit_initial_skill': True}
        write(source / name / 'epochs.json', [{'epoch': 2, 'state': state, 'test': {'passed': 38 if name == 'L1' else 37}}])
    calls = []
    async def guard(root): pass
    async def rl(root, source, output=None, initial_adapter=None, fixed_state=None):
        name, epoch = output.parent.name, int(output.name[-2:])
        calls.append((name, epoch, initial_adapter))
        assert fixed_state['omit_initial_skill'] and fixed_state['adapter'] is None
        assert bool(fixed_state['skills']) == (name == 'L1')
        write(output / 'train/result.json', {'adapter': f'{name}_adapter{epoch}'})
        return {'total': 134, 'passed': 40, 'errors': 0}
    monkeypatch.setattr(suite, 'disk_guard', guard)
    monkeypatch.setattr(suite.arms, 'rl', rl)
    await suite.run(root, source)
    assert len(calls) == 12
    for name in ['L1', 'L2_history']:
        assert [(e, a) for n, e, a in calls if n == name] == [(1, None)] + [(e, f'{name}_adapter{e-1}') for e in range(2, 7)]
    assert read(root / 'status.json')['state'] == 'complete'


@pytest.mark.asyncio
async def test_windowed_loss_uses_exact_sampled_terminal_context_and_keeps_full_trace(tmp_path):
    class Tokenizer:
        eos_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            return [len(str(message['content'])) for message in messages]
        def decode(self, ids, **kwargs): return 'action'
    class Environment:
        rollout_history_turns = 1
        task_id = 'train:test'
        conversation = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'task'}]
        steps = 0
        def observe_generation(self, *args):pass
        def step(self, text):
            self.steps += 1
            self.conversation += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': f'observation{self.steps}'}]
            return {'done': self.steps == 4, 'observation': f'observation{self.steps}'}
        def score(self): return {'reward': 1.}
        def close(self): self.closed = True
    prompts = []
    async def generate(ids, budget, identifier):
        prompts.append(list(ids))
        return SimpleNamespace(token_ids=[11, 12], log_probs=[-.2, -.3], extra_fields={}, stop_reason='stop')
    env = Environment()
    result = await run_windowed_episode(list(env.conversation), Tokenizer(), generate, env, tmp_path, 32768, 4096, 50)
    assert result['prompt_ids'] == prompts[-1]
    assert result['response_ids'] == [11, 12] and result['response_logprobs'] == [-.2, -.3]
    assert result['response_mask'] == [1, 1] and result['reward_score'] == 1.
    assert len(prompts[-1]) == 4  # System + initial task + latest complete interaction.
    record = json.loads(next(tmp_path.glob('*.json')).read_text())
    assert record['rounds'] == 4 and record['generated_tokens'] == 8
    assert len(record['conversation']) == 10 and env.closed


def test_actor_context_extracts_ids_from_batch_encoding():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return {'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1]}
    messages = [{'role': 'system', 'content': 'format'}, {'role': 'user', 'content': 'task'}]
    assert actor_context(messages, Tokenizer(), 16, 100)[1] == [1, 2, 3]

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import officeqa_combination_l3 as queue
from recipe.agent_benchmarks.run_suite import read, write
from recipe.officeqa import grpo_adapter as adapter


def test_combination_keeps_exact_independent_policies(tmp_path):
    l1, l2 = tmp_path / 'l1.json', tmp_path / 'l2.json'
    write(l1, {'output_state': {'skills': 'original skill', 'workflow': {}, 'adapter': None}})
    write(l2, {'output_state': {'skills': '', 'workflow': {'history_turns': 16, 'loop_threshold': 5}, 'adapter': None}})
    assert queue.combined_policy(l1, l2) == {
        'skills': 'original skill', 'workflow': {'history_turns': 16, 'loop_threshold': 5}, 'adapter': None}
    write(l2, {'output_state': {'skills': '', 'workflow': {}, 'adapter': 'weights'}})
    with pytest.raises(ValueError):
        queue.combined_policy(l1, l2)


@pytest.mark.asyncio
async def test_combination_uses_distinct_seeds_and_reports_every_repeat(tmp_path, monkeypatch):
    write(tmp_path / 'adaptive_scheduling.json', {'enabled': True})
    seeds = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def phase(root, name, split, state, output, **kwargs):
        seeds.append(read(root / 'manifest.json')['generation']['seed'])
        assert state == {'skills': 's', 'workflow': {'history_turns': 16}, 'adapter': None}
        write(output / 'summary.json', {'passed': [31, 29, 34][len(seeds)-1], 'total': 172, 'errors': 0})
    monkeypatch.setattr(queue, 'DualBackend', Backend)
    monkeypatch.setattr(queue, 'phase', phase)
    await queue.combination(tmp_path, {'skills': 's', 'workflow': {'history_turns': 16}, 'adapter': None},
                            {'generation': {'seed': 6000}})
    comparison = read(tmp_path / 'combination/comparison.json')
    assert seeds == [6000, 6001, 6002]
    assert len(comparison['repeats']) == 3 and comparison['best']['passed'] == 34


def test_native_qwen_xml_and_numeric_parameter_types():
    tools = [{'function': {'name': 'Read', 'parameters': {'properties': {
        'file_path': {'type': 'string'}, 'offset': {'type': 'integer'}}}}}]
    call = adapter.parse_call('<function=Read>\n<parameter=file_path>\ntreasury_bulletin_2000_01.txt\n</parameter>'
                              '\n<parameter=offset>12</parameter>\n</function>', tools)
    assert call == {'name': 'Read', 'arguments': {'file_path': 'treasury_bulletin_2000_01.txt', 'offset': 12}}
    with pytest.raises(ValueError): adapter.parse_call('<function=Read>junk</function>', tools)


def test_rl_rewards_only_final_complete_train_answers_and_masks_tool_feedback(monkeypatch):
    question = SimpleNamespace(uid='train1', question='Private train question', answer='991234', tolerance=.01)
    monkeypatch.setattr(adapter, 'load_officeqa_questions', lambda split: [question])
    class Registry:
        def get_schemas(self): return []
        async def execute(self, name, arguments):
            assert name == 'Calculate' and arguments == {'expression': '1+2'}
            return SimpleNamespace(error=None, output='3')
    monkeypatch.setattr(adapter, '_build_tool_registry_from_config', lambda _: Registry())
    messages = [{'role': 'system', 'content': 'raw system'}, {'role': 'user', 'content': question.question}]
    env = adapter.create_environment(messages, {'system_prompt': 'raw system'})
    step = env.step('<tool_call>{"name":"Calculate","arguments":{"expression":"1+2"}}</tool_call>')
    assert not step['done'] and step['observation'][0]['role'] == 'tool'
    assert '991234' not in str(env.conversation)
    assert env.score()['reward'] == 0
    env.step('<FINAL_ANSWER>991234</FINAL_ANSWER>')
    assert env.score()['reward'] == 1
    env.truncated = True
    assert env.score()['reward'] == 0
    with pytest.raises(ValueError):
        adapter.create_environment([*messages[:-1], {'role': 'user', 'content': 'heldout question'}],
                                   {'system_prompt': 'raw system'})


def test_rl_loader_rejects_answers_and_missing_train_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, 'load_officeqa_questions', lambda split: [SimpleNamespace(uid='train1', question='q')])
    config = {'train': str(tmp_path / 'train.jsonl'), 'environment_config': {'system_prompt': 's'}}
    row = {'task_id': 'train1', 'prompt': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q'}]}
    write(Path(config['train']), row)
    # JSONL is one complete JSON object on each line.
    import json
    Path(config['train']).write_text(json.dumps(row) + '\n')
    assert adapter.load_training_rows(config) == [row]
    row['answer'] = '991234'
    Path(config['train']).write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='answers'): adapter.load_training_rows(config)


@pytest.mark.asyncio
async def test_queue_order_keeps_rl_and_sft_independent(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(queue, 'prepare', lambda *args: ({'combined': True}, {}))
    async def combination(*args): calls.append('combination')
    async def rl(root, *args):
        calls.append('rl')
        write(root / 'pure_l3_rl/test/summary.json', {'passed': 1})
    async def sft(root, *args):
        calls.append('sft')
        write(root / 'pure_l3_sft/test/summary.json', {'passed': 2})
    monkeypatch.setattr(queue, 'combination', combination)
    monkeypatch.setattr(queue, 'rl', rl)
    monkeypatch.setattr(queue, 'sft', sft)
    write(tmp_path / 'combination/comparison.json', {})
    await queue.run(tmp_path, tmp_path)
    assert calls == ['combination', 'rl', 'sft']
    assert queue.RAW == {'skills': '', 'workflow': {}, 'adapter': None}


@pytest.mark.asyncio
async def test_reordered_queue_waits_for_l1_before_starting_sft(tmp_path, monkeypatch):
    calls = []
    followup = tmp_path / 'l1'
    write(tmp_path / 'post_l3_queue.json', {'before_sft': True, 'output': str(followup)})
    write(tmp_path / 'combination/comparison.json', {})
    monkeypatch.setattr(queue, 'prepare', lambda *args: ({}, {}))
    async def combination(*args): calls.append('combination')
    async def rl(root, *args):
        calls.append('rl')
        write(root / 'pure_l3_rl/test/summary.json', {})
    async def wait(seconds):
        assert read(tmp_path / 'status.json')['state'] == 'waiting_for_l1'
        calls.append('l1')
        write(followup / 'epoch0001/complete.json', {'complete': True})
    async def sft(root, *args):
        assert (followup / 'epoch0001/complete.json').exists()
        calls.append('sft')
        write(root / 'pure_l3_sft/test/summary.json', {})
    monkeypatch.setattr(queue, 'combination', combination)
    monkeypatch.setattr(queue, 'rl', rl)
    monkeypatch.setattr(queue, 'sft', sft)
    monkeypatch.setattr(queue.asyncio, 'sleep', wait)
    await queue.run(tmp_path, tmp_path)
    assert calls == ['combination', 'rl', 'l1', 'sft']


@pytest.mark.asyncio
async def test_real_qwen_template_preserves_sampled_tool_calls_and_masks_only_feedback(tmp_path):
    from recipe.agent_benchmarks.provider import tokenizer
    from recipe.verl.episode import run_episode
    t = tokenizer()
    class Environment:
        tools = [{'type': 'function', 'function': {'name': 'Calculate', 'description': 'Numeric expression',
            'parameters': {'type': 'object', 'properties': {'expression': {'type': 'string'}}}}}]
        count = 0
        closed = False
        def step(self, response):
            self.count += 1
            if self.count == 1:
                assert '<function=Calculate>' in response
                return {'done': False, 'observation': [{'role': 'tool', 'content': '{"result":3}'}]}
            return {'done': True, 'observation': ''}
        def score(self): return {'reward': 1.}
        def close(self): self.closed = True
    env = Environment()
    prefixes = []
    chunks = [
        '<tool_call>\n<function=Calculate>\n<parameter=expression>1+2</parameter>\n</function>\n</tool_call>',
        '<FINAL_ANSWER>3</FINAL_ANSWER>',
    ]
    async def generate(ids, budget, request_id):
        prefixes.append(list(ids))
        ids = t.encode(chunks[len(prefixes)-1], add_special_tokens=False) + [t.eos_token_id]
        return SimpleNamespace(token_ids=ids, log_probs=[-.1]*len(ids))
    result = await run_episode([{'role': 'user', 'content': 'Calculate.'}], t, generate,
                               lambda _: env, tmp_path, max_context=4096)
    whole = result['prompt_ids'] + result['response_ids']
    assert '<function=example_function_name>' in t.decode(result['prompt_ids'])
    assert all(whole[:len(prefix)] == prefix for prefix in prefixes)
    feedback = t.decode([value for value, mask in zip(result['response_ids'], result['response_mask']) if not mask])
    assert '<tool_response>' in feedback and '{"result":3}' in feedback
    assert result['reward_score'] == 1 and env.closed and env.count == 2

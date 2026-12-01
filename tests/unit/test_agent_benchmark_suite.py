import json
from pathlib import Path

import pytest

from recipe.agent_benchmarks.provider import history_groups, tokenizer, ToolProvider
from recipe.agent_benchmarks.run_suite import validate_proposal
from recipe.agent_benchmarks.training import collect_examples, encode_step, template_messages
from layerevo.core.events import Message, ToolCall


@pytest.mark.asyncio
async def test_baseline_only_never_reflects_or_evolves(tmp_path, monkeypatch):
    from recipe.agent_benchmarks import run_suite as suite
    root, source = tmp_path / 'run', tmp_path / 'source'
    manifest = {'model': 'same', 'benchmarks': {'alfworld': {}}, 'split_sha256': {'alfworld': 'a'}}
    suite.write(root / 'manifest.json', manifest)
    suite.write(source / 'manifest.json', manifest)
    suite.write(source / 'alfworld/smoke/summary.json', {'complete': True, 'errors': 0})
    phases = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter=None): assert adapter is None
    async def phase(root, name, split, state, output, **kwargs):
        phases.append((split, state, output.name))
    monkeypatch.setattr(suite, 'DualBackend', Backend)
    monkeypatch.setattr(suite, 'phase', phase)
    monkeypatch.setattr(suite, 'comparison', lambda root: None)
    def unexpected(*args, **kwargs): raise AssertionError('Pure baseline cannot use reflection')
    monkeypatch.setattr(suite, 'ModelSelfReflector', unexpected)
    await suite.pipeline(root, smoke_source=source, baseline_only=True)
    assert phases == [('test', {'skills': '', 'workflow': {}, 'adapter': None}, 'baseline_test')]
    assert suite.read(root / 'status.json')['state'] == 'baseline_complete'


@pytest.mark.asyncio
@pytest.mark.parametrize('layer,has_data', [('L1', True), ('L2', True), ('L3', True), ('L3', False)])
async def test_single_layer_one_epoch_uses_only_requested_update(tmp_path, monkeypatch, layer, has_data):
    from recipe.agent_benchmarks import run_suite as suite
    from types import SimpleNamespace
    root, source = tmp_path / 'run', tmp_path / 'smoke'
    manifest = {'model': 'same', 'benchmarks': {'alfworld': {}}, 'split_sha256': {'alfworld': 'a'},
                'epochs': 1, 'fixed_layer': layer, 'baseline_enabled': False}
    suite.write(root / 'manifest.json', manifest)
    suite.write(source / 'manifest.json', manifest)
    suite.write(source / 'alfworld/smoke/summary.json', {'complete': True, 'errors': 0})
    phases, fits = [], []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter=None): pass
        async def fit(self, data, output):
            fits.append(data)
            return 'new-adapter'
    async def phase(root, name, split, state, output, **kwargs):
        phases.append((split, state.copy()))
    async def analyze(*args): return []
    async def ask(reflector, prompt, path, validate):
        payload = {'layer': layer, 'rationale': 'fixed',
                   **({'skills': 'new skill'} if layer == 'L1' else {'workflow': {'history_turns': 4}})}
        validate(payload)
        return payload
    monkeypatch.setattr(suite, 'DualBackend', Backend)
    monkeypatch.setattr(suite, 'phase', phase)
    monkeypatch.setattr(suite, 'analyze', analyze)
    monkeypatch.setattr(suite, 'ask', ask)
    monkeypatch.setattr(suite, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(suite, 'collect_examples', lambda *args: ([{'action': 1}] if has_data else [], {}))
    monkeypatch.setattr(suite, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: [1]))
    monkeypatch.setattr(suite, 'load_tasks', lambda *args: [1, 2])
    await suite.pipeline(root, smoke_source=source)
    status = suite.read(root / 'status.json')
    if not has_data:
        assert status['state'] == 'unavailable_no_sft_data'
        assert len(phases) == 1 and not fits
        assert not (root / 'alfworld/complete.json').exists()
        return
    assert status['state'] == 'complete' and status['epochs'] == 1
    assert [split for split, _ in phases] == ['train', 'test']
    final = phases[-1][1]
    assert final['skills'] == ('new skill' if layer == 'L1' else '')
    assert final['workflow'] == ({'history_turns': 4} if layer == 'L2' else {})
    assert final['adapter'] == ('new-adapter' if layer == 'L3' else None)
    assert bool(fits) == (layer == 'L3')
    assert not (root / 'alfworld/epoch2').exists()


@pytest.mark.asyncio
async def test_suite_finishes_each_benchmark_before_next_and_resets_weights(tmp_path, monkeypatch):
    from recipe.agent_benchmarks import run_suite as suite
    import benchmarks.officeqa.run as officeqa
    calls, weights = [], []
    manifest = {'model': 'same', 'benchmarks': {'officeqa': {}, 'alfworld': {}},
                'split_sha256': {'officeqa': 'a', 'alfworld': 'b'}}
    source, root = tmp_path / 'source', tmp_path / 'run'
    suite.write(source / 'manifest.json', manifest)
    suite.write(root / 'manifest.json', manifest)
    for name in manifest['benchmarks']:
        suite.write(source / name / 'smoke/summary.json', {'complete': True, 'errors': 0})
        for epoch in range(1, 4):
            suite.write(root / name / f'epoch{epoch}/outcome.json', {
                'state': {'skills': '', 'workflow': {}, 'adapter': name + '-adapter'},
                'summary': {'epoch': epoch}})
    class Backend:
        def __init__(self, *args, **kwargs):
            pass
        async def ensure(self, adapter=None):
            weights.append(adapter)
    async def phase(root, name, split, state, output, concurrency=8, **kwargs):
        calls.append((name, output.name, state['adapter'], concurrency))
    monkeypatch.setattr(suite, 'DualBackend', Backend)
    monkeypatch.setattr(suite, 'phase', phase)
    monkeypatch.setattr(suite, 'comparison', lambda root: None)
    monkeypatch.setattr(suite, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(officeqa, 'preflight', lambda: {'ready': True})
    await suite.pipeline(root, smoke_source=source, concurrency=32)
    assert calls == [('officeqa', 'baseline_test', None, 32),
                     ('officeqa', 'layerevo_test', 'officeqa-adapter', 32),
                     ('alfworld', 'baseline_test', None, 32),
                     ('alfworld', 'layerevo_test', 'alfworld-adapter', 32)]
    assert weights == [None, None, 'officeqa-adapter', None, 'alfworld-adapter']


def test_explicit_local_cost_overrides_legacy_price_estimate():
    from layerevo.core.events import Usage
    from layerevo.core.runloop import _estimate_cost
    assert _estimate_cost(Usage(input_tokens=2_000_000, cost_usd=0.0)) == 0.0
    assert _estimate_cost(Usage(input_tokens=1_000_000)) == 3.0
    assert _estimate_cost(Usage(input_tokens=1_000_000, cost_usd=0.25)) == 0.25


@pytest.mark.asyncio
async def test_local_provider_records_zero_api_cost(monkeypatch):
    from layerevo.core.events import ModelResponseEvent, Usage
    from layerevo.providers.litellm_provider import LiteLLMProvider
    async def complete(self, *args, **kwargs):
        return ModelResponseEvent(run_id='', step_id=0,
                                  content='answer', usage=Usage(input_tokens=100))
    monkeypatch.setattr(LiteLLMProvider, 'complete', complete)
    monkeypatch.setattr(ToolProvider, 'prepare_context',
                        lambda *args: ([], [], 100, 8192, []))
    response = await ToolProvider().complete([], [])
    assert response.usage.cost_usd == 0.0
    assert response.usage.input_tokens == 100


def test_context_window_preserves_task_and_complete_tool_groups():
    messages = [Message('system', 'system'), Message('user', 'task')]
    for i in range(5):
        messages += [Message('assistant', '', tool_calls=(ToolCall(str(i), 'Act', {'action': 'look'}),)),
                     Message('tool', 'observation', tool_call_id=str(i))]
    anchors, groups = history_groups(messages)
    kept = anchors + [m for group in groups[-2:] for m in group]
    assert [m.content for m in anchors] == ['system', 'task']
    assert [m.tool_call_id for m in kept if m.role == 'tool'] == ['3', '4']
    assert len([m for m in kept if m.role == 'assistant']) == 2


def test_larger_output_budget_reserves_room_in_fixed_context():
    provider = ToolProvider(max_tokens=8192)
    assert provider.kwargs['max_tokens'] == 8192
    assert provider.max_input_tokens == 24064
    assert provider.max_input_tokens + provider.kwargs['max_tokens'] + 512 == 32768


@pytest.mark.skipif(not Path('/home/tsinghua/LayerEvo/.models/Qwen3.5-4B/tokenizer_config.json').exists(),
                    reason='Local model tokenizer not installed')
def test_large_interaction_uses_available_output_room_without_losing_observations():
    provider = ToolProvider(max_tokens=8192)
    text = 'word ' * 26000
    messages = [Message('system', 'Use tools.'), Message('user', 'Read the table.'),
                Message('assistant', '', tool_calls=(ToolCall('a', 'Read', {'file_path': 'table'}),)),
                Message('tool', text, tool_call_id='a')]
    selected, public, count, budget, previews = provider.prepare_context(messages, [])
    assert provider.max_input_tokens < count < 30208
    assert 2048 <= budget < 8192 and count + budget + 512 == 32768
    assert previews == [] and selected[-1].content == text
    assert provider.kwargs['max_tokens'] == 8192  # A concurrent call retains its configured maximum.


@pytest.mark.skipif(not Path('/home/tsinghua/LayerEvo/.models/Qwen3.5-4B/tokenizer_config.json').exists(),
                    reason='Local model tokenizer not installed')
def test_oversized_parallel_tool_outputs_keep_ids_and_explicit_preview_notices():
    provider = ToolProvider(max_tokens=8192)
    text = ''.join(f'{i:010d},' for i in range(2000))
    calls = tuple(ToolCall(str(i), 'Read', {'file_path': f'table{i}'}) for i in range(4))
    messages = [Message('system', 'Use tools.'), Message('user', 'Compare tables.'),
                Message('assistant', '', tool_calls=calls)]
    messages += [Message('tool', text, tool_call_id=str(i)) for i in range(4)]
    selected, public, count, budget, previews = provider.prepare_context(messages, [])
    assert previews and count + budget + 512 <= 32768 and budget >= 2048
    assert [m.tool_call_id for m in selected if m.role == 'tool'] == ['0', '1', '2', '3']
    assert all(m.content == text for m in messages if m.role == 'tool')
    assert all('Tool output preview:' in m.content for m in selected
               if m.role == 'tool' and m.content != text)


def tool_record():
    return {'encoding': 'tool_step', 'messages': [
        {'role': 'system', 'content': 'Use Act.'}, {'role': 'user', 'content': 'Find apple.'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'a', 'type': 'function',
         'function': {'name': 'Act', 'arguments': '{"action":"look"}'}}]}],
        'tools': [{'type': 'function', 'function': {'name': 'Act', 'description': 'Interact',
                   'parameters': {'type': 'object', 'properties': {'action': {'type': 'string'}}}}}],
        'finish_reason': 'tool_calls'}


@pytest.mark.skipif(not Path('/home/tsinghua/LayerEvo/.models/Qwen3.5-4B/tokenizer_config.json').exists(),
                    reason='Local model tokenizer not installed')
def test_tool_supervision_includes_action_and_masks_actual_conditions():
    record = tool_record()
    tokens, labels = encode_step(tokenizer(), record)
    generated = [t for t in labels if t != -100]
    text = tokenizer().decode(generated)
    assert 'Act' in text and 'look' in text and '<tool_call>' in text
    assert len(generated) < len(tokens)
    assert record['messages'][-1]['tool_calls'][0]['function']['arguments'] == '{"action":"look"}'
    assert template_messages(record['messages'])[-1]['tool_calls'][0]['function']['arguments'] == {'action': 'look'}


def test_l2_schema_is_executable_and_rejects_unknown_operations():
    validate_proposal({'layer': 'L2', 'rationale': 'reduce repeats',
                       'workflow': {'history_turns': 16, 'loop_threshold': 5}}, ['L1', 'L2'])
    with pytest.raises(ValueError):
        validate_proposal({'layer': 'L2', 'rationale': 'x', 'workflow': {'unknown': True}}, ['L2'])
    with pytest.raises(ValueError):
        validate_proposal({'layer': 'L3', 'rationale': 'x'}, ['L1', 'L2'])


def test_sft_rejects_test_phases_and_incomplete_successful_episodes(tmp_path, monkeypatch):
    phase = tmp_path / 'roll'
    phase.mkdir()
    manifest = phase / 'run_config.json'
    manifest.write_text(json.dumps({'split': 'test', 'ids': ['a']}))
    with pytest.raises(ValueError, match='Held-out'):
        collect_examples([phase], None)
    manifest.write_text(json.dumps({'split': 'train', 'ids': ['a', 'b', 'c']}))
    monkeypatch.setattr('recipe.agent_benchmarks.training.encode_step',
                        lambda token, row, max_length: None if row.get('overlength') else ([1], [1]))
    for key, passed in [('a', True), ('b', True), ('c', False)]:
        folder = phase / 'tasks' / key
        (folder / 'calls').mkdir(parents=True)
        (folder / 'result.json').write_text(json.dumps({'uid': key, 'split': 'train',
                                                       'passed': passed, 'exit_reason': 'done'}))
        record = tool_record()
        (folder / 'calls/1.json').write_text(json.dumps(record))
        if key == 'b':
            (folder / 'calls/2.json').write_text(json.dumps({**record, 'overlength': True}))
    examples, report = collect_examples([phase], None)
    assert len(examples) == 1
    assert report['retained_episodes'] == 1
    assert report['excluded_episodes'][0]['task_id'] == 'b'

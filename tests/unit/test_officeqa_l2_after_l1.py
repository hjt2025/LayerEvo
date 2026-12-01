from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import officeqa_l2_after_l1 as runner
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
@pytest.mark.parametrize('history_turns', [16, 32])
async def test_l2_rerolls_updated_l1_and_changes_only_workflow(tmp_path, monkeypatch, history_turns):
    source, root = tmp_path / 'l1', tmp_path / 'l2'
    current = {'skills': 'Exact frozen L1 rules with Calculate and <FINAL_ANSWER> output.',
               'workflow': {'history_turns': 16, 'loop_threshold': 5}, 'adapter': None}
    write(source / 'epoch0001/complete.json', {'output_state': current})
    write(source / 'manifest.json', {'fixed_workflow': current['workflow']})
    write(source / 'adaptive_scheduling.json', {})
    write(source / 'epoch0001/test/results.json', [])
    events = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def phase(root, name, split, state, output, **kwargs):
        events.append(split)
        assert state['skills'] == current['skills'] and state['adapter'] is None
        if split == 'train': assert state == current
        else:
            assert (root / 'epoch0001/update.json').exists()
            assert state['workflow']['history_turns'] == history_turns
        write(output / 'run_config.json', {'split': split, 'ids': ['train-a'], 'policy': state})
        write(output / 'results.json', [{'uid': 'train-a', 'split': split, 'passed': False, 'exit_reason': 'done'}])
        write(output / 'summary.json', {'complete': True, 'total': 1, 'passed': 0, 'errors': 0})
    async def analyze(*args): return [{'task_id': 'train-a', 'outcome': 'failed'}]
    async def ask(reflector, prompt, path, validate):
        assert current['skills'] in prompt and 'train-a' in prompt
        assert 'comparison_to_input_combination' not in prompt
        payload = {'layer': 'L2', 'workflow': {'history_turns': history_turns, 'loop_threshold': 5}, 'rationale': 'Train evidence'}
        validate(payload)
        return payload
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(runner, 'phase', phase)
    monkeypatch.setattr(runner, 'analyze', analyze)
    monkeypatch.setattr(runner, 'ask', ask)
    monkeypatch.setattr(runner, 'ModelSelfReflector', lambda **kwargs: None)
    monkeypatch.setattr(runner, 'tokenizer', lambda: SimpleNamespace(encode=lambda _: [1]))
    monkeypatch.setattr(runner, 'load_tasks', lambda *args: [SimpleNamespace(uid='train-a')])
    monkeypatch.setattr(runner, 'paired_test', lambda *args: {'candidate_passed': 0})
    await runner.run(root, source)
    assert events == ['train', 'test']
    result = read(root / 'epoch0001/complete.json')
    assert result['fixed_l1'] and not result['baseline_roll_reused']
    assert result['no_op'] == (history_turns == 16)
    assert result['output_state']['skills'] == current['skills']
    await runner.run(root, source)
    assert events == ['train', 'test']  # Finished jobs never reroll or alter L1.

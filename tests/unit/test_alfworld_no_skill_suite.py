import hashlib
import json
from pathlib import Path

import pytest

from recipe.alfworld import no_skill_suite as suite, grpo_adapter
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld.text_baseline import system_prompt


@pytest.mark.asyncio
async def test_complete_no_skill_suite_preserves_no_skill_through_all_36_epochs(tmp_path, monkeypatch):
    root, waiting, baseline = [tmp_path / name for name in ['run', 'previous', 'baseline']]
    write(waiting / 'summary.json', {'state': 'complete'})
    write(baseline / 'manifest.json', {
        'prompt_sha256': hashlib.sha256(system_prompt(False).encode()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'initial_skill_sha256': None})
    write(baseline / 'summary.json', {'total': 134, 'passed': 34, 'errors': 0})
    epochs = []
    parents = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, adapter): assert adapter is None
    async def guard(*args): pass
    async def sample(path, split, state, count):
        assert state['omit_initial_skill'] and state['adapter'] is None
        assert split == 'train' and count == 8
    async def sequence(root, name, layer, initial, count, **kwargs):
        assert initial['omit_initial_skill'] and count == 6
        epochs.append((name, count))
        state = {**initial, **({'skills': 'New evolved rule'} if layer == 'L1' else {'workflow': {'history_turns': 8}})}
        return [{'epoch': e, 'source': str(root / name / f'epoch{e:02d}'), 'state': state,
                 'test': {'total': 134, 'passed': 30 + e}} for e in range(1, 7)]
    async def rl(root, baseline, output=None, initial_adapter=None, omit_initial_skill=False):
        assert omit_initial_skill is True
        e = int(output.name[-2:])
        parents.append(initial_adapter)
        write(output / 'train/result.json', {'adapter': f'new_adapter{e}'})
        return {'total': 134, 'passed': 30 + e, 'errors': 0}
    monkeypatch.setattr(suite, 'DualBackend', Backend)
    monkeypatch.setattr(suite, 'disk_guard', guard)
    monkeypatch.setattr(suite.arms, 'sample', sample)
    monkeypatch.setattr(suite.arms, 'validate_training_actions', lambda *args: None)
    monkeypatch.setattr(suite.arms, 'rl', rl)
    monkeypatch.setattr(suite, 'sequence', sequence)
    monkeypatch.setattr(suite, 'clean', lambda *args: None)
    await suite.run(root, waiting, baseline)
    assert epochs == [('L1', 6), ('L2_history', 6), ('best_L1_then_L2_history', 6),
                      ('best_L2_history_then_L1', 6), ('L2_organization', 6)]
    assert parents == [None] + [f'new_adapter{e}' for e in range(1, 6)]
    assert sum(read(root / 'manifest.json')['epochs'].values()) == 36
    assert read(root / 'summary.json')['state'] == 'complete'
    await suite.run(root, waiting, baseline)
    assert len(epochs) == 5 and len(parents) == 6


def test_rl_training_input_accepts_no_skill_only_when_explicitly_configured(tmp_path, monkeypatch):
    from types import SimpleNamespace
    task = SimpleNamespace(task_id='train:a', game_file='a')
    monkeypatch.setattr(grpo_adapter, 'load_benchmark_tasks', lambda split: [task])
    monkeypatch.setattr(grpo_adapter, 'TRAIN_TASKS', 1)
    catalog = tmp_path / 'catalog.json'
    write(catalog, [{'task_id': 'train:a', 'game_file': 'a', 'observation': 'Native task and commands'}])
    data = tmp_path / 'train.jsonl'
    data.write_text(json.dumps({'task_id': 'train:a', 'prompt': [
        {'role': 'system', 'content': system_prompt(False)}, {'role': 'user', 'content': 'Native task and commands'}]})+'\n')
    config = {'train': str(data), 'environment_config': {'catalog_path': str(catalog), 'omit_initial_skill': True}}
    assert len(grpo_adapter.load_training_rows(config)) == 1
    config['environment_config']['omit_initial_skill'] = False
    with pytest.raises(ValueError, match='unchanged base prompt'):
        grpo_adapter.load_training_rows(config)

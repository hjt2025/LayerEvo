from types import SimpleNamespace
from pathlib import Path

from recipe.environment_harness import two_stage as module


def test_two_stages_use_merged_training_and_separate_test_protocol(tmp_path, monkeypatch):
    calls = []
    class Model:
        def __init__(self, **kwargs): pass
        def _ask_json_once(self, prompt):
            return {'skill': 'Recognize the task. Execute native actions. Verify completion.'}, '', None
    def tasks(split):
        n = {'train': 39, 'val': 18, 'test': 134}[split]
        return [SimpleNamespace(task_id=f'{split}:{i}', task_type=f'type{i % 6}', split=split) for i in range(n)]
    monkeypatch.setattr(module, 'load_benchmark_tasks', tasks)
    monkeypatch.setattr(module, 'cloud_reflector', Model)
    monkeypatch.setattr(module, 'evolve', lambda *args, **kwargs: {'accepted': False})
    import recipe.agent_benchmarks.provider as provider
    monkeypatch.setattr(provider, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: list(range(len(text)//8))))
    experiment = module.Experiment(tmp_path, 'unused', concurrency=2)
    def roll(folder, candidate, selected, samples, skill=''):
        calls.append((str(folder), [t.split for t in selected], samples, candidate, skill))
        rows = []
        for task in selected:
            for sample in range(samples):
                row = {'task_id': task.task_id, 'split': 'test' if task.split == 'test' else 'train',
                    'source_split': task.split, 'success': True, 'initial_observation': {}, 'steps': []}
                module.save(Path(folder) / 'episodes' / f'{task.task_id.replace(":", "_")}_{sample:02d}.json', row)
                rows.append(row)
        return rows, {'total': len(rows), 'passed': len(rows), 'errors': 0}
    monkeypatch.setattr(experiment, 'roll', roll)
    from recipe.environment_harness import skill_transfer
    async def transfer(exp, epochs, baseline):
        _, test = exp.roll(tmp_path / 'stage2/epoch01/test', module.RAW, exp.test, 1, 'v1.7 guide')
        return [{'epoch': 1, 'test': test}]
    monkeypatch.setattr(skill_transfer, 'transfer', transfer)
    result = experiment.run(epochs=1)
    assert result['state'] == 'complete'
    training = [row for row in calls if row[2] == 8]
    assert all(row[1].count('train') == 39 and row[1].count('val') == 18 for row in training)
    tests = [row for row in calls if row[2] == 1]
    assert len(tests) == 3
    assert all(row[1] == ['test'] * 134 for row in tests)
    assert tests[-1][3] == module.RAW and tests[-1][4]
    assert 'v1.7' in module.read(tmp_path / 'manifest.json')['stage2']


def test_v17_evidence_uses_native_actions_and_checks_sample_completeness(tmp_path):
    from recipe.environment_harness.skill_transfer import export_evidence
    import pytest
    task = SimpleNamespace(task_id='train:example', split='train')
    rows = [{'task_id': task.task_id, 'sample': i, 'success': True,
        'initial_observation': {'text': 'wrapped'}, 'native_initial_observation': {'text': 'native'},
        'steps': [{'action': {'name': 'do', 'kwargs': {'text': 'wrong'}},
                   'native_action': {'name': 'do', 'kwargs': {'text': 'look'}},
                   'observation': {'text': 'wrapped'}, 'native_observation': {'text': 'native'}}]} for i in range(8)]
    export_evidence(rows, [task], tmp_path)
    attempt = module.read(tmp_path / 'tasks/train_example/sample01/attempt.json')
    assert attempt['actions'] == [{'action': 'look', 'observation': 'native'}]
    with pytest.raises(ValueError, match='Missing'):
        export_evidence(rows[:-1], [task], tmp_path / 'incomplete')

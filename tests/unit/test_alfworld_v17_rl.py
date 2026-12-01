from types import SimpleNamespace

import pytest

from recipe.alfworld import arms, grpo_adapter, v17_rl
from recipe.agent_benchmarks.run_suite import read, write


def test_barrier_tracks_new_experiments_and_does_not_ignore_pauses(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    registry = tmp_path / 'queue.json'
    write(registry, {'experiments': {'done': str(a), 'later': str(b)}})
    write(a / 'status.json', {'state': 'complete'})
    write(b / 'status.json', {'state': 'paused'})
    assert v17_rl.pending_experiments(registry) == ['later']
    write(b / 'status.json', {'state': 'superseded'})
    assert v17_rl.pending_experiments(registry) == []
    c = tmp_path / 'c'
    write(registry, {'experiments': {'done': str(a), 'later': str(b), 'new': str(c)}})
    assert v17_rl.pending_experiments(registry) == ['new']


def test_source_is_retained_v17_best_not_last_rejected_candidate(tmp_path):
    state = {**arms.RAW, 'skills': 'best skill', 'skill_entries': [], 'omit_initial_skill': True}
    test = {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'errors': 0, 'passed': 64}
    write(tmp_path / 'manifest.json', {'version': 'v1.7'})
    write(tmp_path / 'summary.json', {'state': 'complete', 'selected_state': state,
        'test': test, 'selected_test_score': 64, 'epochs': [
            {'epoch': 2, 'accepted': True, 'state': state, 'test': test},
            {'epoch': 3, 'accepted': False, 'state': state, 'test': {**test, 'passed': 50}}]})
    fixed, epoch, score = v17_rl.selected_state(tmp_path)
    assert fixed == state and epoch == 2 and score == 64


def test_grpo_merged_training_scope_excludes_test_games(tmp_path, monkeypatch):
    parts = {'train': [SimpleNamespace(task_id='train:1', game_file='train-game')],
             'val': [SimpleNamespace(task_id='val:1', game_file='val-game')]}
    monkeypatch.setattr(grpo_adapter, 'load_benchmark_tasks', lambda split: parts[split])
    path = tmp_path / 'catalog.json'
    write(path, [{'task_id': 'train:1', 'game_file': 'train-game', 'observation': 'train'},
                 {'task_id': 'val:1', 'game_file': 'val-game', 'observation': 'val'}])
    grpo_adapter.catalog.cache_clear()
    assert len(grpo_adapter.catalog(str(path), ('train', 'val'))) == 2
    with pytest.raises(ValueError, match='configured training'):
        grpo_adapter.catalog(str(path))
    with pytest.raises(ValueError, match='never test'):
        grpo_adapter.catalog(str(path), ('train', 'test'))
    grpo_adapter.catalog.cache_clear()


@pytest.mark.asyncio
async def test_wait_does_not_stop_inference_or_start_training(tmp_path, monkeypatch):
    state = {**arms.RAW, 'skills': 'fixed'}
    monkeypatch.setattr(v17_rl, 'prepare', lambda *args: state)
    monkeypatch.setattr(v17_rl, 'pending_experiments', lambda *args: ['v1.9.3'])
    class Waiting(Exception): pass
    async def sleep(seconds): raise Waiting()
    monkeypatch.setattr(v17_rl.asyncio, 'sleep', sleep)
    with pytest.raises(Waiting):
        await v17_rl.run(tmp_path, tmp_path / 'source', tmp_path / 'registry')
    status = read(tmp_path / 'status.json')
    assert status['state'] == 'waiting_for_all_experiments' and status['training_started'] is False
    assert status['pending'] == ['v1.9.3']

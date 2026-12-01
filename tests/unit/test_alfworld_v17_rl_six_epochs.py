import pytest

from recipe.alfworld.v17_rl_six_epochs import best_epoch, continuation_config
from recipe.agent_benchmarks.run_suite import read, write


def test_continuation_is_six_epochs_total_without_changing_training_policy(tmp_path):
    config = {'total_training_steps': 57, 'world_size': 2,
              'environment_config': {'fixed_skills': 'fixed guide'}, 'learning_rate': 1e-6}
    path = tmp_path / 'L3_RL/train/config.json'
    write(path, config)
    result = continuation_config(tmp_path)
    assert result['total_epochs'] == 6 and result['total_training_steps'] == 342
    assert result['save_freq'] == 57 and result['max_actor_ckpt_to_keep'] == 6
    assert result['environment_config'] == config['environment_config']
    assert result['learning_rate'] == config['learning_rate']
    assert read(path) == config


def test_selection_requires_all_epochs_and_uses_full_test_with_earliest_tie():
    rows = [{'epoch': n, 'test': {'state': 'complete', 'total': 134, 'tasks': 134,
        'samples_per_task': 1, 'errors': 0, 'passed': score}} for n, score in enumerate([60, 62, 58, 62, 61, 59], 1)]
    assert best_epoch(rows)['epoch'] == 2
    with pytest.raises(ValueError):
        best_epoch(rows[:-1])
    rows[0]['test']['total'] = 40
    with pytest.raises(ValueError):
        best_epoch(rows)


def test_cleaned_native_checkpoint_falls_back_to_five_epochs_from_trained_weights(tmp_path):
    write(tmp_path / 'L3_RL/train/config.json', {'total_training_steps': 57, 'world_size': 2})
    write(tmp_path / 'summary.json', {'adapter': '/trained/epoch1'})
    config = continuation_config(tmp_path)
    assert config['total_epochs'] == 5 and config['total_training_steps'] == 285
    assert config['completed_epochs_before_job'] == 1
    assert config['initial_adapter'] == '/trained/epoch1'


@pytest.mark.asyncio
async def test_each_epoch_is_tested_before_next_training_segment(tmp_path, monkeypatch):
    from recipe.alfworld import v17_rl_six_epochs as runner
    root, parent = tmp_path / 'job', tmp_path / 'parent'
    write(parent / 'L3_RL/train/config.json', {'total_training_steps': 57, 'world_size': 2, 'base_model': '/model'})
    def score(passed):
        return {'state': 'complete', 'total': 134, 'tasks': 134, 'samples_per_task': 1, 'errors': 0, 'passed': passed}
    write(parent / 'summary.json', {'test': score(51), 'adapter': '/epoch1', 'before_rl': 64})
    write(parent / 'selected_skill.json', {'state': {'skills': 'fixed', 'workflow': {}, 'adapter': None}})
    checkpoints = root / 'train/checkpoints'
    (checkpoints / 'global_step_57/actor').mkdir(parents=True)
    (checkpoints / 'latest_checkpointed_iteration.txt').write_text('57\n')
    events = []
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def stop(self): pass
        async def ensure(self, adapter): pass
    async def command(argv, log_path=None):
        if argv[0] == 'bash':
            config = read(root / 'train/config.json')
            step = config['stop_after_step']
            assert config['total_training_steps'] == 285  # LR horizon stays fixed across restarts.
            events.append(('train', step // 57 + 1))
            (checkpoints / f'global_step_{step}/actor').mkdir(parents=True)
        else:
            output = argv[argv.index('--output') + 1]
            write(root / output / 'export.json', {'adapter': '/adapter'})
    async def sample(path, split, state, count):
        epoch = int(path.parent.name[5:])
        events.append(('test', epoch))
        return score(50 + epoch)
    async def disk_guard(root): pass
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(runner, 'command', command)
    monkeypatch.setattr(runner, 'disk_guard', disk_guard)
    monkeypatch.setattr(runner.arms, 'sample', sample)
    result = await runner.run(root, parent)
    assert events == [('test', 2)] + [item for epoch in range(3, 7) for item in [('train', epoch), ('test', epoch)]]
    assert result['selected_epoch'] == 6
    assert len(result['epochs']) == 6
    await runner.run(root, parent)
    assert len(events) == 9  # Completed evaluations and training are never repeated.

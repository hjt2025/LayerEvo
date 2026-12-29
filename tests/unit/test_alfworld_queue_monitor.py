import json
from types import SimpleNamespace

import pytest

from recipe.alfworld import queue_monitor as monitor


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_phase_mapping_keeps_online_task_rollouts_and_validation_separate(tmp_path):
    assert monitor.phase_path(tmp_path, {'stage': 'train_roll', 'epoch': 2, 'task_index': 7}) == tmp_path / 'L1/epoch02/task07/train'
    assert monitor.phase_path(tmp_path, {'stage': 'train_roll', 'epoch': 1}) == tmp_path / 'L1/epoch01/train'
    assert monitor.phase_path(tmp_path, {'stage': 'validation', 'epoch': 2}) == tmp_path / 'L1/epoch02/validation'
    assert monitor.phase_path(tmp_path, {'stage': 'validation', 'epoch': 2, 'task_index': 7}) == tmp_path / 'L1/epoch02/task07/validation'
    assert monitor.phase_path(tmp_path, {'stage': 'reflect_and_update', 'epoch': 2}) is None


def test_recovery_archives_whole_failed_phase_including_successes(tmp_path):
    phase = tmp_path / 'L1/epoch01/test'
    save(phase / 'summary.json', {'state': 'complete_with_infrastructure_errors', 'errors': 1})
    save(phase / 'tasks/success/result.json', {'passed': True})
    save(phase / 'tasks/failed/result.json', {'passed': False, 'error': 'connection failed'})
    target = monitor.archive_failed_phase(tmp_path, phase, 100)
    assert not phase.exists()
    assert (target / 'tasks/success/result.json').exists()
    assert (target / 'tasks/failed/result.json').exists()


def test_no_replay_for_model_failure_or_incomplete_phase(tmp_path):
    phase = tmp_path / 'L1/epoch01/test'
    save(phase / 'summary.json', {'state': 'complete', 'errors': 0, 'passed': 0})
    with pytest.raises(ValueError): monitor.archive_failed_phase(tmp_path, phase, 100)
    assert phase.exists()
    with pytest.raises(ValueError): monitor.archive_failed_phase(tmp_path / 'other', phase, 100)


def test_monitor_does_not_restart_healthy_active_inference_or_experiment(tmp_path, monkeypatch):
    root = tmp_path / 'v1.1'
    save(root / 'status.json', {'state': 'running', 'stage': 'test', 'epoch': 1})
    save(root / 'L1/epoch01/test/tasks/a/attempt.json', {'actions': []})
    queue = tmp_path / 'queue.json'
    save(queue, {'order': ['v1.1'], 'experiments': {'v1.1': str(root)}})
    calls = []
    def command(args):
        calls.append(args)
        if args[0] == 'ssh': return SimpleNamespace(returncode=0, stdout='{"free_bytes":107374182400}', stderr='')
        return SimpleNamespace(returncode=0, stdout='ActiveState=active\nNRestarts=0\n', stderr='')
    monkeypatch.setattr(monitor, 'command', command)
    monkeypatch.setattr(monitor, 'health', lambda port: True)
    result = monitor.run(queue)
    assert result['state'] == 'healthy'
    assert not any('start' in call or 'stop' in call for call in calls)
    assert monitor.read(tmp_path / 'alfworld_queue_monitor.json')['current_version'] == 'v1.1'


def test_monitor_finishes_without_restarting_complete_queue(tmp_path, monkeypatch):
    save(tmp_path / 'v1.1/summary.json', {'state': 'complete'})
    queue = tmp_path / 'queue.json'
    save(queue, {'order': ['v1.1'], 'experiments': {'v1.1': str(tmp_path / 'v1.1')}})
    monkeypatch.setattr(monitor, 'command', lambda args: pytest.fail('Completed queue must not be restarted'))
    assert monitor.run(queue)['state'] == 'queue_complete'


def test_parallel_lane_monitor_does_not_manage_other_lanes(tmp_path, monkeypatch):
    save(tmp_path / 'v1/summary.json', {'state': 'complete'})
    save(tmp_path / 'v1.1/status.json', {'state': 'running'})
    queue = tmp_path / 'queue.json'
    save(queue, {'order': ['v1', 'v1.1'], 'monitor_order': ['v1'],
                 'experiments': {'v1': str(tmp_path / 'v1'), 'v1.1': str(tmp_path / 'v1.1')}})
    monkeypatch.setattr(monitor, 'command', lambda args: pytest.fail('Other lanes have their own monitor'))
    assert monitor.run(queue)['state'] == 'queue_complete'


def test_monitor_replays_only_whole_infrastructure_failed_phases_with_a_limit(tmp_path, monkeypatch):
    root = tmp_path / 'v1'
    save(root / 'status.json', {'state': 'running', 'stage': 'train_roll', 'epoch': 1, 'task_index': 2})
    queue = tmp_path / 'queue.json'
    save(queue, {'order': ['v1'], 'experiments': {'v1': str(root)}})
    calls = []
    def command(args):
        calls.append(args)
        if args[0] == 'ssh': return SimpleNamespace(returncode=0, stdout='{"free_bytes":107374182400}', stderr='')
        return SimpleNamespace(returncode=0, stdout='ActiveState=active\nNRestarts=0\n', stderr='')
    monkeypatch.setattr(monitor, 'command', command)
    monkeypatch.setattr(monitor, 'health', lambda port: True)
    for index in range(3):
        monkeypatch.setattr(monitor.time, 'time', lambda: 1000 + index * 100)
        phase = root / 'L1/epoch01/task02/train'
        save(phase / 'summary.json', {'state': 'complete_with_infrastructure_errors', 'errors': 1})
        save(phase / 'tasks/success/result.json', {'passed': True})
        result = monitor.run(queue)
        assert phase.exists() == (index == 2)
    assert len([call for call in calls if 'stop' in call]) == 2
    assert result['phase_recovery_counts'][str(phase)] == 2
    assert result['state'] == 'attention_required'
    assert any('limit reached' in alert for alert in result['alerts'])

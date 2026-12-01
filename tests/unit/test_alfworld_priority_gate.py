import json
import sys

from recipe.alfworld import priority_gate


def test_priority_runs_only_at_requested_arm_boundary_and_releases_after_completion(tmp_path, monkeypatch):
    root = tmp_path / 'fixed'
    priority = tmp_path / 'structured'
    priority.mkdir()
    (root / 'L2_history/epoch01/train').mkdir(parents=True)
    (root / 'priority_before_L2_history.json').write_text(json.dumps({'priority_root': str(priority)}))
    actions = []
    async def stop(self): actions.append('stopped_priority_replicas')
    monkeypatch.setattr(priority_gate.DualBackend, 'stop', stop)
    def finish(_):
        assert (priority / 'gate_entered.json').exists()
        actions.append('priority_completed')
        (priority / 'status.json').write_text('{"state":"complete"}')
        (priority / 'summary.json').write_text('{"state":"complete"}')
    monkeypatch.setattr(priority_gate.time, 'sleep', finish)
    monkeypatch.setattr(sys, 'argv', ['gate', '--job', str(root / 'L1/epoch06/train')])
    priority_gate.main()
    assert not actions
    monkeypatch.setattr(sys, 'argv', ['gate', '--job', str(root / 'L2_history/epoch01/train')])
    priority_gate.main()
    assert actions == ['priority_completed', 'stopped_priority_replicas']

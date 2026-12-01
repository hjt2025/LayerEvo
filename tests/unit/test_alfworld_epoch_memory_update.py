import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.alfworld import epoch_memory_update_l1 as runner, priority_gate
from recipe.agent_benchmarks.run_suite import read, write


@pytest.mark.asyncio
async def test_full_epoch_enters_one_existing_memory_edit_call(tmp_path, monkeypatch):
    calls = []
    insights = [{'task_id': f'train:{i}'} for i in range(57)]
    async def evolve(layer, model, records, output, current, experience_epoch):
        assert layer == 'L1' and experience_epoch == 2 and current['skills'] == 'previous'
        assert len(records) == 57 and [r['task_id'] for r in records] == [r['task_id'] for r in insights]
        assert all(r['source_phase'] == str((tmp_path / 'train').resolve()) for r in records)
        calls.append(records)
        return {**current, 'skills': 'updated'}
    monkeypatch.setattr(runner.compact_l1, 'evolve', evolve)
    result = await runner.evolve(SimpleNamespace(), insights, tmp_path / 'update',
        {'skills': 'previous'}, 2, tmp_path / 'train')
    assert len(calls) == 1 and result['skills'] == 'updated'


def test_priority_gate_waits_for_rl_three_then_l1_and_runs_only_once(tmp_path, monkeypatch):
    root = tmp_path / 'rl';job = root / 'train';priority = tmp_path / 'l1'
    write(root / 'priority_after_epoch3.json', {'priority_root': str(priority)})
    assert not priority_gate.epoch_intermission(job)
    assert not (priority / 'gate_entered.json').exists()
    write(root / 'epoch03/result.json', {'epoch': 3})
    checkpoint = root / 'train/checkpoints/global_step_114/actor/model.pt'
    checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'preserve')
    events = []
    def sleep(seconds):
        assert read(root / 'status.json')['state'] == 'waiting_for_l1'
        assert (priority / 'gate_entered.json').exists()
        events.append('L1')
        write(priority / 'summary.json', {'state': 'complete'})
    class Backend:
        def __init__(self, root, **kw): pass
        async def stop(self):
            assert read(priority / 'summary.json')['state'] == 'complete'
            events.append('release_for_RL4')
    monkeypatch.setattr(priority_gate.time, 'sleep', sleep)
    monkeypatch.setattr(priority_gate, 'DualBackend', Backend)
    assert priority_gate.epoch_intermission(job)
    assert events == ['L1', 'release_for_RL4']
    assert checkpoint.read_bytes() == b'preserve'
    assert not priority_gate.epoch_intermission(job)
    assert read(root / 'status.json')['epoch'] == 4


@pytest.mark.asyncio
async def test_repaired_rerun_waits_for_all_rl_not_only_epoch_three(tmp_path, monkeypatch):
    root, rl = tmp_path / 'new_l1', tmp_path / 'rl'
    write(root / 'schedule.json', {'rl_root': str(rl), 'after': 'rl_complete',
        'version': 'v1.7.3', 'repair_outline_coverage': True})
    write(rl / 'epoch03/result.json', {'epoch': 3})
    write(root / 'gate_entered.json', {})
    class PollingStopped(Exception): pass
    async def sleep(seconds): raise PollingStopped()
    monkeypatch.setattr(runner.asyncio, 'sleep', sleep)
    with pytest.raises(PollingStopped):
        await runner.run(root, tmp_path / 'baseline')
    assert read(root / 'status.json')['state'] == 'waiting_for_rl_complete'

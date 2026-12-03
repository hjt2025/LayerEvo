import asyncio
import json

from recipe.agent_benchmarks import new_bmk_v28_queue as q
from recipe.agent_benchmarks import new_bmk_v2_relay as relay
from recipe.agent_benchmarks import skillopt_v21


def test_new_bmk_v28_queue_runs_three_dev_benchmarks(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'RUNS', tmp_path)
    monkeypatch.setattr(relay, 'RUNS', tmp_path)
    monkeypatch.setattr(q, 'BACKEND_REF', tmp_path / 'backend_state.json')
    (tmp_path / 'backend_state.json').write_text(json.dumps({'adapter': '', 'gpus': 2, 'tool_calling': True}))

    for src in ['livemath_v17_20261130', 'docvqa_v17_skillopt_20261130', 'searchqa_v17_skillopt_20261201']:
        (tmp_path / src / 'baseline').mkdir(parents=True)
        (tmp_path / src / 'baseline' / 'summary.json').write_text(json.dumps({'state': 'complete'}))

    for bmk in ['livemathematicianbench', 'docvqa', 'searchqa']:
        seed_dir = tmp_path / f'{bmk}_l1_v26_relay_20261202'
        (seed_dir / 'epoch03' / 'task001').mkdir(parents=True)
        (seed_dir / 'summary.json').write_text(json.dumps({'state': 'complete'}))
        (seed_dir / 'epoch03' / 'task001' / 'experience_memory.json').write_text('[{"source_task_id": "t1"}]')

    calls = []

    async def fake_run(controller_root, after, *, reuse_from=None, sources=None, variant='v2.8',
                       benchmarks=None, child_label=None, case_seeds=None, backend_ready=None):
        bmk = benchmarks[0]
        calls.append((bmk, variant, reuse_from, case_seeds))
        return {'state': 'complete', 'results': {bmk: {'selected_test_score': 50}}}

    monkeypatch.setattr(skillopt_v21, 'run', fake_run)

    summary = asyncio.run(q.run(tmp_path / 'queue', poll_seconds=0.01))
    assert summary['state'] == 'complete'
    assert {(b, v) for b, v, _, _ in calls} == {
        ('livemathematicianbench', 'v2.8'),
        ('docvqa', 'v2.8'),
        ('searchqa', 'v2.8'),
    }
    assert all(r is None and bool(cs) for _, _, r, cs in calls)

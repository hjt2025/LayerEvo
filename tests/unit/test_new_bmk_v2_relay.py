import asyncio
import json

from recipe.agent_benchmarks import new_bmk_v2_relay as relay
from recipe.agent_benchmarks import skillopt_v21


def _make_ready_source(tmp_path, name='docvqa_v17'):
    source = tmp_path / name
    (source / 'baseline').mkdir(parents=True)
    (source / 'epoch01' / 'train').mkdir(parents=True)
    (source / 'baseline' / 'summary.json').write_text(json.dumps({'state': 'complete'}))
    (source / 'epoch01' / 'train' / 'summary.json').write_text(json.dumps({'state': 'complete'}))
    (source / 'backend_state.json').write_text(json.dumps({'adapter': '', 'gpus': 2, 'tool_calling': True}))
    return source


def test_find_latest_experience_memory_and_seed_resolution(tmp_path):
    v26_root = tmp_path / 'docvqa_l1_v26'
    (v26_root / 'epoch01' / 'task001').mkdir(parents=True)
    (v26_root / 'epoch01' / 'task001' / 'experience_memory.json').write_text('[{"id": 1}]')
    (v26_root / 'epoch03' / 'task010').mkdir(parents=True)
    latest = v26_root / 'epoch03' / 'task010' / 'experience_memory.json'
    latest.write_text('[{"id": 2}]')

    assert relay.find_latest_experience_memory(v26_root) == latest
    assert relay.resolve_case_seed('docvqa', {'v2.6': v26_root}) == latest


def test_relay_lane_sequence_and_auto_seed_wiring(tmp_path, monkeypatch):
    source = _make_ready_source(tmp_path)
    monkeypatch.setattr(relay, 'RUNS', tmp_path)
    calls = []

    async def fake_run(controller_root, after, *, reuse_from=None, sources=None, variant='v2.1',
                       benchmarks=None, child_label=None, case_seeds=None, backend_ready=None):
        calls.append({
            'variant': variant,
            'reuse_from': reuse_from,
            'case_seeds': case_seeds,
            'benchmarks': benchmarks,
            'backend_ready': backend_ready,
        })
        child = tmp_path / f'{benchmarks[0]}_l1_{child_label}'
        mem = child / 'epoch03' / 'task001' / 'experience_memory.json'
        mem.parent.mkdir(parents=True, exist_ok=True)
        mem.write_text('[{"source_task_id": "t1"}]')
        return {'state': 'complete', 'results': {benchmarks[0]: {'selected_test_score': 42}}}

    monkeypatch.setattr(skillopt_v21, 'run', fake_run)

    summary = asyncio.run(relay.run(
        relay_root=tmp_path / 'relay',
        benchmarks=('docvqa',),
        variants=('v2.1', 'v2.6', 'v2.4', 'v2.7', 'v2.7.1'),
        sources={'docvqa': source},
        poll_seconds=0.01,
    ))
    assert summary['state'] == 'complete'
    assert [c['variant'] for c in calls] == ['v2.1', 'v2.6', 'v2.4', 'v2.7', 'v2.7.1']
    assert calls[0]['reuse_from'] == source and calls[0]['case_seeds'] is None
    assert calls[1]['reuse_from'] == source and calls[1]['case_seeds'] is None
    assert calls[2]['reuse_from'] == source and calls[2]['case_seeds'] is None
    assert calls[3]['reuse_from'] is None and 'v26_relay' in calls[3]['case_seeds']['docvqa']
    assert calls[4]['reuse_from'] is None and 'v26_relay' in calls[4]['case_seeds']['docvqa']


def test_relay_isolates_failed_variant_and_falls_back_to_v21_seed(tmp_path, monkeypatch):
    source = _make_ready_source(tmp_path, 'livemath_v17')
    monkeypatch.setattr(relay, 'RUNS', tmp_path)
    calls = []

    async def fake_run(controller_root, after, *, reuse_from=None, sources=None, variant='v2.1',
                       benchmarks=None, child_label=None, case_seeds=None, backend_ready=None):
        calls.append((variant, case_seeds))
        if variant == 'v2.6':
            raise ValueError('Outline missing record_ids')
        child = tmp_path / f'{benchmarks[0]}_l1_{child_label}'
        mem = child / 'epoch03' / 'task001' / 'experience_memory.json'
        mem.parent.mkdir(parents=True, exist_ok=True)
        mem.write_text('[{"source_task_id": "t1"}]')
        return {'state': 'complete', 'results': {benchmarks[0]: {'selected_test_score': 35}}}

    monkeypatch.setattr(skillopt_v21, 'run', fake_run)

    summary = asyncio.run(relay.run(
        relay_root=tmp_path / 'relay',
        benchmarks=('livemathematicianbench',),
        variants=('v2.1', 'v2.6', 'v2.4', 'v2.7', 'v2.7.1'),
        sources={'livemathematicianbench': source},
        poll_seconds=0.01,
    ))
    assert summary['state'] == 'complete_with_errors'
    assert [v for v, _ in calls] == ['v2.1', 'v2.6', 'v2.4', 'v2.7', 'v2.7.1']
    assert 'v2.6' in summary['errors']['livemathematicianbench']
    # v2.7 and v2.7.1 cleanly fell back to v2.1's experience_memory.json!
    assert 'v21_relay' in calls[3][1]['livemathematicianbench']
    assert 'v21_relay' in calls[4][1]['livemathematicianbench']


def test_parse_lane_concurrency():
    assert relay.parse_lane_concurrency('') == {}
    assert relay.parse_lane_concurrency('docvqa=2, searchqa=2, livemathematicianbench=1') == {
        'docvqa': 2,
        'searchqa': 2,
        'livemathematicianbench': 1,
    }


def test_relay_lane_concurrency_runs_independent_variants_in_parallel(tmp_path, monkeypatch):
    source = _make_ready_source(tmp_path, 'searchqa_v17')
    monkeypatch.setattr(relay, 'RUNS', tmp_path)
    active = 0
    peak_active = 0
    events = []

    async def fake_run(controller_root, after, *, reuse_from=None, sources=None, variant='v2.1',
                       benchmarks=None, child_label=None, case_seeds=None, backend_ready=None):
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        events.append(('start', variant, case_seeds))
        # Make v2.4 slower than v2.6 so we verify v2.7/v2.7.1 start right after v2.6 without waiting for v2.4.
        await asyncio.sleep(0.06 if variant == 'v2.4' else 0.015)
        child = tmp_path / f'{benchmarks[0]}_l1_{child_label}'
        mem = child / 'epoch03' / 'task001' / 'experience_memory.json'
        mem.parent.mkdir(parents=True, exist_ok=True)
        mem.write_text('[{"source_task_id": "t1"}]')
        events.append(('end', variant))
        active -= 1
        return {'state': 'complete', 'results': {benchmarks[0]: {'selected_test_score': 90}}}

    monkeypatch.setattr(skillopt_v21, 'run', fake_run)

    summary = asyncio.run(relay.run(
        relay_root=tmp_path / 'relay',
        benchmarks=('searchqa',),
        variants=('v2.1', 'v2.6', 'v2.4', 'v2.7', 'v2.7.1'),
        sources={'searchqa': source},
        poll_seconds=0.01,
        lane_concurrency={'searchqa': 3},
    ))
    assert summary['state'] == 'complete'
    assert peak_active == 3
    starts = [e[1] for e in events if e[0] == 'start']
    assert starts[:3] == ['v2.1', 'v2.6', 'v2.4']
    # v2.7 and v2.7.1 start right after v2.6 finishes (before slow v2.4 ends), wired to v2.6 seed.
    v26_end = next(i for i, e in enumerate(events) if e[0] == 'end' and e[1] == 'v2.6')
    v24_end = next(i for i, e in enumerate(events) if e[0] == 'end' and e[1] == 'v2.4')
    phase2_starts = [i for i, e in enumerate(events) if e[0] == 'start' and e[1] in {'v2.7', 'v2.7.1'}]
    assert v26_end < min(phase2_starts) < v24_end
    for e in events:
        if e[0] == 'start' and e[1] in {'v2.7', 'v2.7.1'}:
            assert 'v26_relay' in e[2]['searchqa']


def test_allow_epoch2_seed_and_pinned_seed_resume(tmp_path):
    v26_root = tmp_path / 'searchqa_l1_v26_relay_20261202'
    (v26_root / 'epoch02' / 'task600').mkdir(parents=True)
    (v26_root / 'epoch02' / 'test').mkdir(parents=True)
    e2_mem = v26_root / 'epoch02' / 'task600' / 'experience_memory.json'
    e2_mem.write_text('[{"id": 1}]')
    (v26_root / 'epoch02' / 'test' / 'summary.json').write_text(json.dumps({'state': 'complete'}))
    # Even if epoch03 has in-progress files, finalized_epoch2_seed strictly picks epoch02.
    (v26_root / 'epoch03' / 'task050').mkdir(parents=True)
    (v26_root / 'epoch03' / 'task050' / 'experience_memory.json').write_text('[{"id": 2}]')

    assert relay.finalized_epoch2_seed(v26_root) == e2_mem
    resolved = relay.resolve_case_seed('searchqa', {}, allow_epoch2_roots={'v2.6': v26_root})
    assert resolved == e2_mem

    # Once pinned in case_memory_policy.json, resume always preserves the pinned seed even after v2.6 completes E3.
    child = tmp_path / 'searchqa_l1_v27_relay_20261202'
    child.mkdir()
    (child / 'case_memory_policy.json').write_text(json.dumps({'seed': str(e2_mem)}))
    assert relay.resolve_case_seed('searchqa', {'v2.6': v26_root}, child_output=child) == e2_mem

import asyncio
import json

from recipe.agent_benchmarks import new_bmk_v2_relay as relay
from recipe.agent_benchmarks import post_docvqa_three_relay as p3
from recipe.agent_benchmarks import skillopt_v21


def test_post_docvqa_three_relay_waits_then_launches_three_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(p3, 'RUNS', tmp_path)
    monkeypatch.setattr(relay, 'RUNS', tmp_path)
    monkeypatch.setattr(p3, 'BACKEND_REF', tmp_path / 'backend_state.json')
    (tmp_path / 'backend_state.json').write_text(json.dumps({'adapter': '', 'gpus': 2, 'tool_calling': True}))

    m1 = tmp_path / 'docvqa_l1_v27_relay_20261202' / 'summary.json'
    m2 = tmp_path / 'docvqa_l1_v271_relay_20261202' / 'summary.json'
    m1.parent.mkdir(parents=True)
    m2.parent.mkdir(parents=True)

    # Prepare OfficeQA 40r seed and SpreadsheetBench reuse source.
    seed = tmp_path / 'officeqa_l1_v25_40rounds_20261125' / 'epoch03' / 'task074' / 'experience_memory.json'
    seed.parent.mkdir(parents=True)
    seed.write_text('[{"source_task_id": "u1"}]')
    (tmp_path / 'officeqa_40rounds_20261125' / 'source' / 'baseline').mkdir(parents=True)
    (tmp_path / 'officeqa_40rounds_20261125' / 'baseline_complete.json').write_text(json.dumps({'state': 'complete'}))
    (tmp_path / 'spreadsheetbench_v17_skillopt400_20261118' / 'baseline').mkdir(parents=True)
    sheet_e1 = tmp_path / 'spreadsheetbench_l1_v20_20261121' / 'epoch01' / 'train' / 'summary.json'
    sheet_e1.parent.mkdir(parents=True)
    sheet_e1.write_text(json.dumps({'state': 'complete'}))

    calls = []

    async def fake_run(controller_root, after, *, reuse_from=None, sources=None, variant='v2.1',
                       benchmarks=None, child_label=None, case_seeds=None, backend_ready=None):
        calls.append({
            'benchmark': benchmarks[0],
            'variant': variant,
            'child_label': child_label,
            'reuse_from': reuse_from,
            'case_seeds': case_seeds,
            'backend_ready': backend_ready,
        })
        return {'state': 'complete', 'results': {benchmarks[0]: {'selected_test_score': 33}}}

    monkeypatch.setattr(skillopt_v21, 'run', fake_run)

    async def driver():
        task = asyncio.create_task(p3.run(tmp_path / 'relay', wait_markers=(m1, m2), poll_seconds=0.01))
        await asyncio.sleep(0.03)
        # Must still be waiting before both DocVQA markers exist.
        assert calls == []
        m1.write_text(json.dumps({'state': 'complete'}))
        await asyncio.sleep(0.03)
        assert calls == []
        m2.write_text(json.dumps({'state': 'complete'}))
        return await task

    summary = asyncio.run(driver())
    assert summary['state'] == 'complete'
    assert {(c['benchmark'], c['variant']) for c in calls} == {
        ('officeqa', 'v2.7'),
        ('officeqa', 'v2.7.1'),
        ('spreadsheetbench', 'v2.9'),
    }
    for c in calls:
        if c['benchmark'] == 'officeqa':
            assert c['reuse_from'] is None and 'officeqa_l1_v25_40rounds' in c['case_seeds']['officeqa']
        else:
            assert c['case_seeds'] is None and c['reuse_from'] == tmp_path / 'spreadsheetbench_l1_v20_20261121'

import asyncio
import json

from recipe.agent_benchmarks import alfworld_cloud_suite as alf_suite
from recipe.agent_benchmarks import post_l1_grpo_queue as grpo_q
from recipe.alfworld import l1_l2_v28_grpo as insert_mod


def test_alfworld_l1_l2_v28_assets_exist():
    assert alf_suite.V17_SKILL_PATH.exists()
    assert len(alf_suite.V17_SKILL_PATH.read_text().strip()) > 1000
    assert insert_mod.PRECOMPUTED_TEST_CASES.exists()


def test_insert_pipeline_waits_for_docvqa_then_runs_alfworld_before_spreadsheet_and_livemath(tmp_path, monkeypatch):
    events = []
    docvqa_summary = tmp_path / 'docvqa_summary.json'

    def fake_stop():
        events.append('stop_current_grpo_queue')

    async def fake_alf(root, state_map, flush):
        events.append('grpo:alfworld_l1_l2_v28')
        state_map['alfworld_l1_l2_v28'] = {'state': 'complete', 'selected_epoch': 2}
        flush()
        return {'state': 'complete'}

    async def fake_bmk(queue_root, benchmark, state_map, flush_status, **kwargs):
        events.append(f'grpo:{benchmark}')
        state_map[benchmark] = {'state': 'complete', 'selected_epoch': 1}
        flush_status()
        return {'state': 'complete', 'benchmark': benchmark}

    monkeypatch.setattr(insert_mod, 'stop_current_grpo_queue', fake_stop)
    monkeypatch.setattr(insert_mod, 'run_alfworld_l1_l2_grpo', fake_alf)
    monkeypatch.setattr(grpo_q, 'run_benchmark_rl', fake_bmk)

    async def driver():
        task = asyncio.create_task(insert_mod.run_insert_pipeline(
            output_root=tmp_path / 'alf_grpo',
            wait_docvqa_summary=docvqa_summary,
            followup_benchmarks=('spreadsheetbench', 'livemathematicianbench'),
            poll_seconds=0.01,
        ))
        await asyncio.sleep(0.03)
        assert events == []
        docvqa_summary.write_text(json.dumps({'state': 'complete', 'benchmark': 'docvqa'}))
        return await task

    res = asyncio.run(driver())
    assert res['state'] == 'complete'
    assert events == [
        'stop_current_grpo_queue',
        'grpo:alfworld_l1_l2_v28',
        'grpo:spreadsheetbench',
        'grpo:livemathematicianbench',
    ]

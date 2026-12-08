import asyncio
import json
from pathlib import Path

from recipe.agent_benchmarks import post_l1_grpo_queue as grpo_q
from recipe.agent_benchmarks import pure_l2_case_memory_6bmk as pure_l2


def test_load_pure_l2_sources_all_have_empty_l1_skills_and_valid_banks():
    for bmk in pure_l2.PURE_L2_BENCHMARKS:
        src = pure_l2.load_pure_l2_source(bmk)
        assert src['benchmark'] == bmk
        assert src['policy']['skills'] == '', f'{bmk} must have empty L1 skills'
        assert src['policy']['adapter'] is None
        seed = Path(src['case_memory_policy']['seed'])
        assert seed.exists(), f'Missing case_memory seed for {bmk}: {seed}'
    for bmk in ('spreadsheetbench', 'officeqa', 'alfworld'):
        src = pure_l2.load_pure_l2_source(bmk, dynamic=True)
        assert src['dynamic'] is True
        assert src['policy']['skills'] == ''
        assert Path(src['case_memory_policy']['seed']).exists()


def test_build_alfworld_cases_from_real_experience_memory():
    from benchmarks.alfworld.task import load_benchmark_tasks

    train_ids = [t.task_id for t in load_benchmark_tasks('train')]
    cases = pure_l2.build_alfworld_cases(pure_l2.ALFWORLD_MEMORY_PATH, train_ids)
    assert len(cases) >= 40
    train_set = set(train_ids)
    assert all(c['task_id'] in train_set for c in cases)
    assert all(c['query_text'].strip() and c['context'].strip() for c in cases)


def test_full_automatic_handoff_searchqa_l3_to_pure_l2_to_remaining_l3_grpo(tmp_path, monkeypatch):
    """End-to-end automated handoff test:
    SearchQA L3 complete -> stop legacy queue -> Pure-L2 (6 bmks, skills='') -> Remaining 4 GRPO L3.
    """
    events = []
    searchqa_summary = tmp_path / 'searchqa_summary.json'

    def fake_stop_legacy():
        events.append('stop_legacy_grpo_queue')

    async def fake_pure_l2(output_root, benchmark):
        events.append(f'pure_l2:{benchmark}')
        return {
            'state': 'complete',
            'benchmark': benchmark,
            'source_run': f'mock_{benchmark}',
            'test': {'state': 'complete', 'passed': 10, 'total': 20},
        }

    async def fake_grpo(queue_root, benchmark, state_map, flush_status, **kwargs):
        events.append(f'grpo:{benchmark}')
        state_map[benchmark] = {'state': 'complete', 'selected_epoch': 1}
        flush_status()
        return {'state': 'complete', 'benchmark': benchmark}

    monkeypatch.setattr(pure_l2, 'stop_legacy_grpo_queue', fake_stop_legacy)
    monkeypatch.setattr(pure_l2, 'run_pure_l2_benchmark', fake_pure_l2)
    monkeypatch.setattr(grpo_q, 'run_benchmark_rl', fake_grpo)
    async def fake_stop(self):
        events.append('dual_backend_stop_before_grpo')
    monkeypatch.setattr(pure_l2.DualBackend, 'stop', fake_stop)

    async def driver():
        task = asyncio.create_task(pure_l2.run_pipeline(
            output_root=tmp_path / 'pipeline',
            wait_searchqa_summary=searchqa_summary,
            pure_l2_benchmarks=pure_l2.PURE_L2_BENCHMARKS,
            grpo_benchmarks=pure_l2.REMAINING_GRPO_BENCHMARKS,
            poll_seconds=0.01,
        ))
        await asyncio.sleep(0.03)
        # Must NOT start while SearchQA L3 is still running!
        assert events == []
        # SearchQA L3 finishes and writes summary.json
        searchqa_summary.write_text(json.dumps({'state': 'complete', 'benchmark': 'searchqa'}))
        return await task

    result = asyncio.run(driver())
    assert result['state'] == 'complete'
    assert events == [
        'stop_legacy_grpo_queue',
        'pure_l2:alfworld',
        'pure_l2:livemathematicianbench',
        'pure_l2:searchqa',
        'pure_l2:spreadsheetbench',
        'pure_l2:docvqa',
        'pure_l2:officeqa',
        'dual_backend_stop_before_grpo',
        'grpo:officeqa',
        'grpo:livemathematicianbench',
        'grpo:docvqa',
        'grpo:spreadsheetbench',
    ]

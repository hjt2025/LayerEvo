import asyncio
import json
from pathlib import Path

from recipe.agent_benchmarks import post_l1_grpo_queue as grpo_q
from recipe.agent_benchmarks import skillopt_rl_adapter as rl_adapter


def test_rl_environments_rewards(tmp_path):
    catalog_path = tmp_path / 'catalog.json'
    prompt = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'q'}]
    catalog_path.write_text(json.dumps({
        'lm1': {
            'prompt': prompt,
            'correct_choice': {'label': 'B', 'text': '42'},
            'choices': [{'label': 'A', 'text': '1'}, {'label': 'B', 'text': '42'}],
        },
        'sq1': {
            'prompt': prompt,
            'answers': ['Paris', 'paris, france'],
        },
        'dv1': {
            'prompt': prompt,
            'answers': ['January 15, 2020'],
        },
    }))

    # LiveMath: 0/1 shuffled-choice correctness
    lm_env = rl_adapter.create_environment(prompt, {
        'benchmark': 'livemathematicianbench', 'catalog_path': str(catalog_path), 'task_id': 'lm1',
    })
    lm_env.step('<answer>B</answer>')
    assert lm_env.score()['reward'] == 1.0

    # SearchQA: 0/1 EM
    sq_env = rl_adapter.create_environment(prompt, {
        'benchmark': 'searchqa', 'catalog_path': str(catalog_path), 'task_id': 'sq1',
    })
    sq_env.step('<answer>paris</answer>')
    assert sq_env.score()['reward'] == 1.0
    sq_env2 = rl_adapter.create_environment(prompt, {
        'benchmark': 'searchqa', 'catalog_path': str(catalog_path), 'task_id': 'sq1',
    })
    sq_env2.step('<answer>London</answer>')
    assert sq_env2.score()['reward'] == 0.0

    # DocVQA: continuous ANLS in [0, 1]
    dv_env = rl_adapter.create_environment(prompt, {
        'benchmark': 'docvqa', 'catalog_path': str(catalog_path), 'task_id': 'dv1',
    })
    dv_env.step('<answer>January 15, 2021</answer>')
    dv_score = dv_env.score()
    assert 0.8 < dv_score['reward'] < 1.0
    assert dv_score['passed'] is False

    # Truncation zeros out reward
    dv_env.mark_truncated('length')
    assert dv_env.score()['reward'] == 0.0


def test_select_global_best_prefers_anls_for_docvqa_and_passed_for_others(tmp_path):
    # DocVQA: v1.7 E2 has higher ANLS (0.9065) than v2.4 E3 (0.9018)
    for name, ep, passed, anls in [
        ('docvqa_v17_skillopt_20261130', 2, 315, 0.9065),
        ('docvqa_l1_v24_relay_20261202', 3, 308, 0.9018),
    ]:
        tdir = tmp_path / name / f'epoch{ep:02d}' / 'test'
        tdir.mkdir(parents=True)
        (tdir / 'summary.json').write_text(json.dumps({
            'state': 'complete', 'total': 374, 'passed': passed, 'mean_anls': anls,
        }))
        (tdir / 'input.json').write_text(json.dumps({'policy': {'skills': f'skill-{name}'}}))

    winner = grpo_q.select_global_best('docvqa', runs_root=tmp_path)
    assert winner['run_name'] == 'docvqa_v17_skillopt_20261130'
    assert winner['epoch'] == 2
    assert abs(winner['primary_score'] - 0.9065) < 1e-6

    # LiveMath: v2.7.1 E3 (48) beats v2.7 E1 (42), and preserves case_memory_policy.json
    for name, ep, passed in [
        ('livemathematicianbench_l1_v27_relay_20261202', 1, 42),
        ('livemathematicianbench_l1_v271_relay_20261202', 3, 48),
    ]:
        tdir = tmp_path / name / f'epoch{ep:02d}' / 'test'
        tdir.mkdir(parents=True)
        (tdir / 'summary.json').write_text(json.dumps({'state': 'complete', 'total': 125, 'passed': passed}))
        (tdir / 'input.json').write_text(json.dumps({'policy': {'skills': f'skill-{name}', '_internal': 1}}))
        (tmp_path / name / 'case_memory_policy.json').write_text(json.dumps({'seed': '/tmp/seed.json'}))

    lm_winner = grpo_q.select_global_best('livemathematicianbench', runs_root=tmp_path)
    assert lm_winner['run_name'] == 'livemathematicianbench_l1_v271_relay_20261202'
    assert lm_winner['epoch'] == 3
    assert lm_winner['primary_score'] == 48
    assert '_internal' not in lm_winner['policy']
    assert lm_winner['case_memory_policy'] == {'seed': '/tmp/seed.json'}

    # SpreadsheetBench: v2.7 E2 (68) beats v2.1 E1 (67)
    for name, ep, passed in [
        ('spreadsheetbench_l1_v21_20261122', 1, 67),
        ('spreadsheetbench_l1_v27_20261126', 2, 68),
    ]:
        tdir = tmp_path / name / f'epoch{ep:02d}' / 'test'
        tdir.mkdir(parents=True)
        (tdir / 'summary.json').write_text(json.dumps({'state': 'complete', 'total': 280, 'passed': passed}))
        (tdir / 'input.json').write_text(json.dumps({'policy': {'skills': f'skill-{name}'}}))
    sb_winner = grpo_q.select_global_best('spreadsheetbench', runs_root=tmp_path)
    assert sb_winner['run_name'] == 'spreadsheetbench_l1_v27_20261126'
    assert sb_winner['epoch'] == 2
    assert sb_winner['primary_score'] == 68


def test_post_l1_grpo_queue_waits_for_markers_then_runs_sequentially(tmp_path, monkeypatch):
    m1 = tmp_path / 'm1.json'
    m2 = tmp_path / 'm2.json'
    order = []

    async def fake_run_bmk(queue_root, benchmark, state_map, flush_status, **kwargs):
        order.append(benchmark)
        state_map[benchmark] = {'state': 'complete'}
        flush_status()
        return {'state': 'complete', 'benchmark': benchmark}

    monkeypatch.setattr(grpo_q, 'run_benchmark_rl', fake_run_bmk)

    async def driver():
        task = asyncio.create_task(grpo_q.run(
            tmp_path / 'grpo_q',
            benchmarks=('livemathematicianbench', 'docvqa', 'searchqa', 'officeqa'),
            wait_markers=(m1, m2),
            poll_seconds=0.01,
        ))
        await asyncio.sleep(0.03)
        assert order == []
        m1.write_text(json.dumps({'state': 'complete'}))
        await asyncio.sleep(0.03)
        assert order == []
        m2.write_text(json.dumps({'state': 'complete'}))
        return await task

    summary = asyncio.run(driver())
    assert summary['state'] == 'complete'
    assert order == ['livemathematicianbench', 'docvqa', 'searchqa', 'officeqa']

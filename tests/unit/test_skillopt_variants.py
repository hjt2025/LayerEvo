import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from recipe.agent_benchmarks import isolated_l1 as iso, long_context, reflection_evidence_v23 as quality
from recipe.agent_benchmarks import skillopt_variants as queue, skillopt_v21 as runner
from recipe.agent_benchmarks.run_suite import read, write


def test_verbatim_reflection_chunks_preserve_all_text_without_summarizing(tmp_path, monkeypatch):
    model = SimpleNamespace(raw_reflection=True, reflection_input_tokens=1600, base_protocol='Public tools')
    monkeypatch.setattr(iso, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: range(len(s)//4)))
    async def forbidden(*args, **kwargs):
        raise AssertionError('Raw reflection must never summarize input')
    monkeypatch.setattr(iso.summary, 'summarize_row', forbidden)
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Public question',
        'steps': [{'action': 'print data\n'*1500, 'observation': 'header|1988|47802|millions\n'*1200}]}]
    before = deepcopy(rows)
    prompts = asyncio.run(iso.context(model, rows, iso.SUCCESS, tmp_path))
    assert isinstance(prompts, list) and len(prompts) > 1
    parts = [json.loads(p.split('do not invent missing links.\n', 1)[1])['fragments'] for p in prompts]
    for field in ['action', 'observation']:
        reconstructed = ''.join(f['text'] for group in parts for f in group if f['field'] == field)
        assert reconstructed == rows[0]['steps'][0][field]
    assert rows == before
    assert read(tmp_path/'receipt.json')['pre_summary'] is False


def test_parallel_raw_preparation_initializes_lazy_tokenizer_on_main_thread(tmp_path, monkeypatch):
    calls = []
    def tokenizer():
        assert threading.current_thread() is threading.main_thread()
        calls.append('initialized')
        return SimpleNamespace(encode=lambda text: range(len(text)//4))
    monkeypatch.setattr(iso, 'tokenizer', tokenizer)
    model = SimpleNamespace(raw_reflection=True, reflection_input_tokens=4000, base_protocol='Public tools')
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Public task',
             'steps': [{'action': 'read', 'observation': 'value=4.826 percent'}]}]
    async def run():
        return await asyncio.gather(iso.context(model, rows, iso.SUCCESS, tmp_path/'a'),
                                    iso.context(model, rows, iso.OTHER, tmp_path/'b'))
    assert len(asyncio.run(run())) == 2 and len(calls) == 2


def test_task_aware_recompression_retains_task_purpose_and_complete_prior_text(tmp_path):
    prompts = []
    long = 'context '*60+'CRITICAL: amount=4.826; unit=percent.'+' suffix'*60
    def call(prompt):
        prompts.append(prompt)
        return (long if len(prompts) == 1 else 'Observed amount=4.826; original unit=percent.'), SimpleNamespace(usage=None)
    model = SimpleNamespace(_ask_text_once=call, max_evolution_attempts=5,
                            summary_purpose='Recover a supported successful workflow')
    result = asyncio.run(quality.compress(model, 'CURRENT_TASK: extract Treasury rate',
        'source feedback: amount=4.826; unit=percent', tmp_path/'summary.json', 120, lambda s: len(s)//4))
    assert '4.826' in result
    assert long in prompts[1] and 'CURRENT_TASK' in prompts[1]
    assert 'Recover a supported successful workflow' in prompts[1]
    assert 'do not calculate, convert units' in prompts[0]
    assert 'no word-count target' in prompts[0]


def test_quality_summary_retries_new_calculations_instead_of_replacing_observed_operands(tmp_path):
    calls = []
    def call(prompt):
        calls.append(prompt)
        return ('Minimum gap=0.272' if len(calls) == 1 else
                '13-week=4.554 percent; 26-week=4.826 percent'), SimpleNamespace(usage=None)
    model = SimpleNamespace(_ask_text_once=call, max_evolution_attempts=5)
    result = asyncio.run(quality.compress(model, 'Treasury rate task',
        '13-week rate 4.554 percent; 26-week rate 4.826 percent',
        tmp_path/'summary.json', 200, lambda s: len(s)//4))
    assert '4.554' in result and '4.826' in result
    assert 'Unsupported numbers' in calls[1]
    assert '0.272' not in result


def test_summary_numeric_check_reassembles_raw_fragments_instead_of_using_offsets():
    content = json.dumps([{'step': 1, 'field': 'observation', 'offset': 0, 'text': 'rate=4.'},
                          {'step': 1, 'field': 'observation', 'offset': 7, 'text': '826 percent'}])
    assert quality.source_text(content) == 'rate=4.826 percent'
    assert quality.numbers(quality.source_text(content)) == {quality.Decimal('4.826')}
    assert quality.numbers('derived gap=.235') == {quality.Decimal('0.235')}
    assert quality.numbers(r'53: first\n1701: second\\n3828: third\t4066') == {
        quality.Decimal(n) for n in ['53', '1701', '3828', '4066']}


def test_summary_numeric_guard_handles_extreme_exponents_without_rounding_or_overflow():
    exact = '1.123456789012345678901234567890123456789'
    assert quality.numbers('1e10000000 -1e-10000000 '+exact) == {
        quality.Decimal('1e10000000'), quality.Decimal('-1e-10000000'), quality.Decimal(exact)}
    assert quality.numbers('1.00 1.0 1') == {quality.Decimal('1')}
    with pytest.raises(ValueError, match='verbatim input'):
        quality.numbers('1e999999999999999999999999999999999999999')


def test_quality_long_trajectory_keeps_all_steps_with_room_for_factual_summaries(tmp_path):
    calls = []
    fact = 'read treasury.txt; table yield; year=1988; amount=47802 millions; result=ValueError. '
    def call(prompt):
        calls.append(prompt)
        return fact * 4, SimpleNamespace(usage=None)
    model = SimpleNamespace(max_evolution_attempts=5, _ask_text_once=call)
    row = {'sample': 1, 'passed': False, 'steps': [
        {'action': 'read treasury.txt', 'observation': fact * 200} for _ in range(24)]}
    original = deepcopy(row)
    result = asyncio.run(quality.summarize_row(model, 'Extract original amounts', row,
        tmp_path, lambda text: len(text)//4))
    record = read(tmp_path/'summary.json')
    assert min(record['step_budgets']) >= quality.MINIMUM_STEP_CHARACTERS
    assert len(iso.base.dump({'steps': result['steps']})) <= record['maximum_characters']
    assert len(calls) == 24 and row == original
    assert [s['step'] for s in result['steps']] == list(range(1, 25))
    assert all('ValueError' in s['observation'] for s in result['steps'])


def test_quality_budget_redistributes_short_step_space_to_long_steps():
    short = {'action': 'read', 'observation': 'ok'}
    long = {'action': 'read table', 'observation': 'actual table values '*2000}
    row = {'sample': 1, 'passed': True, 'steps': [short]*23+[long]}
    maximum, budgets = quality.allocate_budgets(row, 24000)
    assert all(b < quality.MINIMUM_STEP_CHARACTERS for b in budgets[:23])
    assert budgets[-1] == quality.MAXIMUM_STEP_CHARACTERS
    assert maximum == 24000
    maximum, budgets = quality.allocate_budgets({**row, 'steps': [long]*30}, 5000)
    assert min(budgets) >= quality.MINIMUM_STEP_CHARACTERS and maximum > 5000


def test_quality_numeric_retry_returns_to_source_instead_of_compressing_invalid_text(tmp_path):
    bad = 'Invented difference=.272; '*100
    prompts = []
    def call(prompt):
        prompts.append(prompt)
        return (bad if len(prompts) == 1 else '13-week=4.554; 26-week=4.826 percent'), SimpleNamespace(usage=None)
    model = SimpleNamespace(max_evolution_attempts=5, _ask_text_once=call)
    asyncio.run(quality.compress(model, 'Rate task', 'SOURCE: 13-week=4.554; 26-week=4.826 percent',
        tmp_path/'summary.json', 300, lambda text: len(text)//4))
    assert 'SOURCE:' in prompts[1] and bad not in prompts[1]


def test_quality_length_retry_uses_gentle_target_not_half_budget(tmp_path):
    prompts = []
    def call(prompt):
        prompts.append(prompt)
        return ('actual read '*100 if len(prompts) == 1 else 'read table; amount=4.826 percent'), SimpleNamespace(usage=None)
    model = SimpleNamespace(max_evolution_attempts=5, _ask_text_once=call)
    asyncio.run(quality.compress(model, 'Read rates', 'read table; amount=4.826 percent',
        tmp_path/'summary.json', 1000, lambda text: len(text)//4))
    assert 'Maximum 850 characters' in prompts[1]


def test_quality_summary_exhaustion_falls_back_to_complete_verbatim_chunks(tmp_path, monkeypatch):
    from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
    calls = []
    async def fail(*args, **kwargs):
        calls.append('summary')
        raise ModelAttemptsExhausted({'path': 'summary.json', 'attempts': 5, 'last_error': 'too long'})
    monkeypatch.setattr(quality, 'summarize_row', fail)
    monkeypatch.setattr(iso, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: range(len(s)//4)))
    model = SimpleNamespace(summary_module=quality, reflection_input_tokens=1600, base_protocol='Public tools')
    rows = [{'sample': 1, 'passed': True, 'initial_observation': 'Public task',
             'steps': [{'action': 'read actual table '*1000, 'observation': 'rate=4.826 percent '*1000}]}]
    result = asyncio.run(iso.context(model, rows, iso.SUCCESS, tmp_path))
    assert calls == ['summary'] and isinstance(result, list)
    parts = [json.loads(p.split('do not invent missing links.\n', 1)[1])['fragments'] for p in result]
    for field in ['action', 'observation']:
        assert ''.join(f['text'] for group in parts for f in group if f['field'] == field) == rows[0]['steps'][0][field]
    receipt = read(tmp_path/'receipt.json')
    assert receipt['mode'] == 'verbatim_fallback' and receipt['summary_attempts_reset'] is False
    assert max(receipt['input_tokens']) <= 1600


def reuse_fixture(tmp_path):
    old, new = tmp_path/'old', tmp_path/'new'
    ids = ['task:a', 'task:b']
    policy = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}
    write(new/'splits.json', {'train': ids[:1], 'val': ids[1:], 'test': []})
    phase = old/'epoch01/train'
    write(phase/'input.json', {'policy': policy, 'ids': ids, 'samples': 8})
    write(phase/'summary.json', {'state': 'complete', 'total': 16, 'errors': 0})
    for i in range(1, 9):
        write(phase/f'sample{i:02d}.json', [{'task_id': task, 'sample': i} for task in ids])
    return old, new


def test_variants_reuse_only_identical_initial_trajectories_without_copying_old_reflections(tmp_path):
    old, new = reuse_fixture(tmp_path)
    write(old/'epoch01/analyses/old.json', {'unsafe': 'old mixed context'})
    runner.reuse_initial(new, old)
    assert (new/'epoch01/train/sample01.json').stat().st_ino == (old/'epoch01/train/sample01.json').stat().st_ino
    assert not (new/'epoch01/analyses').exists()
    assert read(new/'trajectory_reuse.json')['trajectories'] == 16
    runner.reuse_initial(new, old)


def test_reuse_rejects_nonempty_skill_and_incomplete_samples_before_writing(tmp_path):
    old, new = reuse_fixture(tmp_path)
    descriptor = read(old/'epoch01/train/input.json'); descriptor['policy']['skills'] = 'different skill'
    write(old/'epoch01/train/input.json', descriptor)
    with pytest.raises(ValueError, match='no-skill'):
        runner.reuse_initial(new, old)
    assert not (new/'epoch01').exists()


def test_three_versions_wait_for_v2_then_start_independent_parallel_branches(tmp_path, monkeypatch):
    events = []; previous = tmp_path/'skillopt_v20_20261121'
    write(previous/'backend_state.json', {'adapter': '', 'tool_calling': True, 'gpus': 2})
    async def wait(root, after): events.append('v2-complete')
    async def ensure(root):
        assert events == ['v2-complete']; events.append('128K-ready')
    async def run(root, after, **kwargs):
        assert '128K-ready' in events
        assert kwargs['reuse_from'] == previous
        assert kwargs['backend_ready']['gpus'] == 2
        events.append(kwargs['variant']); await asyncio.sleep(0)
        return {'state': 'complete'}
    monkeypatch.setattr(queue, 'wait_for', wait)
    monkeypatch.setattr(queue.long_context, 'ensure', ensure)
    monkeypatch.setattr(queue.skillopt_v21, 'run', run)
    asyncio.run(queue.run(tmp_path/'variants_20261122', previous/'summary.json', previous))
    assert events == ['v2-complete', '128K-ready', 'v2.1', 'v2.2', 'v2.3']


def test_deferred_model_update_scripts_are_valid_python():
    compile(long_context.UPDATE_PRIMARY, '<primary updater>', 'exec')
    compile(long_context.UPDATE_CLOUD, '<cloud updater>', 'exec')


def test_abandoned_office_branch_is_never_prepared_or_resumed(tmp_path, monkeypatch):
    root = tmp_path/'skillopt_v21_day'; runs = tmp_path/'runs'
    write(root/'backend_state.json', {'adapter': '', 'tool_calling': True, 'gpus': 2})
    child = runs/'officeqa_l1_v21_day'
    write(child/'abandoned.json', {'state': 'abandoned', 'reason': 'User cancelled this benchmark',
                                 'completed_epochs': [{'epoch': 1}]})
    monkeypatch.setattr(runner, 'RUNS', runs)
    async def wait(*args): pass
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, *args): pass
    calls = []
    def prepare(output, name, *args): calls.append(name)
    async def run(output, *args, **kwargs):
        write(output/'summary.json', {'baseline': {'passed': 48}, 'selected_test_score': 67})
    monkeypatch.setattr(runner, 'wait_for', wait)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    monkeypatch.setattr(runner, 'prepare', prepare)
    monkeypatch.setattr(runner.sheet, 'run', run)
    result = asyncio.run(runner.run(root, tmp_path/'after',
        sources={name: tmp_path/name for name in ['officeqa', 'spreadsheetbench']}))
    assert calls == ['spreadsheetbench']
    assert result['abandoned_benchmarks'] == ['officeqa']
    assert result['results']['officeqa']['state'] == 'abandoned'
    assert not (child/'summary.json').exists()


def test_shared_child_lock_prevents_two_controllers_evolving_same_benchmark(tmp_path):
    visits = []; active = 0
    async def one(name):
        nonlocal active
        async with runner.benchmark_lock(tmp_path/'child'):
            active += 1
            assert active == 1
            visits.append(name)
            await asyncio.sleep(.01)
            active -= 1
    async def run(): await asyncio.gather(one('pair'), one('office-only'))
    asyncio.run(run())
    assert visits == ['pair', 'office-only']


def test_office_only_controller_uses_existing_child_without_starting_spreadsheet(tmp_path, monkeypatch):
    root = tmp_path/'office_controller'; runs = tmp_path/'runs'
    write(root/'backend_state.json', {'adapter': '', 'tool_calling': True, 'gpus': 2})
    monkeypatch.setattr(runner, 'RUNS', runs)
    async def wait(*args): pass
    class Backend:
        def __init__(self, *args, **kwargs): pass
        async def ensure(self, *args): pass
    monkeypatch.setattr(runner, 'wait_for', wait)
    monkeypatch.setattr(runner, 'DualBackend', Backend)
    calls = []
    monkeypatch.setattr(runner, 'prepare', lambda output, name, *args: calls.append((name, output.name)))
    async def run(output, *args, **kwargs):
        write(output/'summary.json', {'baseline': {'passed': 22}, 'selected_test_score': 24})
    monkeypatch.setattr(runner.sheet, 'run', run)
    result = asyncio.run(runner.run(root, tmp_path/'after', sources={'officeqa': tmp_path/'old'},
        variant='v2.3', benchmarks=['officeqa'], child_label='v23_original'))
    assert calls == [('officeqa', 'officeqa_l1_v23_original')]
    assert list(result['results']) == ['officeqa']
    assert not list(runs.glob('spreadsheetbench*'))


def test_early_v21_is_waited_on_instead_of_started_a_second_time(tmp_path, monkeypatch):
    root = tmp_path/'variants_20261122'; previous = tmp_path/'skillopt_v20_20261121'
    write(previous/'backend_state.json', {'adapter': '', 'tool_calling': True, 'gpus': 2})
    write(root/'external_versions.json', {'v2.1': {'unit': 'v21.service'}})
    calls = []
    async def wait(folder, after):
        if 'skillopt_v21_' in str(after):
            write(after, {'state': 'complete', 'version': 'v2.1'})
    async def upgrade(folder, units): assert units == ['v21.service']
    async def run(folder, after, **kwargs):
        calls.append(kwargs['variant']); return {'state': 'complete'}
    monkeypatch.setattr(queue, 'wait_for', wait)
    monkeypatch.setattr(queue.long_context, 'upgrade', upgrade)
    monkeypatch.setattr(queue.skillopt_v21, 'run', run)
    asyncio.run(queue.run(root, previous/'summary.json', previous))
    assert calls == ['v2.2', 'v2.3']
    assert read(root/'summary.json')['versions']['v2.1']['version'] == 'v2.1'

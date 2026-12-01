from recipe.agent_benchmarks import priority_batches as batches
from recipe.agent_benchmarks.run_suite import write, read


def test_secondary_waits_for_both_primary_summaries_and_completed_jobs_are_not_restarted(tmp_path, monkeypatch):
    primary = [{'unit': name+'.service', 'summary': str(tmp_path/name/'summary.json')} for name in ['v21', 'v22']]
    secondary = [{'unit': name+'.service', 'summary': str(tmp_path/name/'summary.json')} for name in ['v23', 'public']]
    config = {'primary': primary, 'secondary': secondary}; calls = []
    running = {'v21.service', 'v22.service', 'v23.service'}
    monkeypatch.setattr(batches, 'active', lambda unit: unit in running)
    def control(action, unit):
        calls.append((action, unit))
        if action == 'stop': running.discard(unit)
        else: running.add(unit)
    monkeypatch.setattr(batches, 'control', control)
    write(tmp_path/'public/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['batch'] == 'v2.1 + v2.2'
    assert calls == [('stop', 'v23.service')]
    write(tmp_path/'v21/summary.json', {'state': 'complete'})
    batches.tick(tmp_path, config)
    assert not (tmp_path/'secondary_released.json').exists()
    write(tmp_path/'v22/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['batch'] == 'remaining experiments'
    assert calls[-1] == ('start', 'v23.service')
    assert all(unit != 'public.service' for _, unit in calls)
    write(tmp_path/'v23/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['state'] == 'complete'
    assert read(tmp_path/'summary.json')['state'] == 'complete'


def test_startup_gates_are_persistent_until_priority_release(tmp_path):
    root = tmp_path/'schedule'; root.mkdir()
    units = tmp_path/'units'
    batches.install_gates(root, [{'unit': 'v23.service'}], units)
    gate = (units/'v23.service.d/zzz-priority-batch.conf').read_text()
    assert 'ConditionPathExists='+str(root/'secondary_released.json') in gate


def test_v25_runs_after_both_priorities_and_before_other_pending_experiments(tmp_path, monkeypatch):
    jobs = {name: {'unit': name+'.service', 'summary': str(tmp_path/name/'summary.json')}
            for name in ['v21', 'v22', 'v25', 'v23']}
    config = {'primary': [jobs['v21'], jobs['v22']], 'next': [jobs['v25']],
              'next_batch': 'v2.5', 'secondary': [jobs['v23']]}
    running = {'v21.service', 'v22.service', 'v25.service'}; calls = []
    monkeypatch.setattr(batches, 'active', lambda unit: unit in running)
    def control(action, unit):
        calls.append((action, unit))
        if action == 'stop': running.discard(unit)
        else: running.add(unit)
    monkeypatch.setattr(batches, 'control', control)
    batches.tick(tmp_path, config)
    assert calls == [('stop', 'v25.service')]
    write(tmp_path/'v21/summary.json', {'state': 'complete'})
    batches.tick(tmp_path, config)
    assert not (tmp_path/'primary_completed.json').exists()
    write(tmp_path/'v22/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['batch'] == 'v2.5'
    assert calls[-1] == ('start', 'v25.service')
    assert not (tmp_path/'secondary_released.json').exists()
    write(tmp_path/'v25/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['batch'] == 'remaining experiments'
    assert calls[-1] == ('start', 'v23.service')
    batches.install_gates(tmp_path, [jobs['v25']], tmp_path/'units', marker='primary_completed.json')
    assert str(tmp_path/'primary_completed.json') in (tmp_path/'units/v25.service.d/zzz-priority-batch.conf').read_text()


def test_office_branches_run_while_spreadsheet_priorities_continue(tmp_path, monkeypatch):
    jobs = {name: {'unit': name+'.service', 'summary': str(tmp_path/name/'summary.json')}
            for name in ['sheet21', 'office23']}
    config = {'primary': [jobs['sheet21']], 'secondary': [], 'concurrent': [jobs['office23']]}
    running = {'sheet21.service'}; calls = []
    monkeypatch.setattr(batches, 'active', lambda unit: unit in running)
    def control(action, unit):
        calls.append((action, unit)); running.add(unit)
    monkeypatch.setattr(batches, 'control', control)
    state = batches.tick(tmp_path, config)
    assert calls == [('start', 'office23.service')]
    assert state['pending_concurrent'] == ['office23.service']
    write(tmp_path/'sheet21/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['state'] == 'running'
    assert not (tmp_path/'summary.json').exists()
    write(tmp_path/'office23/summary.json', {'state': 'complete'})
    assert batches.tick(tmp_path, config)['state'] == 'complete'


def test_paused_office_jobs_resume_one_at_a_time_on_distinct_completion_events(tmp_path, monkeypatch):
    jobs = {name: {'unit': name+'.service', 'summary': str(tmp_path/name/'summary.json')}
            for name in ['sheet21', 'office25', 'office23', 'office24']}
    config = {'primary': [jobs['sheet21']], 'secondary': [], 'concurrent': [jobs['office25']],
              'deferred': [jobs['office23'], jobs['office24']],
              'completion_watch': [jobs['sheet21'], jobs['office25']]}
    running = {'sheet21.service', 'office25.service', 'office23.service', 'office24.service'}
    calls = []
    monkeypatch.setattr(batches, 'active', lambda unit: unit in running)
    def control(action, unit):
        calls.append((action, unit))
        if action == 'stop': running.discard(unit)
        else: running.add(unit)
    monkeypatch.setattr(batches, 'control', control)
    state = batches.tick(tmp_path, config)
    assert state['paused_deferred'] == ['office23.service', 'office24.service']
    assert calls == [('stop', 'office23.service'), ('stop', 'office24.service')]
    write(tmp_path/'office25/summary.json', {'state': 'complete'})
    state = batches.tick(tmp_path, config)
    assert state['paused_deferred'] == ['office24.service']
    assert calls[-1] == ('start', 'office23.service')
    marker = tmp_path/'deferred_releases/office23.service.json'
    assert marker.exists()
    marker.unlink()  # Recover a crash between ledger persistence and gate creation.
    batches.tick(tmp_path, config)
    assert marker.exists() and calls.count(('start', 'office23.service')) == 1
    assert not (tmp_path/'deferred_releases/office24.service.json').exists()
    write(tmp_path/'office23/summary.json', {'state': 'complete'})
    batches.tick(tmp_path, config)
    assert calls[-1] == ('start', 'office24.service')
    assert (tmp_path/'deferred_releases/office24.service.json').exists()

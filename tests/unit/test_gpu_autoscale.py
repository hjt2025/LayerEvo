import asyncio
import os
from copy import deepcopy
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks.concurrency import Slots
from recipe.agent_benchmarks.gpu_autoscale import decide
from recipe.agent_benchmarks import gpu_autoscale
from recipe.agent_benchmarks import long_context
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_proxy import RequestAdmission


def hosts(cache=.3, util=70):
    return [{'host': name, 'healthy': True, 'running': 4, 'waiting': 0, 'cache': cache,
             'gpu_util': util, 'preemptions': 0, 'errors': 0} for name in ['local', 'lab', 'cloud']]


POLICY = {'reflection': 8, 'officeqa': 16, 'spreadsheetbench': 32, 'long_reflection': 2}


def test_spare_capacity_raises_request_and_worker_limits_with_hard_caps():
    target, policy, reason, _ = decide(hosts(), {'waiting': 8}, [], POLICY, 24)
    assert target == 28 and policy['reflection'] == 10 and policy['officeqa'] == 18
    assert reason == 'available capacity'
    for _ in range(30):
        target, policy, _, _ = decide(hosts(), {'waiting': 8}, [], policy, target)
    assert target == 64 and policy['reflection'] == 16 and policy['officeqa'] == 32
    assert policy['spreadsheetbench'] == 48
    assert decide(hosts(util=100), {}, [], POLICY, 24)[0] == 28


def test_preemption_and_timeouts_back_off_even_with_high_gpu_utilization():
    old = hosts(.8, 100); new = deepcopy(old); new[0]['preemptions'] = 1
    target, policy, _, _ = decide(new, {'waiting': 20}, old, POLICY, 40)
    assert target == 32 and policy['reflection'] < POLICY['reflection']
    assert decide(old, {'errors_since_last_sample': 1}, old, POLICY, 40)[0] == 32


def test_one_hot_gpu_does_not_idle_the_other_two_cards_by_reducing_global_limit():
    rows = hosts(); rows[2]['cache'] = .94
    target, _, reason, stats = decide(rows, {'waiting': 10}, [], POLICY, 24)
    assert target == 28 and reason == 'rebalance hot replica; use spare cards'
    assert not stats['shared_pressure']


def test_missing_replica_lowers_admission_and_no_work_does_not_increase_limits():
    rows = hosts(); rows[0] = {'host': 'local', 'healthy': False}
    assert decide(rows, {}, [], POLICY, 40)[0] == 16
    rows = hosts(util=0)
    for row in rows: row['running'] = 0
    target, policy, reason, _ = decide(rows, {}, [], POLICY, 24)
    assert target == 24 and policy == POLICY and reason == 'hold'


def test_intentionally_disabled_cloud_is_not_sampled_or_counted_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_autoscale, 'CONFIG', tmp_path)
    write(tmp_path/'inference_extra_replicas.json', {'enabled': False, 'replicas': []})
    assert [h[0] for h in gpu_autoscale.monitored_hosts()] == ['local', 'lab']
    target, _, reason, _ = decide(hosts()[:2], {'waiting': 8}, [], POLICY, 16)
    assert target == 20 and reason == 'available capacity'
    rows = hosts()[:2]; rows[0] = {'host': 'local', 'healthy': False}
    assert decide(rows, {}, [], POLICY, 24)[0] == 8


def test_context_readiness_does_not_contact_disabled_cloud(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_autoscale, 'CONFIG', tmp_path)
    write(tmp_path/'inference_extra_replicas.json', {'enabled': False})
    calls = []
    def request(port, path='/v1/models', body=None):
        calls.append(port)
        if path == '/v1/models': return {'data': [{'max_model_len': 131072}]}
        return {'max_context_tokens': 32768 if port == 18092 else 131072}
    monkeypatch.setattr(long_context, 'request', request)
    assert long_context.ready()
    assert 28093 not in calls


def test_dynamic_worker_limit_changes_do_not_cancel_running_work(tmp_path):
    path = tmp_path/'policy.json'; write(path, {'reflection': 2})
    async def run():
        slots = Slots('reflection', 8, path=path)
        await slots.__aenter__(); await slots.__aenter__()
        write(path, {'reflection': 1})
        entered = asyncio.Event()
        async def pending():
            async with slots: entered.set()
        task = asyncio.create_task(pending())
        await asyncio.sleep(.01)
        assert slots.active == 2 and not entered.is_set()
        await slots.__aexit__()
        await asyncio.sleep(.01)
        assert slots.active == 1 and not entered.is_set()
        await slots.__aexit__()
        await asyncio.wait_for(task, 1)
        assert entered.is_set() and slots.active == 0
    asyncio.run(run())


def test_request_admission_hot_loads_policy_and_counts_only_server_failures(tmp_path):
    path = tmp_path/'admission.json'; admission = RequestAdmission(path)
    assert admission.snapshot()['limit'] is None
    write(path, {'limit': 24}); assert admission.snapshot()['limit'] == 24
    admission.record(400, b'maximum context length')
    admission.record(503, b'timed out')
    assert admission.snapshot()['errors'] == 1 and admission.snapshot()['timeouts'] == 1


def test_context_upgrade_thaws_external_experiment_when_upgrade_fails(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(long_context, 'ready', lambda: False)
    monkeypatch.setattr(long_context.subprocess, 'check_output', lambda *a, **k: 'running')
    def run(args, **kwargs):
        calls.append(args); return SimpleNamespace(returncode=0)
    monkeypatch.setattr(long_context.subprocess, 'run', run)
    async def fail(root): raise RuntimeError('startup failure')
    monkeypatch.setattr(long_context, 'ensure', fail)
    with pytest.raises(RuntimeError, match='startup failure'):
        asyncio.run(long_context.upgrade(tmp_path, ['experiment.service']))
    assert ['systemctl', '--user', 'freeze', 'experiment.service'] in calls
    assert ['systemctl', '--user', 'thaw', 'experiment.service'] in calls
    assert not (tmp_path/'paused_for_context_upgrade.json').exists()


def test_cleanup_cannot_thaw_another_live_upgrade_owner(tmp_path, monkeypatch):
    marker = tmp_path/'paused_for_context_upgrade.json'
    write(marker, {'units': ['experiment.service'], 'owner_pid': os.getpid()})
    calls = []
    monkeypatch.setattr(long_context.subprocess, 'run', lambda args, **kw: calls.append(args))
    long_context.thaw(tmp_path, only_if_owner_dead=True)
    assert marker.exists() and calls == []
    long_context.thaw(tmp_path)
    assert not marker.exists() and len(calls) == 1


def test_concurrent_controllers_serialize_context_upgrades(tmp_path, monkeypatch):
    active = 0; visits = []
    async def work(root, units):
        nonlocal active
        active += 1
        assert active == 1
        visits.extend(units)
        await asyncio.sleep(.01)
        active -= 1
    monkeypatch.setattr(long_context, 'upgrade_locked', work)
    async def run():
        await asyncio.gather(long_context.upgrade(tmp_path, ['v22']),
                             long_context.upgrade(tmp_path, ['cohort']))
    asyncio.run(run())
    assert visits == ['v22', 'cohort'] and active == 0


def test_spare_cloud_headroom_ramps_limit_and_cloud_weight(tmp_path, monkeypatch):
    rows = [
        {'host': 'local', 'healthy': True, 'running': 9, 'waiting': 0, 'cache': .83, 'gpu_util': 100, 'preemptions': 0, 'errors': 0},
        {'host': 'lab', 'healthy': True, 'running': 9, 'waiting': 0, 'cache': .85, 'gpu_util': 100, 'preemptions': 0, 'errors': 0},
        {'host': 'cloud', 'healthy': True, 'running': 9, 'waiting': 0, 'cache': .61, 'gpu_util': 46, 'preemptions': 0, 'errors': 0},
    ]
    target, policy, reason, _ = decide(rows, {'waiting': 22}, rows, POLICY, 27)
    assert target == 30 and policy['officeqa'] == 18 and reason == 'spare replica headroom'

    monkeypatch.setattr(gpu_autoscale, 'CONFIG', tmp_path)
    write(tmp_path/'inference_extra_replicas.json', {
        'enabled': True, 'replicas': [{'endpoint': 'http://127.0.0.1:28093', 'ssh': 'layerevo-cloud', 'weight': 1}]
    })
    gpu_autoscale.balance_cloud(rows)
    assert read(tmp_path/'inference_extra_replicas.json')['replicas'][0]['weight'] == 2


def test_single_cloud_preemption_rebalances_cloud_without_slashing_global_limit(tmp_path, monkeypatch):
    old = [
        {'host': 'local', 'healthy': True, 'running': 7, 'waiting': 0, 'cache': .40, 'gpu_util': 100, 'preemptions': 10, 'errors': 0},
        {'host': 'lab', 'healthy': True, 'running': 6, 'waiting': 0, 'cache': .35, 'gpu_util': 100, 'preemptions': 12, 'errors': 0},
        {'host': 'cloud', 'healthy': True, 'running': 12, 'waiting': 0, 'cache': .82, 'gpu_util': 50, 'preemptions': 5, 'errors': 0},
    ]
    new = deepcopy(old)
    new[2]['preemptions'] = 11
    target, policy, reason, stats = decide(new, {'waiting': 15}, old, POLICY, 28)
    assert target == 28 and policy == POLICY
    assert reason == 'single-replica preemption; rebalance hot replica'
    assert not stats['shared_pressure']

    monkeypatch.setattr(gpu_autoscale, 'CONFIG', tmp_path)
    write(tmp_path/'inference_extra_replicas.json', {
        'enabled': True, 'replicas': [{'endpoint': 'http://127.0.0.1:28093', 'ssh': 'layerevo-cloud', 'weight': 2}]
    })
    gpu_autoscale.balance_cloud(new, old)
    assert read(tmp_path/'inference_extra_replicas.json')['replicas'][0]['weight'] == 1

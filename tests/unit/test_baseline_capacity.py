import json
import threading
import asyncio

import pytest

from recipe.alfworld.baseline_capacity import decision
from recipe.alfworld.baseline_capacity import EpisodeAdmission
from recipe.alfworld.baseline_capacity import routing_decision
from recipe.alfworld import baseline_capacity
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_proxy import RequestAdmission


def sample(cache=.4, waiting=0, preemptions=0):
    return {'kv_cache_usage_perc': cache, 'num_requests_waiting': waiting,
        'num_preemptions_total': preemptions, 'num_requests_running': 4}


def test_hysteresis_prevents_chasing_transient_queues_and_recovers_slowly():
    limit, state = decision(2, [sample(waiting=2)], {})
    assert limit == 2
    limit, state = decision(limit, [sample(cache=.9)], state)
    assert limit == 1
    for _ in range(2):
        limit, state = decision(limit, [sample()], state)
        assert limit == 1
    limit, state = decision(limit, [sample()], state)
    assert limit == 2
    limit, state = decision(limit, [sample(preemptions=1)], state)
    assert limit == 1


def test_live_admission_update_does_not_cancel_inflight_request(tmp_path):
    config = tmp_path / 'admission.json'
    config.write_text(json.dumps({'limit': 2}))
    gate = RequestAdmission(config)
    gate.acquire(); gate.acquire()
    config.write_text(json.dumps({'limit': 1}))
    assert gate.snapshot() == {'limit': 1, 'active': 2, 'waiting': 0}
    entered = threading.Event()
    def request():
        gate.acquire(); entered.set(); gate.release()
    worker = threading.Thread(target=request)
    worker.start()
    gate.release()
    assert not entered.wait(.05)
    gate.release()
    assert entered.wait(2)
    worker.join(timeout=2)
    assert gate.snapshot()['active'] == 0


def test_default_proxy_has_no_admission_limit():
    gate = RequestAdmission()
    for _ in range(8): gate.acquire()
    assert gate.snapshot()['limit'] is None and gate.snapshot()['active'] == 8


@pytest.mark.asyncio
async def test_episode_limit_changes_live_without_canceling_existing_episodes(tmp_path):
    config = tmp_path / 'limit.json'
    config.write_text(json.dumps({'limit': 2}))
    gate = EpisodeAdmission(config, tmp_path / 'state.json', 2)
    await gate.__aenter__(); await gate.__aenter__()
    config.write_text(json.dumps({'limit': 1})); await gate.refresh()
    pending = asyncio.create_task(gate.__aenter__())
    await asyncio.sleep(0)
    assert not pending.done() and gate.active == 2
    await gate.__aexit__(); await asyncio.sleep(0)
    assert not pending.done()
    await gate.__aexit__()
    await asyncio.wait_for(pending, 1)
    assert gate.active == 1
    config.write_text(json.dumps({'limit': 4})); await gate.refresh()
    await gate.__aenter__(); await gate.__aenter__(); await gate.__aenter__()
    assert gate.active == 4
    for _ in range(4): await gate.__aexit__()


def test_episode_policy_can_grow_past_two_with_sustained_headroom():
    limit, state = 4, {}
    for _ in range(3):limit, state = decision(limit, [sample()], state, 2, 12, 2)
    assert limit == 6


def test_queue_free_policy_backs_off_on_first_waiter_and_recovers_cautiously():
    limit, state = decision(12, [sample(waiting=1)], {}, 2, 24, 2, queue_free=True)
    assert limit == 10
    for _ in range(5):
        limit, state = decision(limit, [sample()], state, 2, 24, 2, queue_free=True)
        assert limit == 10
    limit, state = decision(limit, [sample()], state, 2, 24, 2, queue_free=True)
    assert limit == 12
    limit, state = decision(limit, [sample(cache=.81)], state, 2, 24, 2, queue_free=True)
    assert limit == 10
    limit, state = decision(24, [sample()], state, 2, 8, 2, queue_free=True)
    assert limit == 8


def test_cloud_routing_increases_slowly_and_backs_off_on_pressure():
    weight, state = 1, {}
    for _ in range(3):
        weight, state = routing_decision(weight, sample(), state)
    assert weight == 2
    weight, state = routing_decision(weight, sample(waiting=3), state)
    assert weight == 2
    weight, state = routing_decision(weight, sample(waiting=3), state)
    assert weight == 1
    weight, state = routing_decision(3, sample(preemptions=1), state)
    assert weight == 2
    for _ in range(30):
        weight, state = routing_decision(weight, sample(), state)
    assert weight == 3


def test_cloud_routing_does_not_increase_when_running_capacity_is_full():
    row = {**sample(), 'num_requests_running': 16}
    weight, state = 1, {}
    for _ in range(10):
        weight, state = routing_decision(weight, row, state)
    assert weight == 1


@pytest.mark.asyncio
async def test_monitor_reloads_policy_and_preserves_replica_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline_capacity, 'metrics', lambda port: sample())
    policy, config = tmp_path / 'policy.json', tmp_path / 'replicas.json'
    write(policy, {'dual4090d': {'maximum': 24}, 'single4090': {'maximum': 16}})
    replica = {'endpoint': 'http://127.0.0.1:18093', 'weight': 1,
               'models': {'qwen35-raw': 'qwen3.5-4b'}, 'ssh': 'layerevo-cloud'}
    write(config, {'enabled': True, 'replicas': [replica], 'unrelated': 'preserved'})
    write(tmp_path / 'dual4090d_admission.json', {'limit': 12})
    write(tmp_path / 'single4090_admission.json', {'limit': 6})
    for _ in range(3):
        await baseline_capacity.monitor(tmp_path, policy, config)
    assert read(tmp_path / 'dual4090d_admission.json')['limit'] == 14
    assert read(tmp_path / 'single4090_admission.json')['limit'] == 7
    assert read(config) == {'enabled': True, 'replicas': [{**replica, 'weight': 2}], 'unrelated': 'preserved'}
    # Configuration changes take effect on the next sample without replacing any workers.
    write(policy, {'dual4090d': {'maximum': 14}, 'single4090': {'maximum': 7}})
    for _ in range(3):
        await baseline_capacity.monitor(tmp_path, policy, config)
    assert read(tmp_path / 'dual4090d_admission.json')['limit'] == 14
    assert read(tmp_path / 'single4090_admission.json')['limit'] == 7

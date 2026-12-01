import asyncio

import pytest

from recipe.agent_benchmarks.adaptive_concurrency import AdaptiveConcurrency, next_limit


def snapshot(cache=.2, waiting=0, preemptions=0):
    return {'kv_cache_usage_perc': cache, 'num_requests_waiting': waiting,
            'num_requests_running': 4, 'num_preemptions_total': preemptions}


def test_increases_only_after_sustained_headroom_on_both_replicas():
    limit, low, previous = 24, 0, None
    for _ in range(2):
        limit, low, previous = next_limit(limit, [snapshot(), snapshot()], previous, low)
        assert limit == 24
    assert next_limit(limit, [snapshot(), snapshot()], previous, low)[0] == 28
    assert next_limit(32, [snapshot(), snapshot()], 0, 2)[0] == 32


@pytest.mark.parametrize('busy', [snapshot(cache=.95), snapshot(waiting=1), snapshot(preemptions=1)])
def test_pressure_on_either_replica_reduces_concurrency(busy):
    assert next_limit(28, [snapshot(), busy], 0, 2)[0] == 24
    assert next_limit(16, [snapshot(), busy], 0, 2)[0] == 16


@pytest.mark.asyncio
async def test_limit_reduction_preserves_active_work_and_delays_new_admission(tmp_path):
    limiter = AdaptiveConcurrency(tmp_path, initial=2)
    await limiter.__aenter__()
    await limiter.__aenter__()
    limiter.limit = 1
    next_job = asyncio.create_task(limiter.__aenter__())
    await asyncio.sleep(0)
    assert not next_job.done() and limiter.active == 2
    await limiter.__aexit__()
    await asyncio.sleep(0)
    assert not next_job.done() and limiter.active == 1
    await limiter.__aexit__()
    await asyncio.wait_for(next_job, 1)
    assert limiter.active == 1
    await limiter.__aexit__()

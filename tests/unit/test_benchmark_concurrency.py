import asyncio

import pytest

from recipe.agent_benchmarks.concurrency import gather_cancel_on_error, limit


def test_cloud_concurrency_policy_is_separate_from_local_policy(tmp_path, monkeypatch):
    local = tmp_path / 'local.json'; local.write_text('{"officeqa":24}')
    cloud = tmp_path / 'cloud.json'; cloud.write_text('{"officeqa":4}')
    monkeypatch.setenv('LAYEREVO_CONCURRENCY_CONFIG', str(cloud))
    assert limit('officeqa', 8) == 4
    assert limit('officeqa', 8, path=local) == 24


def test_failed_batch_cancels_and_awaits_all_siblings_before_next_benchmark():
    events = []
    async def driver():
        started = asyncio.Event()
        async def long_request():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append('request_cancelled')
        async def failed_request():
            await started.wait()
            raise RuntimeError('upstream timeout')
        with pytest.raises(RuntimeError, match='upstream timeout'):
            await gather_cancel_on_error(long_request(), failed_request())
        assert events == ['request_cancelled']
    asyncio.run(driver())


def test_caller_cancellation_also_drains_child_requests():
    async def driver():
        started, stopped = asyncio.Event(), asyncio.Event()
        async def request():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        task = asyncio.create_task(gather_cancel_on_error(request()))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
    asyncio.run(driver())

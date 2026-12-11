import asyncio
import json
import os
from pathlib import Path

POLICY = Path.home()/'.config/layerevo/concurrency.json'


def limit(name, default, maximum=64, path=None):
    try:
        policy = path or Path(os.environ.get('LAYEREVO_CONCURRENCY_CONFIG', str(POLICY)))
        value = json.loads(policy.read_text())[name]
        return min(maximum, max(1, value)) if type(value) is int else default
    except (OSError, ValueError, KeyError):
        return default


async def gather_cancel_on_error(*coroutines):
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class Slots:
    def __init__(self, name, default, maximum=64, path=None):
        self.name, self.default, self.maximum, self.path = name, default, maximum, path
        self.active = 0
        self.condition = asyncio.Condition()

    async def __aenter__(self):
        async with self.condition:
            while self.active >= limit(self.name, self.default, self.maximum, self.path):
                try:
                    await asyncio.wait_for(self.condition.wait(), timeout=1)
                except asyncio.TimeoutError:
                    pass
            self.active += 1

    async def __aexit__(self, *args):
        async with self.condition:
            self.active -= 1
            self.condition.notify_all()

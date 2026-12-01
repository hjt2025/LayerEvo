import asyncio
import json
from pathlib import Path

POLICY = Path.home()/'.config/layerevo/concurrency.json'


def limit(name, default, maximum=64, path=None):
    try:
        value = json.loads((path or POLICY).read_text())[name]
        return min(maximum, max(1, value)) if type(value) is int else default
    except (OSError, ValueError, KeyError):
        return default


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

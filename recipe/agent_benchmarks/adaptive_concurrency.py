"""Bound episode concurrency using live capacity pressure on both vLLM replicas."""

import asyncio
import json
from pathlib import Path
import time
import urllib.request


def metrics(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f'http://127.0.0.1:{port}/metrics', timeout=4) as response:
        text = response.read().decode()
    values = {}
    for line in text.splitlines():
        for key in ['kv_cache_usage_perc', 'num_requests_waiting', 'num_requests_running', 'num_preemptions_total']:
            if line.startswith('vllm:' + key + '{'):
                values[key] = values.get(key, 0.) + float(line.rsplit(' ', 1)[1])
    if set(values) != {'kv_cache_usage_perc', 'num_requests_waiting', 'num_requests_running', 'num_preemptions_total'}:
        raise ValueError('Incomplete vLLM capacity metrics')
    return values


def next_limit(limit, snapshots, previous_preemptions, low_samples, minimum=16, maximum=32):
    cache = max(row['kv_cache_usage_perc'] for row in snapshots)
    waiting = sum(row['num_requests_waiting'] for row in snapshots)
    preemptions = sum(row['num_preemptions_total'] for row in snapshots)
    pressure = cache >= .90 or waiting > 0 or (
        previous_preemptions is not None and preemptions > previous_preemptions)
    if pressure:
        return max(minimum, limit - 4), 0, preemptions
    low_samples = low_samples + 1 if cache < .65 else 0
    if low_samples >= 3:
        return min(maximum, limit + 4), 0, preemptions
    return limit, low_samples, preemptions


class AdaptiveConcurrency:
    def __init__(self, output, initial=24, minimum=16, maximum=32):
        self.output = Path(output)
        self.limit = initial
        self.minimum, self.maximum = minimum, maximum
        self.active = 0
        self.condition = asyncio.Condition()
        self.controller = None

    async def __aenter__(self):
        async with self.condition:
            await self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1
        return self

    async def __aexit__(self, *args):
        async with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def start(self):
        self.controller = asyncio.create_task(self.monitor())

    async def stop(self):
        self.controller.cancel()
        try:
            await self.controller
        except asyncio.CancelledError:
            pass

    async def monitor(self):
        previous, low = None, 0
        while True:
            try:
                snapshots = await asyncio.gather(*(asyncio.to_thread(metrics, port) for port in [18090, 18091]))
                updated, low, previous = next_limit(self.limit, snapshots, previous, low,
                                                    self.minimum, self.maximum)
                async with self.condition:
                    old, self.limit = self.limit, updated
                    self.condition.notify_all()
                record = {'time': time.time(), 'limit': updated, 'previous_limit': old,
                          'active_episodes': self.active, 'replicas': snapshots}
                self.output.mkdir(parents=True, exist_ok=True)
                with (self.output / 'concurrency.jsonl').open('a') as handle:
                    handle.write(json.dumps(record) + '\n')
                if old != updated:
                    print('CONCURRENCY', old, '->', updated, 'active', self.active, flush=True)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                # Failed observations never justify launching more work or restarting inference.
                print('CONCURRENCY observation unavailable:', type(error).__name__, flush=True)
                low = 0
            await asyncio.sleep(20)

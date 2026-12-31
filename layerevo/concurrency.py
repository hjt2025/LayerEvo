"""Concurrency slot control and adaptive vLLM rollout tuning."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from urllib.request import urlopen

POLICY = Path.home() / '.config' / 'layerevo' / 'concurrency.json'


def limit(name: str, default: int, maximum: int = 64, path: Path | None = None) -> int:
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
    def __init__(
        self,
        name: str,
        default: int,
        maximum: int = 64,
        path: Path | None = None,
        per_replica_max: int = 16,
    ):
        self.name = name
        self.default = default
        self.maximum = maximum
        self.path = path
        self.per_replica_max = per_replica_max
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


def rollout_load(endpoint: str) -> tuple[float, float, float]:
    names = ('vllm:kv_cache_usage_perc', 'vllm:num_requests_waiting', 'vllm:num_preemptions_total')
    values: dict[str, list[float]] = {name: [] for name in names}
    with urlopen(endpoint.rstrip('/').removesuffix('/v1') + '/metrics', timeout=5) as response:
        for line in response.read().decode().splitlines():
            name = line.split('{', 1)[0].split(' ', 1)[0]
            if name in values:
                values[name].append(float(line.split()[-1]))
    return tuple(max(values[name]) for name in names)  # type: ignore[return-value]


async def tune_rollout_slots(slots: Slots, endpoints: list[str], save) -> None:
    previous_preemptions = None
    while True:
        try:
            results = await asyncio.gather(
                *(asyncio.to_thread(rollout_load, url) for url in endpoints),
                return_exceptions=True,
            )
            primary_count = min(2, len(endpoints))
            if any(isinstance(r, BaseException) for r in results[:primary_count]):
                await asyncio.sleep(60)
                continue
            snapshots = [r for r in results if not isinstance(r, BaseException)]
            alive = len(snapshots)
            per_max = getattr(slots, 'per_replica_max', 16)
            if per_max >= 24 and alive > 1:
                open_snaps = [row for row in snapshots if row[0] < 0.70 and row[1] == 0]
                if open_snaps:
                    snapshots = open_snaps
            dynamic_max = min(slots.maximum, max(16, per_max * len(snapshots)))
            kv_usage = max(row[0] for row in snapshots)
            waiting = max(row[1] for row in snapshots)
            preemptions = sum(row[2] for row in snapshots)
            new_preemptions = previous_preemptions is not None and preemptions > previous_preemptions
            previous_preemptions = preemptions
            current = min(dynamic_max, limit(slots.name, slots.default, slots.maximum, slots.path))
            if kv_usage >= 0.75 or waiting >= 2 or new_preemptions:
                current = max(8, current - 4)
            elif kv_usage <= 0.55 and waiting == 0:
                step_up = max(8, dynamic_max // 8) if kv_usage <= 0.30 else 8
                current = min(dynamic_max, current + step_up)
            save({
                'effective': current,
                'max_kv_usage': kv_usage,
                'max_waiting': waiting,
                'preemptions': preemptions,
                'alive_endpoints': alive,
                'open_endpoints': len(snapshots),
                'dynamic_max': dynamic_max,
            })
            async with slots.condition:
                slots.condition.notify_all()
        except (OSError, ValueError):
            pass
        await asyncio.sleep(20)

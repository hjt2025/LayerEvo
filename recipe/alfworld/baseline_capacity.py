"""Live episode and request admission for isolated baseline comparisons."""

import argparse
import asyncio
from pathlib import Path
import time

from recipe.agent_benchmarks.adaptive_concurrency import metrics
from recipe.agent_benchmarks.run_suite import read, write


def decision(limit, rows, state, minimum=1, maximum=2, step=1, queue_free=False):
    cache = max(row['kv_cache_usage_perc'] for row in rows)
    waiting = sum(row['num_requests_waiting'] for row in rows)
    preemptions = sum(row['num_preemptions_total'] for row in rows)
    preempted = state.get('preemptions') is not None and preemptions > state['preemptions']
    pressure = cache >= (.80 if queue_free else .85) or waiting >= (1 if queue_free else 2)
    high = state.get('high', 0) + 1 if pressure else 0
    low = state.get('low', 0) + 1 if cache < (.55 if queue_free else .70) and waiting == 0 else 0
    if preempted or high >= (1 if queue_free else 2):
        limit, low = max(minimum, limit - step), 0
    elif low >= (6 if queue_free else 3):
        limit, high, low = min(maximum, limit + step), 0, 0
    return min(maximum, max(minimum, limit)), {'high': high, 'low': low, 'preemptions': preemptions}


def routing_decision(weight, row, state):
    preemptions = row['num_preemptions_total']
    preempted = state.get('preemptions') is not None and preemptions > state['preemptions']
    pressure = row['kv_cache_usage_perc'] >= .85 or row['num_requests_waiting'] >= 3
    high = state.get('high', 0) + 1 if pressure else 0
    spare = row['kv_cache_usage_perc'] < .65 and row['num_requests_waiting'] == 0 and row['num_requests_running'] < 16
    low = state.get('low', 0) + 1 if spare else 0
    if preempted or high >= 2:
        weight, low = max(1, weight - 1), 0
    elif low >= 3:
        weight, high, low = min(3, weight + 1), 0, 0
    return weight, {'high': high, 'low': low, 'preemptions': preemptions}


class EpisodeAdmission:
    def __init__(self, config, output, initial):
        self.config, self.output = config, output
        self.limit, self.active = initial, 0
        self.condition = asyncio.Condition()
        self.controller = None

    def save(self):
        write(self.output, {'time': time.time(), 'limit': self.limit, 'active': self.active})

    async def refresh(self):
        async with self.condition:
            try:
                value = read(self.config)['limit']
                if type(value) is int and 1 <= value <= 64:
                    self.limit = value
            except (OSError, ValueError, KeyError):
                pass
            self.save()
            self.condition.notify_all()

    async def __aenter__(self):
        async with self.condition:
            await self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1
            self.save()
        return self

    async def __aexit__(self, *args):
        async with self.condition:
            self.active -= 1
            self.save()
            self.condition.notify_all()

    def start(self):
        self.controller = asyncio.create_task(self.watch())

    async def stop(self):
        self.controller.cancel()
        try:
            await self.controller
        except asyncio.CancelledError:
            pass

    async def watch(self):
        while True:
            await self.refresh()
            await asyncio.sleep(2)


async def monitor(root, policy=None, replica_config=None):
    now = time.time()
    profiles = read(policy) if policy else {}
    observed = {}
    for group, ports, minimum, maximum, step in [
            ('dual4090d', [18090, 18091], 2, 12, 2), ('single4090', [18093], 1, 6, 1)]:
        settings = profiles.get(group, {})
        minimum, maximum, step = (settings.get('minimum', minimum), settings.get('maximum', maximum), settings.get('step', step))
        if not all(type(v) is int for v in (minimum, maximum, step)) or not 1 <= minimum <= maximum <= 64 or not 1 <= step <= maximum:
            raise ValueError('Invalid live concurrency policy')
        config = root / f'{group}_admission.json'
        output = root / f'{group}_capacity.json'
        previous = read(output) if output.exists() else {}
        current = read(config)['limit']
        try:
            rows = await asyncio.gather(*(asyncio.to_thread(metrics, port) for port in ports))
            observed.update(zip(ports, rows))
            queue_free = settings.get('queue_free', False)
            limit, state = decision(current, rows, previous.get('controller', {}), minimum, maximum, step, queue_free)
            write(config, {'limit': limit})
            record = {'time': now, 'limit': limit, 'previous_limit': current, 'ports': ports,
                'controller': state, 'replicas': rows,
                'minimum': minimum, 'maximum': maximum,
                'queue_free_policy': queue_free,
                'samples': previous.get('samples', 0) + 1,
                'samples_with_waiting': previous.get('samples_with_waiting', 0) + int(any(row['num_requests_waiting'] > 0 for row in rows)),
                'max_waiting_observed': max(previous.get('max_waiting_observed', 0), sum(row['num_requests_waiting'] for row in rows)),
                'scope': 'live episode and request concurrency; existing episodes finish without cancellation'}
        except Exception as error:
            record = {'time': now, 'limit': current, 'error': f'{type(error).__name__}: {error}',
                'controller': {}, 'scope': 'observation failure never increases admission'}
        write(output, record)
        path = root / f'{group}_capacity_history.json'
        history = read(path) if path.exists() else []
        write(path, (history + [record])[-180:])
    if replica_config and 18093 in observed:
        config = read(replica_config)
        output = root / 'shared_routing_capacity.json'
        previous = read(output) if output.exists() else {}
        # Preserve API settings, model aliases and all unrelated replicas.
        if config.get('enabled'):
            for replica in config.get('replicas', []):
                if replica.get('endpoint', '').rstrip('/') == 'http://127.0.0.1:18093':
                    old = replica.get('weight', 1)
                    weight, state = routing_decision(old, observed[18093], previous.get('controller', {}))
                    replica['weight'] = weight
                    if old != weight:
                        write(replica_config, config)
                    write(output, {'time': now, 'previous_weight': old, 'weight': weight,
                        'controller': state, 'cloud': observed[18093],
                        'scope': 'shared proxy routing only; isolated baselines keep their own GPUs'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--shared-replica-config', type=Path)
    args = parser.parse_args()
    asyncio.run(monitor(args.output, args.policy, args.shared_replica_config))


if __name__ == '__main__':
    main()

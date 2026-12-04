"""Companion dev-only queue for v2.8 on LiveMathematicianBench, DocVQA, and SearchQA.

Runs independently of layerevo-new-bmk-v2-relay.service (zero interruption to active runs):
- LiveMath v2.8: starts immediately using completed v2.6 experience_memory.json.
- DocVQA v2.8: starts immediately using completed v2.6 experience_memory.json.
- SearchQA v2.8: waits for completed SearchQA v2.6 experience_memory.json, then runs.

Always passes backend_ready so DualBackend never restarts active vLLM servers.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import new_bmk_v2_relay as relay
from recipe.agent_benchmarks import skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS

DEFAULT_ROOT = RUNS / 'new_bmk_v28_queue_20261203'
BACKEND_REF = RUNS / 'docvqa_v17_skillopt_20261130' / 'backend_state.json'


def load_backend_ready(ref: Path = BACKEND_REF) -> dict:
    if ref.exists():
        return read(ref)
    return {'adapter': '', 'gpus': 2, 'tool_calling': True, 'ready_at': time.time()}


async def run_v28_job(
    queue_root: Path,
    benchmark: str,
    source_root: Path,
    seed_run_root: Path,
    state: dict,
    flush_status,
    *,
    tag_date: str = '20261202',
    poll_seconds: float = 30.0,
    allow_epoch2_seed: bool = False,
) -> dict:
    key = f'{benchmark}_v2.8'
    child_label = f'v28_relay_{tag_date}'
    controller_root = queue_root / f'{benchmark}_v28'
    child_output = RUNS / f'{benchmark}_l1_{child_label}'

    if relay._is_complete(child_output / 'summary.json'):
        existing = read(child_output / 'summary.json')
        state[key] = {
            'state': 'complete',
            'output': str(child_output),
            'selected_test_score': existing.get('selected_test_score'),
            'updated_at': time.time(),
        }
        flush_status()
        return state[key]

    seed_marker = seed_run_root / 'summary.json'
    state[key] = {
        'state': 'waiting_seed',
        'waiting_for': str(seed_marker),
        'output': str(child_output),
        'updated_at': time.time(),
    }
    flush_status()

    def resolve_seed_now() -> Path | None:
        pinned = relay.pinned_case_seed(child_output)
        if pinned is not None:
            return pinned
        if relay._is_complete(seed_marker):
            return relay.find_latest_experience_memory(seed_run_root)
        if allow_epoch2_seed:
            return relay.finalized_epoch2_seed(seed_run_root)
        return None

    seed_path = resolve_seed_now()
    while seed_path is None:
        state[key].update(updated_at=time.time())
        flush_status()
        await asyncio.sleep(poll_seconds)
        seed_path = resolve_seed_now()

    case_seeds = {benchmark: str(seed_path)}
    write(controller_root / 'case_seeds.json', case_seeds)

    state[key].update(state='running', seed=str(seed_path), updated_at=time.time())
    flush_status()
    try:
        summary = await skillopt_v21.run(
            controller_root,
            source_root / 'baseline' / 'summary.json',
            reuse_from=None,
            sources={benchmark: source_root},
            variant='v2.8',
            benchmarks=[benchmark],
            child_label=child_label,
            case_seeds=case_seeds,
            backend_ready=load_backend_ready(),
        )
        res = summary.get('results', {}).get(benchmark, summary)
        state[key].update(
            state='complete',
            selected_test_score=res.get('selected_test_score'),
            updated_at=time.time(),
        )
    except Exception as exc:
        state[key].update(state='failed', error=f'{type(exc).__name__}: {exc}', updated_at=time.time())
        print(f'[new_bmk_v28_queue:{key}] failed: {exc}', flush=True)
        traceback.print_exc()
    flush_status()
    return state[key]


async def run(
    queue_root: Path = DEFAULT_ROOT,
    poll_seconds: float = 30.0,
    allow_epoch2_seed: bool = False,
) -> dict:
    queue_root = queue_root.resolve()
    queue_root.mkdir(parents=True, exist_ok=True)
    state: dict[str, dict] = {}

    def flush_status() -> None:
        done = {'complete', 'complete_with_errors', 'failed'}
        write(queue_root / 'status.json', {
            'state': 'complete' if state and all(v.get('state') in done for v in state.values()) else 'running',
            'jobs': state,
            'updated_at': time.time(),
        })

    await asyncio.gather(
        run_v28_job(
            queue_root,
            'livemathematicianbench',
            RUNS / 'livemath_v17_20261130',
            RUNS / 'livemathematicianbench_l1_v26_relay_20261202',
            state,
            flush_status,
            poll_seconds=poll_seconds,
            allow_epoch2_seed=allow_epoch2_seed,
        ),
        run_v28_job(
            queue_root,
            'docvqa',
            RUNS / 'docvqa_v17_skillopt_20261130',
            RUNS / 'docvqa_l1_v26_relay_20261202',
            state,
            flush_status,
            poll_seconds=poll_seconds,
            allow_epoch2_seed=allow_epoch2_seed,
        ),
        run_v28_job(
            queue_root,
            'searchqa',
            RUNS / 'searchqa_v17_skillopt_20261201',
            RUNS / 'searchqa_l1_v26_relay_20261202',
            state,
            flush_status,
            poll_seconds=poll_seconds,
            allow_epoch2_seed=allow_epoch2_seed,
        ),
    )
    flush_status()
    summary = {'state': 'complete', 'jobs': state, 'updated_at': time.time()}
    write(queue_root / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    parser.add_argument('--allow-epoch2-seed', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, poll_seconds=args.poll_seconds, allow_epoch2_seed=args.allow_epoch2_seed))


if __name__ == '__main__':
    main()

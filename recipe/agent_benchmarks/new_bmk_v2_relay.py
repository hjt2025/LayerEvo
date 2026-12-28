"""Automatic per-benchmark relay queue for DocVQA, LiveMathematicianBench, and SearchQA.

Each benchmark lane waits until its v1.7 baseline and epoch01/train rollouts are
complete (`baseline/summary.json` + `epoch01/train/summary.json` with `state == 'complete'`),
then sequentially runs the selected v2.x variants:
    v2.1 -> v2.6 -> v2.4 -> v2.7 -> v2.7.1

- v2.1 / v2.6 / v2.4 reuse v1.7's baseline and epoch01/train rollouts (`--reuse-from`).
- v2.7 / v2.7.1 reuse v1.7's baseline and automatically extract `case_seeds` from the
  completed v2.6 (fallback v2.1) `experience_memory.json` for that benchmark.
- Per-variant error isolation: if one variant fails, the error is recorded and the
  lane automatically proceeds to the remaining variants rather than stalling.
- Passes the active `backend_state.json` so DualBackend never restarts running vLLM servers.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS

DEFAULT_ROOT = RUNS / 'new_bmk_v2_relay_20261202'
DEFAULT_VARIANTS = ('v2.1', 'v2.6', 'v2.4', 'v2.7', 'v2.7.1')
DEFAULT_SOURCES = {
    'docvqa': RUNS / 'docvqa_v17_skillopt_20261130',
    'livemathematicianbench': RUNS / 'livemath_v17_20261130',
    'searchqa': RUNS / 'searchqa_v17_skillopt_20261201',
}
CASE_MEMORY_VARIANTS = {'v2.7', 'v2.7.1', 'v2.8'}


def variant_slug(variant: str) -> str:
    return variant.replace('.', '')


def find_latest_experience_memory(run_dir: Path, *, max_epoch: int | None = None) -> Path | None:
    """Return the latest non-empty experience_memory.json from an L1 run (optionally capped at max_epoch)."""
    candidates: list[tuple[int, int, Path]] = []
    for epoch_dir in sorted(run_dir.glob('epoch*')):
        ep_num = int(epoch_dir.name.removeprefix('epoch')) if epoch_dir.name.removeprefix('epoch').isdigit() else 0
        if max_epoch is not None and ep_num > max_epoch:
            continue
        for task_dir in sorted(epoch_dir.glob('task*')):
            t_num = int(task_dir.name.removeprefix('task')) if task_dir.name.removeprefix('task').isdigit() else 0
            mem = task_dir / 'experience_memory.json'
            if mem.exists() and mem.stat().st_size > 2:
                candidates.append((ep_num, t_num, mem))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][2]


def pinned_case_seed(child_output: Path) -> Path | None:
    """Return already-pinned case seed path if a case-memory run is resuming."""
    pin = child_output / 'case_memory_policy.json'
    if not pin.exists():
        return None
    try:
        seed = read(pin).get('seed')
        if seed and Path(seed).exists():
            return Path(seed)
    except (OSError, ValueError):
        return None
    return None


def finalized_epoch2_seed(run_dir: Path) -> Path | None:
    """Return finalized epoch02 experience_memory.json once epoch02/test is complete."""
    if not _is_complete(run_dir / 'epoch02' / 'test' / 'summary.json'):
        return None
    return find_latest_experience_memory(run_dir, max_epoch=2)


def resolve_case_seed(
    benchmark: str,
    completed_roots: dict[str, Path],
    *,
    allow_epoch2_roots: dict[str, Path] | None = None,
    child_output: Path | None = None,
) -> Path:
    """Resolve a training-only experience_memory.json seed for v2.7/v2.7.1."""
    if child_output is not None:
        existing = pinned_case_seed(child_output)
        if existing is not None:
            return existing
    for pref in ('v2.6', 'v2.1', 'v2.5'):
        root = completed_roots.get(pref)
        if root is None:
            continue
        mem = find_latest_experience_memory(root)
        if mem is not None:
            return mem
    if allow_epoch2_roots:
        for pref in ('v2.6', 'v2.1', 'v2.5'):
            root = allow_epoch2_roots.get(pref)
            if root is None:
                continue
            mem = finalized_epoch2_seed(root)
            if mem is not None:
                return mem
    raise FileNotFoundError(
        f'No experience_memory.json seed found for {benchmark} in completed roots: {completed_roots}'
    )


def _is_complete(marker: Path) -> bool:
    if not marker.exists():
        return False
    try:
        return read(marker).get('state') == 'complete'
    except (OSError, ValueError):
        return False


async def wait_ready(markers: list[Path], on_tick=None, poll_seconds: float = 30.0) -> None:
    while True:
        if all(_is_complete(m) for m in markers):
            return
        if on_tick is not None:
            on_tick()
        await asyncio.sleep(poll_seconds)


def parse_lane_concurrency(spec: str | None) -> dict[str, int]:
    """Parse 'docvqa=2,searchqa=2,livemathematicianbench=1' into a mapping."""
    result: dict[str, int] = {}
    if not spec:
        return result
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '=' not in part:
            raise ValueError(f'Invalid lane concurrency entry {part!r}; expected benchmark=int')
        name, raw = part.split('=', 1)
        val = int(raw.strip())
        if val < 1:
            raise ValueError(f'Lane concurrency for {name!r} must be >= 1, got {val}')
        result[name.strip()] = val
    return result


async def run_lane(
    relay_root: Path,
    benchmark: str,
    source_root: Path,
    variants: tuple[str, ...],
    lane_state: dict,
    flush_status,
    *,
    tag_date: str = '20261202',
    poll_seconds: float = 30.0,
    concurrency: int = 1,
    allow_epoch2_seed: bool = False,
) -> dict:
    concurrency = max(1, int(concurrency))
    baseline_marker = source_root / 'baseline' / 'summary.json'
    e1_train_marker = source_root / 'epoch01' / 'train' / 'summary.json'
    lane_state[benchmark] = {
        'state': 'waiting_e1_train',
        'concurrency': concurrency,
        'waiting_for': [str(baseline_marker), str(e1_train_marker)],
        'active_variants': [],
        'active_outputs': {},
        'completed_variants': [],
        'failed_variants': {},
        'updated_at': time.time(),
    }
    flush_status()
    await wait_ready(
        [baseline_marker, e1_train_marker],
        on_tick=lambda: (lane_state[benchmark].update(updated_at=time.time()), flush_status()),
        poll_seconds=poll_seconds,
    )

    completed_roots: dict[str, Path] = {}
    results: dict[str, dict] = {}
    failed_variants: dict[str, str] = {}
    active_outputs: dict[str, str] = {}
    backend_state_file = source_root / 'backend_state.json'
    backend_ready = read(backend_state_file) if backend_state_file.exists() else {
        'adapter': '', 'gpus': 2, 'tool_calling': True, 'ready_at': time.time(),
    }

    def sync_active() -> None:
        active = list(active_outputs)
        lane_state[benchmark].update(
            state=('running_' + '+'.join(active)) if active else lane_state[benchmark].get('state', 'running'),
            active_variants=active,
            active_outputs=dict(active_outputs),
            current_variant=active[0] if active else None,
            current_output=active_outputs[active[0]] if active else None,
            updated_at=time.time(),
        )
        flush_status()

    sem = asyncio.Semaphore(concurrency)
    seed_producers = [v for v in ('v2.6', 'v2.1', 'v2.5') if v in variants]
    producer_roots = {
        v: RUNS / f'{benchmark}_l1_{variant_slug(v)}_relay_{tag_date}'
        for v in seed_producers
    }
    finished_seed_producers: set[str] = set()
    seed_ready = asyncio.Event()

    def check_seed_ready() -> None:
        if seed_ready.is_set():
            return
        # Prefer v2.6 whenever present; release as soon as v2.6 finishes (or its
        # epoch02 finalized seed is ready when allow_epoch2_seed is enabled),
        # or if v2.6 failed (or is absent) once any fallback seed producer finishes,
        # or once all seed producers have terminated.
        if 'v2.6' in completed_roots:
            seed_ready.set()
        elif allow_epoch2_seed and 'v2.6' in producer_roots and finalized_epoch2_seed(producer_roots['v2.6']) is not None:
            seed_ready.set()
        elif ('v2.6' not in seed_producers or 'v2.6' in failed_variants) and any(
            v in completed_roots for v in seed_producers
        ):
            seed_ready.set()
        elif seed_producers and all(v in finished_seed_producers for v in seed_producers):
            seed_ready.set()
        elif not seed_producers:
            seed_ready.set()

    async def run_one(variant: str) -> None:
        slug = variant_slug(variant)
        child_label = f'{slug}_relay_{tag_date}'
        controller_root = relay_root / f'{benchmark}_{slug}'
        child_output = RUNS / f'{benchmark}_l1_{child_label}'

        # Fast-skip variants already completed in a previous relay execution.
        if _is_complete(child_output / 'summary.json'):
            existing = read(child_output / 'summary.json')
            completed_roots[variant] = child_output
            results[variant] = {
                'root': str(child_output),
                'baseline': existing.get('baseline'),
                'selected_test_score': existing.get('selected_test_score'),
                'test_selected_exploratory': True,
            }
            if variant not in lane_state[benchmark]['completed_variants']:
                lane_state[benchmark]['completed_variants'].append(variant)
            lane_state[benchmark].update(results=results, updated_at=time.time())
            flush_status()
            if variant in seed_producers:
                finished_seed_producers.add(variant)
                check_seed_ready()
            return

        if variant in CASE_MEMORY_VARIANTS:
            await seed_ready.wait()

        async with sem:
            active_outputs[variant] = str(child_output)
            sync_active()
            try:
                case_seeds = None
                reuse_from = None
                if variant in CASE_MEMORY_VARIANTS:
                    seed_path = resolve_case_seed(
                        benchmark,
                        completed_roots,
                        allow_epoch2_roots=producer_roots if allow_epoch2_seed else None,
                        child_output=child_output,
                    )
                    case_seeds = {benchmark: str(seed_path)}
                    write(controller_root / 'case_seeds.json', case_seeds)
                else:
                    reuse_from = source_root

                summary = await skillopt_v21.run(
                    controller_root,
                    e1_train_marker,
                    reuse_from=reuse_from,
                    sources={benchmark: source_root},
                    variant=variant,
                    benchmarks=[benchmark],
                    child_label=child_label,
                    case_seeds=case_seeds,
                    backend_ready=backend_ready,
                )
                completed_roots[variant] = child_output
                results[variant] = summary.get('results', {}).get(benchmark, summary)
                if variant not in lane_state[benchmark]['completed_variants']:
                    lane_state[benchmark]['completed_variants'].append(variant)
                lane_state[benchmark].update(results=results, updated_at=time.time())
            except Exception as exc:
                err_msg = f'{type(exc).__name__}: {exc}'
                failed_variants[variant] = err_msg
                lane_state[benchmark]['failed_variants'] = dict(failed_variants)
                print(f'[relay:{benchmark}] variant {variant} failed; continuing to next variant: {err_msg}', flush=True)
                traceback.print_exc()
            finally:
                active_outputs.pop(variant, None)
                if variant in seed_producers:
                    finished_seed_producers.add(variant)
                    check_seed_ready()
                sync_active()

    if concurrency <= 1:
        check_seed_ready()
        for variant in variants:
            await run_one(variant)
    else:
        check_seed_ready()
        await asyncio.gather(*(run_one(v) for v in variants))

    lane_state[benchmark].update(
        state='complete_with_errors' if failed_variants else 'complete',
        active_variants=[],
        active_outputs={},
        current_variant=None,
        current_output=None,
        updated_at=time.time(),
    )
    flush_status()
    return {'results': results, 'failed_variants': failed_variants}


async def run(
    relay_root: Path = DEFAULT_ROOT,
    benchmarks: tuple[str, ...] = tuple(DEFAULT_SOURCES),
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    sources: dict[str, Path] | None = None,
    poll_seconds: float = 30.0,
    lane_concurrency: dict[str, int] | None = None,
    allow_epoch2_seed: bool = False,
) -> dict:
    relay_root = relay_root.resolve()
    relay_root.mkdir(parents=True, exist_ok=True)
    src_map = {k: Path(v).resolve() for k, v in (sources or DEFAULT_SOURCES).items()}
    conc_map = {bmk: max(1, int((lane_concurrency or {}).get(bmk, 1))) for bmk in benchmarks}
    write(relay_root / 'manifest.json', {
        'relay': 'new_bmk_v2_relay',
        'benchmarks': list(benchmarks),
        'variants': list(variants),
        'lane_concurrency': conc_map,
        'sources': {k: str(src_map[k]) for k in benchmarks},
        'schedule': 'per-benchmark relay with configurable lane concurrency once v1.7 baseline + epoch01/train are complete (per-variant fault isolation)',
        'reuse_policy': 'v2.1/v2.6/v2.4 reuse v1.7 baseline + epoch01/train; v2.7/v2.7.1 reuse v1.7 baseline + auto case_seeds from v2.6/v2.1',
    })

    lane_state: dict[str, dict] = {}

    def flush_status():
        done_states = {'complete', 'complete_with_errors', 'failed'}
        write(relay_root / 'status.json', {
            'state': 'complete' if lane_state and all(v.get('state') in done_states for v in lane_state.values()) else 'running',
            'lanes': lane_state,
            'updated_at': time.time(),
        })

    outcomes = await asyncio.gather(
        *(run_lane(
            relay_root,
            bmk,
            src_map[bmk],
            variants,
            lane_state,
            flush_status,
            poll_seconds=poll_seconds,
            concurrency=conc_map[bmk],
            allow_epoch2_seed=allow_epoch2_seed,
        ) for bmk in benchmarks),
        return_exceptions=True,
    )
    summary_lanes = {}
    errors = {}
    for bmk, res in zip(benchmarks, outcomes):
        if isinstance(res, BaseException):
            errors[bmk] = f'{type(res).__name__}: {res}'
            lane_state.setdefault(bmk, {})['state'] = 'failed'
            lane_state[bmk]['error'] = errors[bmk]
        else:
            summary_lanes[bmk] = res['results']
            if res['failed_variants']:
                errors[bmk] = res['failed_variants']
    flush_status()
    summary = {
        'state': 'complete_with_errors' if errors else 'complete',
        'benchmarks': list(benchmarks),
        'variants': list(variants),
        'results': summary_lanes,
        'errors': errors,
        'updated_at': time.time(),
    }
    write(relay_root / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--benchmarks', nargs='+', default=list(DEFAULT_SOURCES))
    parser.add_argument('--variants', nargs='+', default=list(DEFAULT_VARIANTS))
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    parser.add_argument(
        '--lane-concurrency',
        type=str,
        default='',
        help='Comma-separated per-benchmark concurrency overrides, e.g. docvqa=2,searchqa=2',
    )
    parser.add_argument(
        '--allow-epoch2-seed',
        action='store_true',
        help='Allow v2.7/v2.7.1 to launch using finalized v2.6 epoch02 experience_memory.json before epoch03 finishes',
    )
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lane_concurrency = parse_lane_concurrency(args.lane_concurrency)
    asyncio.run(
        run(
            root,
            tuple(args.benchmarks),
            tuple(args.variants),
            poll_seconds=args.poll_seconds,
            lane_concurrency=lane_concurrency,
            allow_epoch2_seed=args.allow_epoch2_seed,
        )
    )


if __name__ == '__main__':
    main()

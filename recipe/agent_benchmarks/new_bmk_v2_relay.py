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


def find_latest_experience_memory(run_dir: Path) -> Path | None:
    """Return the latest non-empty experience_memory.json from a completed L1 run."""
    candidates: list[tuple[int, int, Path]] = []
    for epoch_dir in sorted(run_dir.glob('epoch*')):
        ep_num = int(epoch_dir.name.removeprefix('epoch')) if epoch_dir.name.removeprefix('epoch').isdigit() else 0
        for task_dir in sorted(epoch_dir.glob('task*')):
            t_num = int(task_dir.name.removeprefix('task')) if task_dir.name.removeprefix('task').isdigit() else 0
            mem = task_dir / 'experience_memory.json'
            if mem.exists() and mem.stat().st_size > 2:
                candidates.append((ep_num, t_num, mem))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][2]


def resolve_case_seed(benchmark: str, completed_roots: dict[str, Path]) -> Path:
    """Resolve a training-only experience_memory.json seed for v2.7/v2.7.1."""
    for pref in ('v2.6', 'v2.1', 'v2.5'):
        root = completed_roots.get(pref)
        if root is None:
            continue
        mem = find_latest_experience_memory(root)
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
) -> dict:
    baseline_marker = source_root / 'baseline' / 'summary.json'
    e1_train_marker = source_root / 'epoch01' / 'train' / 'summary.json'
    lane_state[benchmark] = {
        'state': 'waiting_e1_train',
        'waiting_for': [str(baseline_marker), str(e1_train_marker)],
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
    backend_state_file = source_root / 'backend_state.json'
    backend_ready = read(backend_state_file) if backend_state_file.exists() else {
        'adapter': '', 'gpus': 2, 'tool_calling': True, 'ready_at': time.time(),
    }

    for variant in variants:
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
            lane_state[benchmark]['completed_variants'].append(variant)
            lane_state[benchmark].update(results=results, updated_at=time.time())
            flush_status()
            continue

        lane_state[benchmark].update(
            state=f'running_{variant}',
            current_variant=variant,
            current_output=str(child_output),
            updated_at=time.time(),
        )
        flush_status()

        try:
            case_seeds = None
            reuse_from = None
            if variant in CASE_MEMORY_VARIANTS:
                seed_path = resolve_case_seed(benchmark, completed_roots)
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
            lane_state[benchmark]['completed_variants'].append(variant)
            lane_state[benchmark].update(results=results, updated_at=time.time())
            flush_status()
        except Exception as exc:
            err_msg = f'{type(exc).__name__}: {exc}'
            failed_variants[variant] = err_msg
            lane_state[benchmark]['failed_variants'] = dict(failed_variants)
            lane_state[benchmark].update(updated_at=time.time())
            flush_status()
            print(f'[relay:{benchmark}] variant {variant} failed; continuing to next variant: {err_msg}', flush=True)
            traceback.print_exc()

    lane_state[benchmark].update(
        state='complete_with_errors' if failed_variants else 'complete',
        current_variant=None,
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
) -> dict:
    relay_root = relay_root.resolve()
    relay_root.mkdir(parents=True, exist_ok=True)
    src_map = {k: Path(v).resolve() for k, v in (sources or DEFAULT_SOURCES).items()}
    write(relay_root / 'manifest.json', {
        'relay': 'new_bmk_v2_relay',
        'benchmarks': list(benchmarks),
        'variants': list(variants),
        'sources': {k: str(src_map[k]) for k in benchmarks},
        'schedule': 'per-benchmark sequential relay once v1.7 baseline + epoch01/train are complete (per-variant fault isolation)',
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
        *(run_lane(relay_root, bmk, src_map[bmk], variants, lane_state, flush_status, poll_seconds=poll_seconds)
          for bmk in benchmarks),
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
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, tuple(args.benchmarks), tuple(args.variants), poll_seconds=args.poll_seconds))


if __name__ == '__main__':
    main()

"""Wait for DocVQA v2.7 and v2.7.1 completion, then launch the remaining three dev experiments:

1. OfficeQA 40-rounds v2.7  (case memory seeded from 40-round v2.5 experience_memory.json)
2. OfficeQA 40-rounds v2.7.1 (dynamic per-call case memory seeded from 40-round v2.5 experience_memory.json)
3. SpreadsheetBench v2.9    (per-trajectory MapReduce reflection, reusing verified epoch01/train)

Requires OFFICEQA_MAX_TOOL_TURNS=40 in environment (enforced at startup).
Always passes backend_ready so DualBackend never restarts active vLLM servers.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import os
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import new_bmk_v2_relay as relay
from recipe.agent_benchmarks import skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import RUNS

DEFAULT_ROOT = RUNS / 'post_docvqa_three_relay_20261203'
BACKEND_REF = RUNS / 'docvqa_v17_skillopt_20261130' / 'backend_state.json'
DEFAULT_WAIT_MARKERS = (
    RUNS / 'docvqa_l1_v27_relay_20261202' / 'summary.json',
    RUNS / 'docvqa_l1_v271_relay_20261202' / 'summary.json',
)


def load_backend_ready(ref: Path = BACKEND_REF) -> dict:
    if ref.exists():
        return read(ref)
    return {'adapter': '', 'gpus': 2, 'tool_calling': True, 'ready_at': time.time()}


async def run_job(
    relay_root: Path,
    job_key: str,
    *,
    benchmark: str,
    variant: str,
    child_label: str,
    source_root: Path,
    after_marker: Path,
    reuse_from: Path | None,
    case_seed: Path | None,
    state: dict,
    flush_status,
) -> dict:
    controller_root = relay_root / job_key
    child_output = RUNS / f'{benchmark}_l1_{child_label}'

    if relay._is_complete(child_output / 'summary.json'):
        existing = read(child_output / 'summary.json')
        state[job_key] = {
            'state': 'complete',
            'output': str(child_output),
            'selected_test_score': existing.get('selected_test_score'),
            'updated_at': time.time(),
        }
        flush_status()
        return state[job_key]

    case_seeds = None
    if case_seed is not None:
        if not case_seed.exists():
            raise FileNotFoundError(f'Missing case seed for {job_key}: {case_seed}')
        case_seeds = {benchmark: str(case_seed)}
        write(controller_root / 'case_seeds.json', case_seeds)

    state[job_key] = {
        'state': 'running',
        'benchmark': benchmark,
        'variant': variant,
        'output': str(child_output),
        'seed': str(case_seed) if case_seed else None,
        'reuse_from': str(reuse_from) if reuse_from else None,
        'updated_at': time.time(),
    }
    flush_status()

    try:
        summary = await skillopt_v21.run(
            controller_root,
            after_marker,
            reuse_from=reuse_from,
            sources={benchmark: source_root},
            variant=variant,
            benchmarks=[benchmark],
            child_label=child_label,
            case_seeds=case_seeds,
            backend_ready=load_backend_ready(),
        )
        res = summary.get('results', {}).get(benchmark, summary)
        state[job_key].update(
            state='complete',
            selected_test_score=res.get('selected_test_score'),
            updated_at=time.time(),
        )
    except Exception as exc:
        state[job_key].update(
            state='failed',
            error=f'{type(exc).__name__}: {exc}',
            updated_at=time.time(),
        )
        print(f'[post_docvqa_three:{job_key}] failed: {exc}', flush=True)
        traceback.print_exc()
    flush_status()
    return state[job_key]


async def run(
    relay_root: Path = DEFAULT_ROOT,
    wait_markers: tuple[Path, ...] = DEFAULT_WAIT_MARKERS,
    poll_seconds: float = 30.0,
) -> dict:
    # Enforce 40-round OfficeQA protocol before starting.
    os.environ.setdefault('OFFICEQA_MAX_TOOL_TURNS', '40')
    if int(os.environ['OFFICEQA_MAX_TOOL_TURNS']) != 40:
        raise ValueError(f"Expected OFFICEQA_MAX_TOOL_TURNS=40, got {os.environ['OFFICEQA_MAX_TOOL_TURNS']!r}")

    relay_root = relay_root.resolve()
    relay_root.mkdir(parents=True, exist_ok=True)
    jobs_state: dict[str, dict] = {}
    phase = {'stage': 'waiting_docvqa'}

    def flush_status() -> None:
        done = {'complete', 'failed'}
        overall = (
            'waiting_docvqa'
            if phase['stage'] == 'waiting_docvqa'
            else ('complete' if jobs_state and all(v.get('state') in done for v in jobs_state.values()) else 'running')
        )
        write(relay_root / 'status.json', {
            'state': overall,
            'waiting_for': [str(m) for m in wait_markers],
            'officeqa_max_tool_turns': int(os.environ['OFFICEQA_MAX_TOOL_TURNS']),
            'jobs': jobs_state,
            'updated_at': time.time(),
        })

    flush_status()
    await relay.wait_ready(
        list(wait_markers),
        on_tick=flush_status,
        poll_seconds=poll_seconds,
    )

    phase['stage'] = 'running'
    officeqa_40r_root = RUNS / 'officeqa_40rounds_20261125'
    officeqa_seed = RUNS / 'officeqa_l1_v25_40rounds_20261125' / 'epoch03' / 'task074' / 'experience_memory.json'
    sheet_source = RUNS / 'spreadsheetbench_v17_skillopt400_20261118'
    sheet_reuse = RUNS / 'spreadsheetbench_l1_v20_20261121'

    await asyncio.gather(
        run_job(
            relay_root,
            'officeqa_v27_40rounds',
            benchmark='officeqa',
            variant='v2.7',
            child_label='v27_40rounds_20261203',
            source_root=officeqa_40r_root / 'source',
            after_marker=officeqa_40r_root / 'baseline_complete.json',
            reuse_from=None,
            case_seed=officeqa_seed,
            state=jobs_state,
            flush_status=flush_status,
        ),
        run_job(
            relay_root,
            'officeqa_v271_40rounds',
            benchmark='officeqa',
            variant='v2.7.1',
            child_label='v271_40rounds_20261203',
            source_root=officeqa_40r_root / 'source',
            after_marker=officeqa_40r_root / 'baseline_complete.json',
            reuse_from=None,
            case_seed=officeqa_seed,
            state=jobs_state,
            flush_status=flush_status,
        ),
        run_job(
            relay_root,
            'spreadsheetbench_v29',
            benchmark='spreadsheetbench',
            variant='v2.9',
            child_label='v29_20261203',
            source_root=sheet_source,
            after_marker=sheet_reuse / 'epoch01' / 'train' / 'summary.json',
            reuse_from=sheet_reuse,
            case_seed=None,
            state=jobs_state,
            flush_status=flush_status,
        ),
    )

    flush_status()
    failed = {k: v['error'] for k, v in jobs_state.items() if v.get('state') == 'failed'}
    summary = {
        'state': 'complete_with_errors' if failed else 'complete',
        'jobs': jobs_state,
        'errors': failed,
        'updated_at': time.time(),
    }
    write(relay_root / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--poll-seconds', type=float, default=30.0)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, poll_seconds=args.poll_seconds))


if __name__ == '__main__':
    main()

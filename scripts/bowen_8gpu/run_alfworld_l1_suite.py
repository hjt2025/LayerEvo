#!/usr/bin/env python3
"""Stage 1 orchestrator for BoWen's 8xH100 / 8xA100 server:
Run migrated SkillOpt v2.x L1 methods on ALFWorld (39/18/134 split, 3 epochs each),
then rank all completed runs and select the Top 3 L1 winners for Stage 2 (+6-epoch RL).

Prerequisites:
  1. Local multi-GPU vLLM + Embedding + Proxy cluster running via:
       bash scripts/bowen_8gpu/serve_8gpu.sh --gpus 8
  2. Export LAYEREVO_EXTERNAL_BACKEND=1

Usage:
  LAYEREVO_EXTERNAL_BACKEND=1 ALFWORLD_CONCURRENCY=64 \
    .venv/bin/python -u scripts/bowen_8gpu/run_alfworld_l1_suite.py \
    --output runs/bowen_alfworld_suite
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import time

from recipe.agent_benchmarks import skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import v21_adapter as alfworld

REPO = Path(__file__).resolve().parents[2]
WAVE1_DEFAULT = ['v2.9', 'v2.4', 'v2.6', 'v2.1']
WAVE2_DEFAULT = ['v2.7', 'v2.7.1', 'v2.8']


def _find_ep1_memory(run_dir: Path) -> Path:
    """Locate the final experience_memory.json after epoch01 task057."""
    ep1 = run_dir / 'epoch01'
    candidates = sorted(ep1.glob('task*/experience_memory.json'))
    if not candidates:
        raise FileNotFoundError(f'No epoch01 experience_memory.json found under {ep1}')
    return candidates[-1]


async def ensure_baseline(source: Path, suite_root: Path):
    """Run a fresh 134-task no-skill baseline if none is present yet."""
    baseline_sum = source / 'baseline/summary.json'
    if baseline_sum.exists():
        b = read(baseline_sum)
        print(f'[baseline] Reusing verified baseline: {b["passed"]}/{b["total"]} ({b["accuracy"]*100:.2f}%)', flush=True)
        return b
    splits = read(source / 'splits.json')
    initial = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}
    print('[baseline] Running fresh 134-task no-skill ALFWorld baseline...', flush=True)
    b = await alfworld.phase(source / 'baseline', splits['test'], initial, samples=1, label='alfworld-bowen-baseline')
    print(f'[baseline] Completed: {b["passed"]}/{b["total"]} ({b["accuracy"]*100:.2f}%)', flush=True)
    return b


async def run_variant(suite_root: Path, source: Path, marker: Path, variant: str,
                      reuse_from: Path | None = None, case_seed: Path | None = None):
    tag = variant.replace('.', '')
    ctrl_root = suite_root / f'ctrl_{tag}'
    ctrl_root.mkdir(parents=True, exist_ok=True)
    label = f'bowen_{tag}'
    out_dir = REPO / 'runs' / f'alfworld_l1_{label}'
    if (out_dir / 'summary.json').exists():
        res = read(out_dir / 'summary.json')
        print(f'[{variant}] Already complete: selected={res["selected_test_score"]}/134 ({out_dir})', flush=True)
        return variant, out_dir, res
    print(f'[{variant}] Starting 3-epoch ALFWorld L1 -> {out_dir}', flush=True)
    await skillopt_v21.run(
        ctrl_root,
        marker,
        sources={'alfworld': source},
        reuse_from=reuse_from,
        variant=variant,
        benchmarks=['alfworld'],
        child_label=label,
        case_seeds={'alfworld': str(case_seed)} if case_seed else None,
    )
    res = read(out_dir / 'summary.json')
    print(f'[{variant}] COMPLETE: selected={res["selected_test_score"]}/134 (baseline={res["baseline"]["passed"]}/134)', flush=True)
    return variant, out_dir, res


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=REPO / 'runs/bowen_alfworld_suite')
    parser.add_argument('--wave1', nargs='*', default=WAVE1_DEFAULT,
                        help='No-case-memory variants (first variant generates Ep1 trajectories reused by peers)')
    parser.add_argument('--wave2', nargs='*', default=WAVE2_DEFAULT,
                        help='Case-memory variants seeded from Wave 1 anchor Ep1 experience memory')
    parser.add_argument('--fresh-ep1', action='store_true',
                        help='Run all Wave 1 variants with independent Ep1 trajectories instead of reusing anchor Ep1')
    parser.add_argument('--top-k', type=int, default=3, help='Number of top L1 winners to nominate for 6-epoch RL')
    args = parser.parse_args()

    os.environ.setdefault('LAYEREVO_EXTERNAL_BACKEND', '1')
    suite_root = args.output.resolve()
    suite_root.mkdir(parents=True, exist_ok=True)

    # 1. Materialize pinned ALFWorld 39/18/134 source & verify baseline
    source = alfworld.prepare_source(suite_root / 'source')
    baseline = await ensure_baseline(source, suite_root)
    marker = suite_root / 'ready.json'
    write(marker, {'state': 'complete', 'baseline': baseline, 'time': time.time()})

    completed = {}

    # 2. Wave 1: run anchor variant (default v2.9) first so others can reuse identical Ep1 trajectories & seed memory
    if args.wave1:
        anchor = args.wave1[0]
        peers = args.wave1[1:]
        if args.fresh_ep1:
            results = await asyncio.gather(*(run_variant(suite_root, source, marker, v) for v in args.wave1))
            for v, out_dir, res in results:
                completed[v] = (out_dir, res)
        else:
            v, anchor_dir, res = await run_variant(suite_root, source, marker, anchor)
            completed[v] = (anchor_dir, res)
            if peers:
                peer_results = await asyncio.gather(*(
                    run_variant(suite_root, source, marker, p, reuse_from=anchor_dir) for p in peers
                ))
                for pv, out_dir, pres in peer_results:
                    completed[pv] = (out_dir, pres)

    # 3. Wave 2: Case-memory variants (v2.7, v2.7.1, v2.8) seeded from anchor Ep1 memory
    if args.wave2:
        anchor_v = args.wave1[0] if args.wave1 else 'v2.9'
        anchor_dir = completed[anchor_v][0] if anchor_v in completed else (REPO / 'runs' / f'alfworld_l1_bowen_{anchor_v.replace(".", "")}')
        seed_mem = _find_ep1_memory(anchor_dir)
        print(f'[wave2] Using training-only Ep1 case seed: {seed_mem}', flush=True)
        w2_results = await asyncio.gather(*(
            run_variant(suite_root, source, marker, v, case_seed=seed_mem) for v in args.wave2
        ))
        for v, out_dir, res in w2_results:
            completed[v] = (out_dir, res)

    # 4. Build leaderboard and nominate Top-K L1 winners for Stage 2 (+6-epoch RL)
    ranked = []
    for variant, (out_dir, res) in completed.items():
        epochs_summary = [
            {'epoch': e['epoch'], 'passed': e['test']['passed'], 'total': e['test']['total'], 'accepted': e.get('accepted')}
            for e in res.get('epochs', [])
        ]
        peak = max((e['passed'] for e in epochs_summary), default=res['selected_test_score'])
        ranked.append({
            'variant': variant,
            'run_dir': str(out_dir.resolve()),
            'selected_test_score': int(res['selected_test_score']),
            'peak_test_score': int(peak),
            'baseline_score': int(res['baseline']['passed']),
            'gain_over_baseline': int(res['selected_test_score']) - int(res['baseline']['passed']),
            'skill_chars': len((res.get('selected_state') or {}).get('skills', '')),
            'epochs': epochs_summary,
        })
    ranked.sort(key=lambda r: (r['selected_test_score'], r['peak_test_score']), reverse=True)
    top_k = ranked[:args.top_k]

    leaderboard = {
        'state': 'complete',
        'benchmark': 'alfworld',
        'split': '39/18/134',
        'baseline': baseline,
        'ranked': ranked,
        'top_k_for_rl': top_k,
        'time': time.time(),
    }
    lb_path = suite_root / 'l1_leaderboard.json'
    write(lb_path, leaderboard)

    print('\n================ ALFWorld L1 Leaderboard ================')
    for i, row in enumerate(ranked, 1):
        mark = '  <-- TOP-3 FOR +6RL' if i <= args.top_k else ''
        ep_str = ' -> '.join(f"E{e['epoch']}:{e['passed']}" for e in row['epochs'])
        print(f"#{i} {row['variant']:6s} | selected={row['selected_test_score']:2d}/134 (+{row['gain_over_baseline']:+d}) | {ep_str}{mark}")
    print(f'\nSaved leaderboard to: {lb_path}')


if __name__ == '__main__':
    asyncio.run(main())

"""CLI entrypoint for LayerEvo v7 (wf_040 L2, zero test@1, native Pre-RL select, Stage 5 L1+L3)."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import v7, v7_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=v7.COUNTS, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--run-root', type=Path, default=None)
    parser.add_argument('--l2-timing', choices=('static', 'dynamic'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--l1-l3-only', action='store_true')
    mode.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--skip-l1-l3-ablation', action='store_true')
    args = parser.parse_args()

    for name in ('httpx', 'httpx2', 'openai', 'httpcore'):
        logging.getLogger(name).setLevel(logging.WARNING)

    if args.run_root is not None:
        os.environ['LAYEREVO_V7_RUN_ROOT'] = str(args.run_root.resolve())
    elif args.output is not None:
        os.environ['LAYEREVO_V7_RUN_ROOT'] = str(args.output.resolve().parent)

    run_root = v7_backend.active_run_root()
    if args.aggregate_only:
        agg = v7_backend.aggregate_all_summaries(run_root)
        print(json.dumps(agg, indent=2, ensure_ascii=False))
        return

    if not args.benchmark:
        parser.error('--benchmark is required unless --aggregate-only is set')

    root = (args.output or (run_root / args.benchmark)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    spec = v7.execution_specification(args.benchmark, root, args.l2_timing)

    if args.prepare_only:
        v7.write(root / 'specification.json', spec)
        print(f'Prepared v7 specification (wf_040, zero test@1) for {args.benchmark} at {root} (not started).')
        return

    if args.l1_l3_only:
        main_summary = v7.read(root / 'v7_summary.json')
        l1_l3 = v7.run_l1_l3_ablation(root, spec, v7_backend, main_summary=main_summary)
        main_summary['l1_only_rl'] = l1_l3
        main_summary['test_avg8']['l1_only_rl_best'] = l1_l3['test_avg8']['best_rl']
        main_summary['test_avg8']['l1_only_rl_final'] = l1_l3['test_avg8']['final']
        main_summary['errors']['l1_only_rl_best'] = l1_l3['errors']['best_rl']
        main_summary['errors']['l1_only_rl_final'] = l1_l3['errors']['final']
        v7.write(root / 'v7_summary.json', main_summary)
        v7.write(root / 'summary.json', main_summary)
        v7_backend.stop_local_inference(args.benchmark)
        v7_backend.aggregate_all_summaries(run_root)
        print(f'Completed v7 Stage 5 L1+L3 ablation for {args.benchmark}: {json.dumps(l1_l3["test_avg8"])}')
        return

    try:
        result = v7.run(
            root,
            spec,
            v7_backend,
            run_l1_l3_ablation_stage5=not args.skip_l1_l3_ablation,
        )
    except Exception as exc:
        failure = {
            'state': 'failed',
            'version': 'v7',
            'benchmark': args.benchmark,
            'time': time.time(),
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        }
        v7.write(root / 'controller_failure.json', failure)
        v7.write(root / 'status.json', failure)
        raise
    else:
        if result.get('state') == 'complete_l1_l2':
            v7.write(root / 'status.json', {
                'state': 'complete_l1_l2',
                'version': 'v7',
                'benchmark': args.benchmark,
                'selected_l1_l2': result['selected_l1_l2']['id'],
                'time': time.time(),
            })
            print(f'Completed v7 L1+L2 {args.benchmark}: selected_l1_l2={result["selected_l1_l2"]["id"]}')
            return
        if result.get('state') == 'complete_pre_rl':
            v7.write(root / 'status.json', {
                'state': 'complete_pre_rl',
                'version': 'v7',
                'benchmark': args.benchmark,
                'selected_l1_l2': result['selected_l1_l2']['id'],
                'selected_pre_rl_arm': result['selected_pre_rl_arm'],
                'time': time.time(),
            })
            print(
                f'Completed v7 Phase A (Pre-RL) {args.benchmark}: '
                f'selected_l1_l2={result["selected_l1_l2"]["id"]}, '
                f'selected_pre_rl_arm={result["selected_pre_rl_arm"]} ({result["selected_pre_rl_val"]:.4f})'
            )
            return
        v7.write(root / 'status.json', {
            'state': 'complete',
            'version': 'v7',
            'benchmark': args.benchmark,
            'selected_pre_rl_arm': result['selected_pre_rl_arm'],
            'selected_final': result['selected_final']['id'],
            'time': time.time(),
        })
        v7_backend.aggregate_all_summaries(run_root)
        print(
            f'Completed v7 {args.benchmark}: pre_rl={result["selected_pre_rl_arm"]}, '
            f'final={result["selected_final"]["id"]} ({result["selected_final"]["tier"]}), '
            f'test_avg8={json.dumps(result["test_avg8"], ensure_ascii=False)}'
        )


if __name__ == '__main__':
    main()

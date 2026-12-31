"""CLI entrypoint for LayerEvo hierarchical self-evolution."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import time
import traceback

from layerevo import backend, pipeline
from layerevo.io import read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=pipeline.COUNTS, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--run-root', type=Path, default=None)
    parser.add_argument('--l2-timing', choices=('static', 'dynamic'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--l1-l3-only', action='store_true')
    mode.add_argument('--l2-l3-only', action='store_true')
    mode.add_argument('--posthoc-l3-only', action='store_true')
    mode.add_argument('--pure-rl-only', action='store_true')
    mode.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--skip-l1-l3-ablation', action='store_true')
    args = parser.parse_args()

    for name in ('httpx', 'httpx2', 'openai', 'httpcore'):
        logging.getLogger(name).setLevel(logging.WARNING)

    if args.run_root is not None:
        os.environ['LAYEREVO_RUN_ROOT'] = str(args.run_root.resolve())
    elif args.output is not None:
        os.environ['LAYEREVO_RUN_ROOT'] = str(args.output.resolve().parent)

    run_root = backend.active_run_root()
    if args.aggregate_only:
        agg = backend.aggregate_all_summaries(run_root)
        print(json.dumps(agg, indent=2, ensure_ascii=False))
        return

    if not args.benchmark:
        parser.error('--benchmark is required unless --aggregate-only is set')

    root = (args.output or (run_root / args.benchmark)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    spec = pipeline.execution_specification(args.benchmark, root, args.l2_timing)

    if args.prepare_only:
        write_json(root / 'specification.json', spec)
        print(f'Prepared LayerEvo specification for {args.benchmark} at {root} (not started).')
        return

    if args.pure_rl_only:
        sum_path = root / 'summary.json'
        main_summary = read_json(sum_path) if sum_path.is_file() else None
        pure_rl = pipeline.run_pure_rl_ablation(root, spec, backend, main_summary=main_summary)
        backend.stop_local_inference(args.benchmark)
        print(f'Completed standalone Pure RL ablation for {args.benchmark}: {json.dumps(pure_rl["test_avg8"])}')
        return

    if args.posthoc_l3_only:
        sum_path = root / 'summary.json'
        main_summary = read_json(sum_path) if sum_path.is_file() else None
        posthoc = pipeline.run_posthoc_l3_ablation(root, spec, backend, main_summary=main_summary)
        backend.stop_local_inference(args.benchmark)
        print(f'Completed Post-hoc L3 stacking ablation for {args.benchmark}: {json.dumps(posthoc["test_avg8"])}')
        return

    if args.l2_l3_only:
        sum_path = root / 'summary.json'
        main_summary = read_json(sum_path) if sum_path.is_file() else None
        l2_l3 = pipeline.run_l2_l3_ablation(root, spec, backend, main_summary=main_summary)
        if main_summary is not None:
            main_summary['l2_only_rl'] = l2_l3
            main_summary['test_avg8']['l2_only_rl_best'] = l2_l3['test_avg8']['best_rl']
            main_summary['test_avg8']['l2_only_rl_final'] = l2_l3['test_avg8']['final']
            main_summary['errors']['l2_only_rl_best'] = l2_l3['errors']['best_rl']
            main_summary['errors']['l2_only_rl_final'] = l2_l3['errors']['final']
            write_json(sum_path, main_summary)
            backend.aggregate_all_summaries(run_root)
        backend.stop_local_inference(args.benchmark)
        print(f'Completed L2+L3 ablation for {args.benchmark}: {json.dumps(l2_l3["test_avg8"])}')
        return

    if args.l1_l3_only:
        main_summary = read_json(root / 'summary.json')
        l1_l3 = pipeline.run_l1_l3_ablation(root, spec, backend, main_summary=main_summary)
        main_summary['l1_only_rl'] = l1_l3
        main_summary['test_avg8']['l1_only_rl_best'] = l1_l3['test_avg8']['best_rl']
        main_summary['test_avg8']['l1_only_rl_final'] = l1_l3['test_avg8']['final']
        main_summary['errors']['l1_only_rl_best'] = l1_l3['errors']['best_rl']
        main_summary['errors']['l1_only_rl_final'] = l1_l3['errors']['final']
        write_json(root / 'summary.json', main_summary)
        backend.stop_local_inference(args.benchmark)
        backend.aggregate_all_summaries(run_root)
        print(f'Completed L1+L3 ablation for {args.benchmark}: {json.dumps(l1_l3["test_avg8"])}')
        return

    try:
        result = pipeline.run(
            root,
            spec,
            backend,
            run_l1_l3_ablation_stage5=not args.skip_l1_l3_ablation,
        )
    except Exception as exc:
        failure = {
            'state': 'failed',
            'benchmark': args.benchmark,
            'time': time.time(),
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        }
        write_json(root / 'controller_failure.json', failure)
        write_json(root / 'status.json', failure)
        raise
    else:
        if result.get('state') == 'complete_l1_l2':
            write_json(root / 'status.json', {
                'state': 'complete_l1_l2',
                'benchmark': args.benchmark,
                'selected_l1_l2': result['selected_l1_l2']['id'],
                'time': time.time(),
            })
            print(f'Completed L1+L2 {args.benchmark}: selected_l1_l2={result["selected_l1_l2"]["id"]}')
            return
        if result.get('state') == 'complete_pre_rl':
            write_json(root / 'status.json', {
                'state': 'complete_pre_rl',
                'benchmark': args.benchmark,
                'selected_l1_l2': result['selected_l1_l2']['id'],
                'selected_pre_rl_arm': result['selected_pre_rl_arm'],
                'time': time.time(),
            })
            print(
                f'Completed Phase A (Pre-RL) {args.benchmark}: '
                f'selected_l1_l2={result["selected_l1_l2"]["id"]}, '
                f'selected_pre_rl_arm={result["selected_pre_rl_arm"]} ({result["selected_pre_rl_val"]:.4f})'
            )
            return
        write_json(root / 'status.json', {
            'state': 'complete',
            'benchmark': args.benchmark,
            'selected_pre_rl_arm': result['selected_pre_rl_arm'],
            'selected_final': result['selected_final']['id'],
            'time': time.time(),
        })
        backend.aggregate_all_summaries(run_root)
        print(
            f'Completed {args.benchmark}: pre_rl={result["selected_pre_rl_arm"]}, '
            f'final={result["selected_final"]["id"]} ({result["selected_final"]["tier"]}), '
            f'test_avg8={json.dumps(result["test_avg8"], ensure_ascii=False)}'
        )


if __name__ == '__main__':
    main()

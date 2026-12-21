"""CLI entrypoint for LayerEvo v5 (VERL V1 + vLLM + FlashAttention 2)."""

import argparse
import logging
from pathlib import Path
import time
import traceback

from recipe.agent_benchmarks import v5, v5_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=v5.COUNTS, required=True)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--l2-timing', choices=('static', 'dynamic'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--test-avg8-only', action='store_true')
    mode.add_argument('--rl-test-only', action='store_true')
    args = parser.parse_args()

    for name in ('httpx', 'httpx2', 'openai', 'httpcore'):
        logging.getLogger(name).setLevel(logging.WARNING)

    root = (args.output or (v5_backend.ROOT / args.benchmark)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    spec = v5.execution_specification(args.benchmark, root, args.l2_timing)
    if args.prepare_only:
        v5.write(root / 'specification.json', spec)
        print(f'Prepared v5 specification for {args.benchmark} at {root} (not started).')
        return
    if args.test_avg8_only or args.rl_test_only:
        if v5.read(root / 'status.json')['state'] != 'complete':
            raise ValueError('Finish the v5 main run before starting a test supplement')
        runner = v5_backend.run_rl_test_supplement if args.rl_test_only else v5_backend.run_test_avg8
        try:
            runner(root, spec)
        finally:
            if v5_backend.manages_dual_inference(args.benchmark):
                v5_backend.dual_inference_backend(args.benchmark).stop_sync()
        return

    hold = root / 'hold_before_training'
    if hold.is_file():
        v5.write(root / 'status.json', {'state': 'waiting_for_priority_run', 'after': hold.read_text().strip()})
        while hold.is_file():
            time.sleep(15)

    try:
        result = v5.run(root, spec, v5_backend)
    except Exception as exc:
        failure = {
            'state': 'failed',
            'version': 'v5',
            'benchmark': args.benchmark,
            'time': time.time(),
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        }
        v5.write(root / 'controller_failure.json', failure)
        v5.write(root / 'status.json', failure)
        raise
    else:
        if result.get('state') == 'complete_l1_l2':
            v5.write(root / 'status.json', {
                'state': 'complete_l1_l2',
                'version': 'v5',
                'benchmark': args.benchmark,
                'selected_l1_l2': result['selected_l1_l2']['id'],
                'time': time.time(),
            })
            print(f'Completed L1+L2 {args.benchmark}: selected_l1_l2={result["selected_l1_l2"]["id"]}')
            return
        v5.write(root / 'status.json', {'state': 'complete', 'version': 'v5', 'benchmark': args.benchmark, 'time': time.time()})
        print(f'Completed v5 {args.benchmark}: selected_final={result["selected_final"]["id"]} ({result["selected_final"]["tier"]})')
        v5_backend.run_test_avg8(root, spec)


if __name__ == '__main__':
    main()

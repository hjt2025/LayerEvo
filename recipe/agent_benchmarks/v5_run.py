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
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()

    for name in ('httpx', 'httpx2', 'openai', 'httpcore'):
        logging.getLogger(name).setLevel(logging.WARNING)

    root = (args.output or (v5_backend.ROOT / args.benchmark)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    spec = v5.specification(args.benchmark)
    if args.prepare_only:
        v5.write(root / 'specification.json', spec)
        print(f'Prepared v5 specification for {args.benchmark} at {root} (not started).')
        return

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
        v5.write(root / 'status.json', {'state': 'complete', 'version': 'v5', 'benchmark': args.benchmark, 'time': time.time()})
        print(f'Completed v5 {args.benchmark}: selected_final={result["selected_final"]["id"]} ({result["selected_final"]["tier"]})')


if __name__ == '__main__':
    main()

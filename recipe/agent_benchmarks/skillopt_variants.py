import argparse
import asyncio
import fcntl
from pathlib import Path
import time

from recipe.agent_benchmarks import long_context, skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import wait_for


async def run(root, after, reuse_from):
    await wait_for(root, after)
    if (root/'summary.json').exists():
        return
    external = read(root/'external_versions.json') if (root/'external_versions.json').exists() else {}
    if external:
        await long_context.upgrade(root, [value['unit'] for value in external.values()])
    else:
        await long_context.ensure(root)
    ready = read(reuse_from/'backend_state.json')
    date = root.name.rsplit('_', 1)[-1]
    branches = {'v2.1': root.parent/f'skillopt_v21_{date}',
                'v2.2': root.parent/f'skillopt_v22_{date}',
                'v2.3': root.parent/f'skillopt_v23_{date}'}
    pointer = root.parent/'active_skillopt_batch.json'
    current = read(pointer) if pointer.exists() else {}
    write(pointer, {**current, 'batch': 'v21-v22-v23_'+date, 'variants_controller': str(root),
        'spreadsheetbench': str(root.parent/f'spreadsheetbench_l1_v21_{date}'),
        'officeqa': str(root.parent/f'officeqa_l1_v21_{date}'),
        'versions': {version: str(output) for version, output in branches.items()}})
    write(root/'status.json', {'state': 'running', 'versions': list(branches), 'benchmarks': 2,
        'epochs_per_experiment': 3, 'time': time.time()})
    async def one(version, output):
        try:
            if version in external:
                await wait_for(root/f'wait_{version}', output/'summary.json')
                return version, read(output/'summary.json')
            result = await skillopt_v21.run(output, after, reuse_from=reuse_from,
                                          variant=version, backend_ready=ready)
            return version, result
        except Exception as error:
            write(output/'status.json', {'state': 'error', 'error': str(error), 'time': time.time()})
            raise
    results = await asyncio.gather(*(one(version, output) for version, output in branches.items()),
                                   return_exceptions=True)
    failures = [str(r) for r in results if isinstance(r, BaseException)]
    if failures:
        write(root/'status.json', {'state': 'retry_pending', 'errors': failures, 'time': time.time()})
        raise RuntimeError('Version branches need resume: '+'; '.join(failures))
    write(root/'summary.json', {'state': 'complete', 'versions': dict(results)})
    write(root/'status.json', {'state': 'complete', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--reuse-from', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.after.resolve(), args.reuse_from.resolve()))


if __name__ == '__main__':
    main()

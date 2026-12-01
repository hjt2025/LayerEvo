import argparse
import asyncio
import fcntl
from pathlib import Path
import shutil
import time

from recipe.agent_benchmarks import skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend
from recipe.officeqa import v17 as office


def prepare_source(root, original):
    if office.MAX_TOOL_TURNS != 40:
        raise ValueError('This experiment requires OFFICEQA_MAX_TOOL_TURNS=40')
    protocol = {'max_tool_turns': 40, 'max_completion_tokens': office.MAX_COMPLETION_TOKENS,
                'context_tokens': office.CONTEXT_TOKENS, 'temperature': 1,
                'thinking': False, 'search_mode': 'offline', 'use_local_tools': True,
                'train_tasks': 74, 'test_tasks': 172, 'samples_per_train_task': 8,
                'epochs': 3, 'initial_skill': None, 'initial_memory': None,
                'reuse_24_round_trajectories': False,
                'baseline': 'fresh shared 40-round no-skill test',
                'selection': 'test-selected exploratory; ties retained'}
    pin = root/'protocol.json'
    if pin.exists() and read(pin) != protocol:
        raise ValueError('Cannot change the pinned 40-round experiment protocol')
    write(pin, protocol)
    source = root/'source'
    source.mkdir(parents=True, exist_ok=True)
    for name in ['splits.json', 'split_manifest.json', 'train_items.json',
                 'val_items.json', 'test_items.json']:
        target = source/name
        if target.exists() and target.read_bytes() != (original/name).read_bytes():
            raise ValueError('Source split changed')
        if not target.exists():
            shutil.copyfile(original/name, target)
    office.validate_splits(read(source/'splits.json'))
    write(source/'manifest.json', {**read(original/'manifest.json'), **protocol,
          'version': 'OfficeQA 40-round source', 'source_history': str(original),
          'baseline_reference': str(source/'baseline/summary.json')})
    return source


async def run(root, original):
    source = prepare_source(root, original)
    if (root/'summary.json').exists():
        return read(root/'summary.json')
    await DualBackend(root, tool_calling=True).ensure(None)
    write(root/'status.json', {'state': 'running', 'stage': 'fresh_40_round_baseline',
                              'time': time.time()})
    initial = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True,
               'workflow': {}, 'adapter': None}
    baseline = await office.phase(source/'baseline', read(source/'splits.json')['test'],
                                  initial, 1, root.name+'-baseline')
    write(root/'baseline_complete.json', {'state': 'complete', 'baseline': baseline})
    write(root/'status.json', {'state': 'running', 'stage': 'three_parallel_L1_arms',
                              'time': time.time()})

    async def one(version):
        label = f'{version.replace(".", "")}_40rounds_20261125'
        return await skillopt_v21.run(root/label, root/'baseline_complete.json',
            sources={'officeqa': source}, variant=version, benchmarks=['officeqa'],
            child_label=label)

    versions = ['2.3', '2.4', '2.5']
    results = await asyncio.gather(*(one('v'+version) for version in versions),
                                   return_exceptions=True)
    errors = [str(result) for result in results if isinstance(result, BaseException)]
    if errors:
        raise RuntimeError('; '.join(errors))
    summary = {'state': 'complete', 'baseline': baseline,
               'results': dict(zip(versions, results))}
    write(root/'summary.json', summary)
    write(root/'status.json', {'state': 'complete', 'time': time.time()})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=office.ROOT)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(root, args.source.resolve()))


if __name__ == '__main__':
    main()

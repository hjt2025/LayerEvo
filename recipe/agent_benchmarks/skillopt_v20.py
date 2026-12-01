import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path
import shutil
import time

from layerevo.evolution import success_evidence
from recipe.agent_benchmarks import reflection_evidence_v20 as evidence
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import SOURCES, FOLLOWUPS_ROOT, RUNS, wait_for
from recipe.alfworld import memory_l1
from recipe.math_evolution.dual_backend import DualBackend
from recipe.officeqa import v17 as office
from recipe.spreadsheet_evolution import v17 as sheet


def prepare(root, name, source, after):
    root.mkdir(parents=True, exist_ok=True)
    for file in ['splits.json', 'split_manifest.json', 'train_items.json', 'val_items.json', 'test_items.json']:
        if not (root/file).exists():
            shutil.copyfile(source/file, root/file)
    baseline_path = source/'baseline/summary.json'
    has_baseline = baseline_path.exists()
    manifest = {**read(source/'manifest.json'), 'version': 'L1 v2.0', 'epochs': 3,
        'initial_skill': None, 'initial_memory': None, 'initial_weights': 'original Qwen3.5-4B Instruct',
        'source_history': str(source), 'after': str(after), 'continuation': False,
        'method': 'L1 v2.0: full epoch roll -> complete summaries -> joint reflection -> success-supported serial skill updates',
        'first_epoch_trajectories': 'fresh independent on-policy rollouts',
        'baseline_reference': str(baseline_path) if has_baseline else None,
        'baseline': ('reuse complete same-protocol no-skill baseline; never regenerate'
                     if has_baseline else 'fresh same-protocol no-skill baseline'),
        **({'baseline_sha256': hashlib.sha256(baseline_path.read_bytes()).hexdigest()} if has_baseline else {}),
        'success_evidence_required': True, 'all_failure_experiences': 'retain in memory; skip skill edit; excluded from formal skill generation',
        'unverified_corrections': 'withheld from organization, materialization and review',
        'formal_evidence_index': '0 = successful_procedure; i>=1 = paired failure_lessons[i-1]',
        'reflection_input_policy': {'version': evidence.VERSION, 'full_character_limit': 48000,
            'input_token_limit': 23500, 'output': 'plain text; metadata assigned by code',
            'mechanical_truncation': False, 'oversized_output': 'recompress complete previous text; max five attempts',
            'epoch_summary_barrier': True},
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            Path(__file__), Path(evidence.__file__), Path(success_evidence.__file__), Path(memory_l1.__file__), Path(sheet.__file__)]}}
    reuse = root/'trajectory_reuse.json'
    if reuse.exists():
        manifest['first_epoch_trajectories'] = 'reuse complete same-policy no-skill trajectories; regenerate v2.0 summaries, reflections and skills'
        manifest['trajectory_reuse'] = read(reuse)
        manifest['later_epoch_trajectories'] = 'fresh on-policy rollouts under the retained v2.0 skill'
    write(root/'manifest.json', manifest)
    return root


async def reflect(model, phase, ids, output):
    return await sheet.reflect(model, phase, ids, output,
                               evidence_builder=evidence.build, evidence_version=evidence.VERSION)


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    model.require_success_evidence = True
    return await memory_l1.evolve(layer, model, [success_evidence.prepare(row) for row in insights],
                                 output, current=current, experience_epoch=experience_epoch)


async def one(root, name, source, after, ready):
    prepare(root, name, source, after)
    if (root/'summary.json').exists():
        return read(root/'summary.json')
    write(root/'backend_state.json', ready)
    options = {'phase_runner': office.phase, 'split_validator': office.validate_splits,
               'base_protocol': office.PROTOCOL} if name == 'officeqa' else {}
    await sheet.run(root, after, reflection_runner=reflect, evolution_runner=evolve,
                    tag=root.name, baseline_reference=source/'baseline/summary.json', **options)
    return read(root/'summary.json')


async def run(root, sources=None, after=None):
    sources = sources or SOURCES
    after = after or FOLLOWUPS_ROOT/'l1_complete.json'
    await wait_for(root, after)
    if (root/'summary.json').exists():
        return
    write(root/'backend_state.json', read(sources['spreadsheetbench']/'backend_state.json'))
    await DualBackend(root, tool_calling=True).ensure(None)
    ready = read(root/'backend_state.json')
    write(root/'status.json', {'state': 'running', 'stage': 'parallel L1 v2.0', 'epochs_per_benchmark': 3,
                              'time': time.time()})
    names = ['spreadsheetbench', 'officeqa']
    roots = {name: RUNS/f'{name}_l1_v20_20261121' for name in names}
    results = await asyncio.gather(*(one(roots[name], name, sources[name], after, ready) for name in names))
    write(root/'summary.json', {'state': 'complete', 'version': 'v2.0', 'epochs_per_benchmark': 3,
        'results': {name: {'root': str(roots[name]), 'baseline': result['baseline'],
                         'selected_test_score': result['selected_test_score'],
                         'test_selected_exploratory': True} for name, result in zip(names, results)}})
    write(root/'status.json', {'state': 'complete', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--after', type=Path)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, after=args.after.resolve() if args.after else None))


if __name__ == '__main__':
    main()

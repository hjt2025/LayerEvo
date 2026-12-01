"""v1.7.2: organize all epoch experience, then edit the skill library once."""

import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from layerevo.evolution import skill_reflection_compact as compact
from recipe.alfworld import arms, compact_l1, memory_l1, merged_test_gate_l1
from recipe.alfworld.catalog_guide_test_gate_l1 import sequence
from recipe.alfworld.no_skill_suite import disk_guard
from recipe.alfworld.online_l1 import checked_record
from recipe.alfworld.test_gate_l1 import verified_baseline
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted, POLICY, skip_update
from recipe.agent_benchmarks.run_suite import read, write

VERSION = 'v1.7.2'
reflector = compact_l1.reflector
analyses = merged_test_gate_l1.analyses


async def evolve(model, insights, output, current, epoch, source_phase):
    valid = [{**row, 'source_phase': str(source_phase.resolve()), 'training_epoch': epoch}
             for row in insights if not row.get('_reflection_failure')]
    write(output / 'reflection_status.json', {'completed': len(valid),
        'skipped_task_ids': [row['task_id'] for row in insights if row.get('_reflection_failure')]})
    if not valid:
        return current
    try:
        return await compact_l1.evolve('L1', model, valid, output, current=current, experience_epoch=epoch)
    except ModelAttemptsExhausted as error:
        retained, _ = skip_update(current, output, error)
        bank = output / 'experience_memory.json'
        if bank.exists():
            retained['skill_memory_path'] = str(bank.resolve())
        return retained


async def run(root, baseline_source):
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    schedule = read(root / 'schedule.json')
    after_all_rl = schedule.get('after') == 'rl_complete'
    version = schedule.get('version', VERSION)
    trigger = Path(schedule['rl_root']) / ('summary.json' if after_all_rl else 'epoch03/result.json')
    while not trigger.exists() or (not after_all_rl and not (root / 'gate_entered.json').exists()):
        write(root / 'status.json', {'state': 'waiting_for_rl_complete' if after_all_rl else 'waiting_for_rl_epoch3',
            'time': time.time()})
        await asyncio.sleep(15)
    if after_all_rl and read(trigger).get('state') != 'complete':
        raise ValueError('All six RL epochs and evaluations must finish before L1')
    prerequisites = [Path(path) for path in schedule.get('prerequisite_summaries', [])]
    while any(not path.exists() or read(path).get('state') != 'complete' for path in prerequisites):
        write(root / 'status.json', {'state': 'waiting_for_l2_complete',
            'prerequisites': [str(path) for path in prerequisites], 'time': time.time()})
        await asyncio.sleep(30)
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    baseline = verified_baseline(baseline_source)
    repair_coverage = schedule.get('repair_outline_coverage', False)
    checked_record(root / 'manifest.json', {'version': version, 'parent_method': 'v1.7.2' if repair_coverage else 'v1.7',
        'initial_state': initial, 'epochs': 3, 'train_tasks': 57, 'samples_per_task': 8,
        'training_splits': ['train', 'val'], 'trajectories_per_epoch': 456,
        'skill_updates_per_epoch': 1, 'max_skill_characters': 24000,
        'method': 'all epoch reflections -> accumulated memory -> capability outline -> add/modify/delete -> audit',
        'repair_outline_coverage': repair_coverage,
        'coverage_policy': 'preserve sections, classify missing IDs; retain uncertain records explicitly' if repair_coverage else 'strict complete coverage',
        'gate': '134 test tasks each epoch; accept ties or improvement, otherwise revert skills; retain memory',
        'test_selected_exploratory': True, 'test_feedback_to_generator': False,
        'baseline_source': str(baseline_source), 'inference_gpus': 2, 'api_enabled': False,
        'temperature': arms.TEMPERATURE, 'thinking': False, 'retry_policy': POLICY,
        'max_environment_calls': arms.MAX_ENV_STEPS, 'max_output_tokens': arms.MAX_OUTPUT_TOKENS,
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                          for m in [compact_l1, memory_l1, merged_test_gate_l1, compact]}})
    def make_reflector(**kwargs):
        model = reflector(**kwargs)
        model.repair_outline_coverage = repair_coverage
        return model
    module = SimpleNamespace(reflector=make_reflector, analyses=analyses, evolve=evolve)
    return await sequence(root, initial, baseline, module=module,
                          phase_guard=lambda: disk_guard(root), version=version)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        asyncio.run(run(root, args.baseline_source.resolve()))
    except Exception as error:
        write(root / 'status.json', {'state': 'failed', 'error': str(error), 'time': time.time()})
        raise


if __name__ == '__main__':
    main()

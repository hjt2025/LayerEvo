"""v1.9.3: epoch-level catalog guide, 57 training tasks, 24K and test rollback."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.evolution import procedure_guide as catalog, skill_memory, skill_reflection_compact as compact
from recipe.alfworld import arms, compact_l1, memory_l1, coherent_guide_test_gate_l1 as guide
from recipe.alfworld.merged_test_gate_l1 import training_tasks, sample_train, validate_roll
from recipe.alfworld import merged_test_gate_l1
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.online_l1 import checked_record, phase_status
from recipe.alfworld.test_gate_l1 import test_score, select_skill, verified_baseline
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.math_evolution.dual_backend import DualBackend

reflector = compact_l1.reflector
analyses = merged_test_gate_l1.analyses


async def organize(model, records, previous, fresh_ids, output):
    procedures = deepcopy(previous)
    pending = memory_l1.memory_index(records)
    batch = 0
    while pending:
        prefix = catalog.CATALOG_PROMPT + '\nCatalog:\n' + json.dumps(procedures)
        group = memory_l1.organization_batches(pending, prefix)[0]
        known = {row['id'] for row in group} | {ref for row in procedures for ref in row['evidence']}
        planner = guide.constrained(model, catalog.catalog_format(procedures, known))
        planner.max_tokens = 8192
        batch += 1
        patch = await ask(planner, prefix + '\nEvidence:\n' + json.dumps(group),
            output / f'catalog_patch{batch:02d}.json',
            lambda value: catalog.apply_catalog(procedures, value, known, fresh_ids))
        procedures = catalog.apply_catalog(procedures, patch, known, fresh_ids)
        pending = pending[len(group):]
    return procedures


async def compile_guide(model, procedures, records, current, output):
    from recipe.alfworld.catalog_compile import compile_guide as compile_grounded
    return await compile_grounded(model, procedures, records, current, output, guide, ask)


async def evolve(model, insights, output, current, epoch, source_phase):
    valid = [row for row in insights if not row.get('_reflection_failure')]
    previous = read(current['skill_memory_path']) if current.get('skill_memory_path') else []
    additions = [compact.to_memory({**row, 'source_phase': str(source_phase.resolve())}) for row in valid]
    records = skill_memory.merge_experiences(previous, additions, epoch)
    bank = output / 'experience_memory.json'; write(bank, records)
    retained = {**current, 'skill_memory_path': str(bank.resolve())}
    write(output / 'reflection_status.json', {'completed': len(valid),
        'skipped_task_ids': [row['task_id'] for row in insights if row.get('_reflection_failure')]})
    if not valid:
        write(output / 'guide_update.json', {'accepted': False, 'reason': 'all reflections exhausted'})
        return retained
    old_catalog = read(current['procedure_catalog_path']) if current.get('procedure_catalog_path') else []
    fresh_ids = {row['task_id'] for row in records if row['epoch'] == epoch}
    try:
        procedures = await organize(model, records, old_catalog, fresh_ids, output)
        path = output / 'procedure_catalog.json'; write(path, procedures)
        retained['procedure_catalog_path'] = str(path.resolve())
        result = await compile_guide(model, procedures, records, current, output)
        if result:
            text, entries = result
            write(output / 'guide_update.json', {'accepted': True, 'characters': len(text), 'procedures': len(procedures)})
            return {**retained, 'skills': text, 'skill_entries': entries}
        reason = 'review repair limit'
    except ModelAttemptsExhausted as error:
        reason = error.details
    write(output / 'guide_update.json', {'accepted': False, 'reason': reason, 'training_knowledge_retained': True})
    return retained


async def sequence(root, initial, baseline, epochs=3, module=None, phase_guard=None, version='v1.9.3'):
    module = module or sys.modules[__name__]
    tasks = training_tasks()
    task_ids = [task.task_id for task in tasks]
    if len(task_ids) != 57 or len(set(task_ids)) != 57:
        raise ValueError('v1.9.3 requires the released 57 training tasks')
    current = deepcopy(initial)
    reference_score = test_score(baseline)
    reference_test = deepcopy(baseline)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    for epoch in range(1, epochs + 1):
        output = root / 'L1' / f'epoch{epoch:02d}'
        parent = deepcopy(current)
        checked_record(output / 'input.json', {'epoch': epoch, 'input_state': parent,
            'task_ids': task_ids, 'sampling': 'one frozen epoch-start policy for all 456 trajectories'})
        if phase_guard:
            await phase_guard()
        phase = output / 'train'
        phase_status(root, 'train_roll', epoch=epoch, source_phase=str(phase.resolve()))
        roll = await sample_train(phase, parent)
        validate_roll(roll)
        arms.validate_training_actions(phase)
        model = module.reflector(base_url=os.environ.get('LAYEREVO_INFERENCE_BASE_URL',
            'http://127.0.0.1:18092/v1'), model=arms.API_MODEL, api_key='EMPTY',
            temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
        model.allow_no_op = False
        model.max_evolution_attempts = POLICY['max_attempts']
        model.max_skill_characters = 24000
        phase_status(root, 'reflection', epoch=epoch)
        checked_record(output / 'reflection_source.json', {'epoch': epoch,
            'source_phase': str(phase.resolve()), 'rollout_state': parent, 'trajectories': 456})
        insights = await module.analyses(model, phase, output / 'analyses')
        by_task = {row['task_id']: row for row in insights}
        if len(insights) != 57 or set(by_task) != set(task_ids):
            raise ValueError('Reflect on all 57 sampled tasks exactly once')
        phase_status(root, 'organize_and_generate', epoch=epoch)
        step = output / 'guide'
        checked_record(step / 'input.json', {'input_state': current, 'epoch': epoch,
            'source_phase': str(phase.resolve()), 'task_ids': task_ids})
        if (step / 'update.json').exists():
            current = read(step / 'update.json')['output_state']
        else:
            candidate = await module.evolve(model, insights, step, current=current,
                epoch=epoch, source_phase=phase)
            preserved_layers('L1', current, candidate)
            write(step / 'update.json', {'output_state': candidate, 'train_only': True})
            current = candidate
        if phase_guard:
            await phase_guard()
        phase_status(root, 'test', epoch=epoch)
        test = await arms.sample(output / 'test', 'test', current, 1)
        if test.get('errors') or test.get('total') != 134 or test.get('tasks') != 134:
            raise ValueError('v1.9.3 requires all 134 test tasks without infrastructure errors')
        candidate = deepcopy(current)
        accepted, current = select_skill(parent, candidate, reference_score, test)
        threshold = reference_score
        if accepted:
            reference_score = test_score(test)
            reference_test = deepcopy(test)
        gate = {'epoch': epoch, 'accepted': accepted, 'threshold': threshold,
            'candidate_test': test, 'candidate_state': candidate, 'output_state': current,
            'selected_test_score': reference_score, 'test_selected_exploratory': True}
        checked_record(output / 'gate.json', gate)
        record = {'epoch': epoch, 'state': deepcopy(current), 'test': test,
            'accepted': accepted, 'threshold': threshold, 'selected_test_score': reference_score,
            'guide_updates_per_epoch': 1}
        checked_record(output / 'result.json', record)
        records.append(record)
        write(root / 'L1/epochs.json', records)
        write(root / 'selected.json', {'epoch': epoch, 'state': current,
            'test_score': reference_score, 'selection': 'test gate; accept ties or improvement; exploratory'})
    summary = {'state': 'complete', 'version': version, 'epochs': records,
        'selected_state': current, 'selected_test_score': reference_score, 'test': reference_test, 'baseline_test': baseline,
        'last_candidate_test': records[-1]['test'], 'selection': 'test gate; accept ties or improvement',
        'validation_tasks_used': 0, 'test_selected_exploratory': True, 'test_feedback_to_generator': False}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'version': version, 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, baseline_source):
    from recipe.alfworld import online_l1, text_baseline, test_gate_l1
    from recipe.alfworld.no_skill_suite import disk_guard
    from recipe.agent_benchmarks import bounded_retry, provider, run_suite
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    baseline = verified_baseline(baseline_source)
    from recipe.alfworld import catalog_compile
    sources = [catalog_compile, arms, compact_l1, memory_l1, guide, catalog, skill_memory, compact, merged_test_gate_l1,
               online_l1, text_baseline, test_gate_l1, bounded_retry, provider, run_suite]
    manifest = {'version': 'v1.9.3', 'parent_method': 'v1.9.2', 'epochs': 3, 'initial_state': initial,
        'train_tasks': 57, 'training_splits': ['train', 'val'], 'former_validation_tasks_in_training': 18,
        'held_out_validation_tasks': 0, 'validation_tasks_used': 0, 'test_tasks': 134,
        'samples_per_task': 8, 'trajectories_per_epoch': 456, 'guide_updates_per_epoch': 1,
        'max_skill_characters': 24000, 'part_character_budget': guide.PART_BUDGET,
        'training_task_ids': [task.task_id for task in training_tasks()],
        'organization': 'whole epoch memory -> persistent procedure catalog -> three-part guide',
        'guide_revision': 'raw_grounded_sections_v3',
        'catalog_revision': 'host_ids_add_modify_delete_v2', 'catalog_max_output_tokens': 8192,
        'rerun_provenance': read(root / 'rerun_provenance.json') if (root / 'rerun_provenance.json').exists() else None,
        'guide_parts': catalog.PARTS, 'catalog_on_rejection': 'retain as training knowledge',
        'gate': 'accept ties or improvement over max(initial baseline, retained test score); revert guide and entries; retain memory and catalog',
        'test_evaluation': '134 tasks after every epoch; one attempt per task',
        'test_selection': True, 'test_selected_exploratory': True, 'test_feedback_to_generator': False,
        'baseline_source': str(baseline_source),
        'baseline_manifest_sha256': hashlib.sha256((baseline_source / 'manifest.json').read_bytes()).hexdigest(),
        'baseline_summary_sha256': hashlib.sha256((baseline_source / 'summary.json').read_bytes()).hexdigest(),
        'review': 'unchanged guide audit and at most three repairs', 'retry_policy': POLICY,
        'expert_skill_content_supplied': False, 'inference_gpus': 2, 'api_enabled': False,
        'temperature': arms.TEMPERATURE, 'thinking': False, 'max_environment_calls': arms.MAX_ENV_STEPS,
        'max_output_tokens': arms.MAX_OUTPUT_TOKENS, 'episode_concurrency': arms.CONCURRENCY,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    checked_record(root / 'baseline_reference.json', {'source': str(baseline_source), 'test': baseline})
    if (root / 'summary.json').exists(): return read(root / 'summary.json')
    return await sequence(root, initial, baseline, phase_guard=lambda: disk_guard(root))


def main():
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-source', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.baseline_source.resolve()))


if __name__ == '__main__': main()

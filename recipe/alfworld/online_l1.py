"""Per-task L1 updates with an epoch-level gate on the released validation split."""

from copy import deepcopy
import hashlib
from pathlib import Path
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.alfworld import arms, memory_l1, text_baseline
from recipe.alfworld.extended import preserved_layers
from recipe.alfworld.l1_versions import canonical
from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.bounded_retry import POLICY, ModelAttemptsExhausted, skip_update
from recipe.math_evolution.dual_backend import DualBackend


def checked_record(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'Online L1 lineage or protocol changed: {path}')
    write(path, value)


def phase_status(root, stage, **fields):
    write(root / 'status.json', {'state': 'running', 'stage': stage, **fields, 'time': time.time()})


def validation_score(summary):
    if summary.get('errors') or summary.get('total') != 18 or summary.get('tasks') != 18:
        raise ValueError('Validation gate requires all 18 released validation tasks without infrastructure errors')
    if summary.get('samples_per_task') != 1 or type(summary.get('passed')) is not int or not 0 <= summary['passed'] <= 18:
        raise ValueError('Validation gate requires one attempt per task and a valid passed count')
    return summary['passed']


def gate_skill(previous, candidate, reference, validation):
    accepted = validation_score(validation) >= validation_score(reference)
    selected = deepcopy(candidate)
    if not accepted:
        selected['skills'] = previous['skills']
        selected['skill_entries'] = deepcopy(previous['skill_entries'])
    preserved_layers('L1', previous, selected)
    return accepted, selected


async def sequence(root, initial, epochs, module=memory_l1, phase_guard=None):
    tasks = load_benchmark_tasks('train')
    if len(tasks) != 39 or len({task.task_id for task in tasks}) != 39:
        raise ValueError('Online L1 requires exactly the released 39 training tasks')
    current = deepcopy(initial)
    records = []
    if phase_guard:
        await phase_guard()
    await DualBackend(root, tool_calling=True).ensure(current['adapter'])
    phase_status(root, 'initial_validation')
    reference = await arms.sample(root / 'initial_validation', 'val', current, 1)
    validation_score(reference)
    for epoch in range(1, epochs + 1):
        output = root / 'L1' / f'epoch{epoch:02d}'
        parent = deepcopy(current)
        checked_record(output / 'input.json', {'epoch': epoch, 'input_state': parent,
            'task_ids': [task.task_id for task in tasks], 'reference_validation': reference})
        for index, task in enumerate(tasks, 1):
            step = output / f'task{index:02d}'
            descriptor = {'epoch': epoch, 'task_index': index, 'task_id': task.task_id,
                          'input_state': current, 'samples_per_task': 8}
            checked_record(step / 'input.json', descriptor)
            update = step / 'update.json'
            if not update.exists():
                if phase_guard:
                    await phase_guard()
                phase_status(root, 'train_roll', epoch=epoch, task_index=index, task_id=task.task_id)
                await arms.sample(step / 'train', 'train', current, 8, task_ids=[task.task_id])
                arms.validate_training_actions(step / 'train')
                phase_status(root, 'reflect_and_update', epoch=epoch, task_index=index, task_id=task.task_id)
                model = module.reflector(base_url='http://127.0.0.1:18092/v1', model=arms.API_MODEL,
                    api_key='EMPTY', temperature=arms.TEMPERATURE, max_tokens=arms.MAX_OUTPUT_TOKENS, timeout=1200)
                model.allow_no_op = False
                model.max_evolution_attempts = POLICY['max_attempts']
                metadata = {}
                try:
                    insights = await module.analyses(model, step / 'train', step / 'analyses', task_ids=[task.task_id])
                    if len(insights) != 1 or insights[0]['task_id'] != task.task_id:
                        raise ValueError('Per-task reflection must contain only the current training task')
                    if insights[0].get('_reflection_failure'):
                        raise ModelAttemptsExhausted(insights[0]['_reflection_failure'])
                    insights = [{**row, 'source_phase': str((step / 'train').resolve()),
                                 'training_epoch': epoch, 'task_index': index} for row in insights]
                    candidate = await module.evolve('L1', model, insights, step, current=current, experience_epoch=epoch)
                except ModelAttemptsExhausted as error:
                    candidate, metadata = skip_update(current, step, error)
                preserved_layers('L1', current, candidate)
                write(update, {**descriptor, 'output_state': candidate, 'train_only': True, **metadata})
            saved = read(update)
            if any(saved.get(key) != value for key, value in descriptor.items()) or not saved.get('train_only'):
                raise ValueError('Saved per-task update has a different parent or training provenance')
            preserved_layers('L1', current, saved['output_state'])
            current = saved['output_state']
        if phase_guard:
            await phase_guard()
        phase_status(root, 'validation', epoch=epoch)
        validation = await arms.sample(output / 'validation', 'val', current, 1)
        accepted, selected = gate_skill(parent, current, reference, validation)
        decision = {'epoch': epoch, 'accepted': accepted, 'reference_validation': reference,
            'candidate_validation': validation, 'candidate_state': current, 'output_state': selected,
            'criterion': 'accept equal or higher passed count on 18 validation tasks',
            'training_memory': 'retained even when skill and entries roll back'}
        checked_record(output / 'gate.json', decision)
        if accepted:
            reference = validation
        current = selected
        records.append(decision)
        write(root / 'L1/epochs.json', records)
        write(root / 'selected.json', {'epoch': epoch, 'state': current, 'validation': reference,
                                      'selection': 'validation gate; held-out test never used for selection'})
    if phase_guard:
        await phase_guard()
    phase_status(root, 'final_test', epochs=epochs)
    test = await arms.sample(root / 'final_test', 'test', current, 1)
    summary = {'state': 'complete', 'epochs': records, 'selected_state': current,
               'validation': reference, 'test': test}
    write(root / 'summary.json', summary)
    write(root / 'status.json', {'state': 'complete', 'epochs': epochs, 'time': time.time()})
    return summary


async def run(root, version='v1', wait_for=None, epochs=3):
    import asyncio
    from benchmarks.alfworld import task as task_module
    from recipe.alfworld import compact_l1, compact_document_l1
    from recipe.alfworld.no_skill_suite import disk_guard
    from layerevo.evolution import skill_documents, skill_memory, skill_reflection_compact
    from recipe.agent_benchmarks import bounded_retry, run_suite
    version = canonical(version)
    module = {'v1': compact_l1, 'v1.2': compact_document_l1}[version]
    sources = [module, compact_l1, memory_l1, arms, text_baseline, task_module, skill_memory, skill_reflection_compact,
        bounded_retry, run_suite]
    if version == 'v1.2':
        sources.append(skill_documents)
    initial = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    manifest = {'version': version, 'revision': 'per-task-compact-reflection-v2', 'epochs': epochs,
        'wait_for': str(wait_for) if wait_for else None, 'initial_state': initial,
        'train_tasks': 39, 'validation_tasks': 18, 'test_tasks': 134,
        'samples_per_task': 8, 'updates_per_epoch': 39, 'on_policy': True,
        'sampling': 'one task at a time, eight independent concurrent trajectories, then reflect and update',
        'initial_train_reuse': False, 'validation_gate': 'reject strictly lower, accept equal or higher',
        'gate_reference': 'most recently accepted skill validation score; initial skill evaluated first',
        'rejected_epoch': 'restore skill and entries; retain accumulated training experience',
        'test_selection': False, 'test_evaluation': 'final selected skill only',
        'gpus': 2, 'temperature': arms.TEMPERATURE, 'max_environment_calls': arms.MAX_ENV_STEPS,
        'max_output_tokens': arms.MAX_OUTPUT_TOKENS, 'thinking': False,
        'intermediate_documents': version == 'v1.2',
        'allowed_skill_actions': ['add', 'modify', 'delete'],
        'reflection_fields': ['applicability', 'successful_procedure', 'failure_lessons'],
        'all_failure_procedure': None,
        'retry_policy': POLICY,
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in sources}}
    checked_record(root / 'manifest.json', manifest)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    while wait_for is not None and (not (wait_for / 'summary.json').exists()
            or read(wait_for / 'summary.json').get('state') != 'complete'):
        write(root / 'status.json', {'state': 'waiting_for_predecessor', 'version': version,
                                    'predecessor': str(wait_for), 'time': time.time()})
        await asyncio.sleep(15)
    return await sequence(root, initial, epochs, module=module, phase_guard=lambda: disk_guard(root))

"""Small real-model check of downstream code generation and v1.7 skill editing."""

import argparse
import asyncio
from collections import defaultdict
from pathlib import Path
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from layerevo.evolution.environment_harness import save, validate_candidate
from layerevo.evolution.interface_alignment import to_candidate
from layerevo.evolution.managed_harness import INTERFACE_PROMPT as PROMPT
from recipe.alfworld import arms, compact_l1
from recipe.alfworld.test_gate_l1 import select_skill
from recipe.agent_benchmarks.run_suite import ask
from recipe.environment_harness.runtime import trial, model_designer
from recipe.environment_harness.skill_transfer import export_evidence
from recipe.environment_harness.two_stage import Experiment, RAW, read, compact


async def check(root, source):
    groups = defaultdict(list)
    allowed = {task.task_id: task for task in load_benchmark_tasks('train')}
    for path in source.glob('*.json'):
        if path.name.endswith('.attempt_errors.json'): continue
        row = read(path)
        if row.get('task_id') in allowed and not row.get('error'):
            groups[row['task_id']].append(row)
    task_id = next(key for key, rows in groups.items() if len(rows) == 8)
    task, rows = allowed[task_id], sorted(groups[task_id], key=lambda row: row['sample'])
    def status(phase, **kwargs):
        save(root / 'status.json', {'phase': phase, 'time': time.time(), **kwargs})
    status('v17_reflection', task_id=task_id)
    export_evidence(rows, [task], root / 'train')
    model = compact_l1.reflector(base_url='http://127.0.0.1:18093/v1', model='qwen3.5-4b',
        api_key='EMPTY', temperature=1., max_tokens=4096, timeout=300)
    model.allow_no_op = False
    model.max_evolution_attempts = 5
    model.max_skill_characters = 24000
    model.reflection_system_prompt += '\nFor this small smoke test, keep outputs concise and propose only one skill edit per plan.'
    insights = await compact_l1.analyses(model, root / 'train', root / 'analyses', task_ids=[task_id])
    if any(row.get('_reflection_failure') for row in insights):
        raise RuntimeError('Real v1.7 reflection exhausted attempts')
    state = {**arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    status('v17_memory_organization_and_edit')
    update = root / 'skill_update.json'
    if update.exists():
        candidate = read(update)
    else:
        candidate = await compact_l1.evolve('L1', model, insights, root / 'memory_edit',
            current=state, experience_epoch=1)
        save(update, candidate)
    if not candidate['skills'].strip():
        raise ValueError('Skill generation returned empty content')
    status('skill_native_execution')
    spec = {'benchmark': 'alfworld', 'task_id': task_id, 'max_actor_steps': 1,
        'mode': 'environment_optimization', 'skill': candidate['skills'],
        'policy': {'base_url': 'http://127.0.0.1:18093/v1', 'model': 'qwen3.5-4b'}}
    native = read(root / 'skill_native_probe.json') if (root / 'skill_native_probe.json').exists() else await asyncio.to_thread(trial, RAW, spec, 300)
    save(root / 'skill_native_probe.json', native)
    # Test gate branches are unit logic, not fabricated benchmark measurements.
    shape = {'state': 'complete', 'errors': 0, 'total': 134, 'tasks': 134, 'samples_per_task': 1}
    accept, _ = select_skill(state, candidate, 34, {**shape, 'passed': 34})
    reject, reverted = select_skill(state, candidate, 34, {**shape, 'passed': 33})
    assert accept and not reject and reverted['skills'] == ''
    status('envharness_code_generation')
    model._ask_json = model._ask_json_once
    model.max_tokens = 4096
    def validate_env(value):
        validate_candidate(value)
        if value['in_env_actions']: raise ValueError('Rules only for this smoke test')
    envpath = root / 'envharness_generation.json'
    if envpath.exists(): env = read(envpath)
    else:
        from layerevo.evolution.environment_harness import PROMPT as ENV_PROMPT
        env = await ask(model, ENV_PROMPT + '\nUse a small reusable observation-formatting change; keep native text and data. '
            'in_env_actions must be []. Public keys: observation, task, steps, admissible_commands.\n' +
            __import__('json').dumps({'baseline_traces':[compact(rows[0])]}), envpath, validate_env)
        # ask stores the transport envelope; this small artifact is the executable candidate.
        save(root / 'envharness_candidate.json', env)
    if 'payload' in env: env = env['payload']
    probe_spec = {'benchmark': 'alfworld', 'task_id': task_id, 'max_actor_steps': 2,
        'mode': 'environment_optimization', 'actions': [
            {'name':'do','kwargs':{'text':'look'}}, {'name':'do','kwargs':{'text':'inventory'}}]}
    env_probe = read(root / 'envharness_native_probe.json') if (root / 'envharness_native_probe.json').exists() else await asyncio.to_thread(trial, env, probe_spec, 120)
    save(root / 'envharness_native_probe.json', env_probe)
    status('align_analysis')
    from recipe.environment_harness.align import Alignment
    align = Alignment(root / 'align', 'http://127.0.0.1:18093/v1', concurrency=1)
    align.train = [task]
    findings = await asyncio.to_thread(align.analyze, rows, root / 'align/analysis')
    if findings[0].get('skipped'): raise RuntimeError('ALIGN analyzer exhausted attempts')
    status('align_interface_generation')
    def validate_align(value):
        executable = to_candidate(value)
        try:
            probe = trial(executable, {**probe_spec, 'mode': 'interface_alignment'}, 120)
        except (RuntimeError, TimeoutError) as error:
            raise ValueError('Generated code failed the real environment probe: ' + str(error)) from error
        save(root / 'align/native_probe.json', probe)
    previous_path = root / 'align/python_interface_generation.json'
    previous = read(previous_path).get('payload') if previous_path.exists() else None
    instruction = PROMPT + '\nMake one concise general interface improvement based on:\n' + __import__('json').dumps(findings)
    if previous:
        instruction += ('\nRepair this interface. Runtime probe found TypeError: object of type int has no len(). '
            'context["steps"] is an INTEGER native step counter, not a list; use it directly. '
            'Only use the documented public keys. Return the complete corrected Python functions.\n'
            + __import__('json').dumps(previous))
    from types import SimpleNamespace
    from recipe.environment_harness.runtime import generate_interface
    source_model = SimpleNamespace(max_evolution_attempts=5,
        _ask_json_once=lambda prompt: generate_interface(align.model, prompt))
    interface = await ask(source_model, instruction, previous_path, validate_align)
    aligned_probe = read(root / 'align/native_probe.json')
    save(root / 'align/native_probe.json', aligned_probe)
    receipt = {'state':'complete','formal_experiment':False,'task_id':task_id,'source_samples':8,
        'real_v17_reflection':True,'real_memory_organization_and_skill_edit':True,
        'skill_characters':len(candidate['skills']),'skill_native_actor_steps':len(native['steps']),
        'envharness_generated_code_native_steps':env_probe['native_steps'],
        'align_real_analyzer':True,'align_generated_interface_native_steps':aligned_probe['native_steps'],
        'test_gate_branches_unit_checked':True,'full_134_test_not_run':True}
    save(root / 'receipt.json', receipt)
    status('complete')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    asyncio.run(check(args.output,args.source))


if __name__=='__main__': main()

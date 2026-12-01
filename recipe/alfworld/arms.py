"""Independent one-epoch L1, L2 and GRPO arms under the strict text protocol."""

import argparse
import asyncio
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time

from benchmarks.alfworld.task import load_benchmark_tasks
from recipe.alfworld.reflector import StructuredReflector as ModelSelfReflector
from recipe.agent_benchmarks.officeqa_l1_rules import validate_plan, validate_review
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.agent_benchmarks.provider import MODEL, tokenizer
from recipe.agent_benchmarks.officeqa_combination_l3 import command
from recipe.alfworld.text_baseline import evaluate, system_prompt, INITIAL_SKILL
from recipe.alfworld.reproduce import jobs as baseline_jobs, validate_training_actions
from recipe.alfworld.protocol import (
    API_MODEL, ARMS, CONCURRENCY, MAX_ENV_STEPS, MAX_OUTPUT_TOKENS, SAMPLES_PER_TASK,
    OBSERVATION_TEMPLATE, PROTOCOL_VERSION, SEED, TEMPERATURE, TEST_TASKS, THINKING, TRAIN_TASKS,
)
from recipe.math_evolution.dual_backend import DualBackend, REPO, REMOTE

RAW = {'skills': '', 'workflow': {}, 'adapter': None}


async def sample(root, split, state, samples, task_ids=None):
    available = [t.task_id for t in load_benchmark_tasks(split)]
    if task_ids is not None and (not task_ids or len(set(task_ids)) != len(task_ids) or set(task_ids) - set(available)):
        raise ValueError('Sampling task IDs must belong to the requested split')
    descriptor = {'split': split, 'policy': state, 'samples_per_task': samples,
        'max_environment_calls': MAX_ENV_STEPS, 'max_output_tokens': MAX_OUTPUT_TOKENS, 'concurrency': CONCURRENCY,
        'seed': SEED, 'temperature': TEMPERATURE, 'thinking': THINKING,
        'base_prompt': system_prompt(include_initial_skill=not state.get('omit_initial_skill', False)), 'task_ids': list(task_ids) if task_ids is not None else available}
    if (root / 'arm_protocol.json').exists() and read(root / 'arm_protocol.json') != descriptor:
        raise ValueError('Cannot mix changed ALFWorld policies or protocols')
    if (root / 'summary.json').exists() and not (root / 'arm_protocol.json').exists():
        raise ValueError('Existing ALFWorld results have no protocol; use a new output root')
    write(root / 'arm_protocol.json', descriptor)
    if not (root / 'summary.json').exists():
        options = {'task_ids': task_ids} if task_ids is not None else {}
        await evaluate(root, concurrency=CONCURRENCY, shared=True, split=split, samples_per_task=samples,
                       max_output_tokens=MAX_OUTPUT_TOKENS, seed=SEED, state=state, **options)
    summary = read(root / 'summary.json')
    if summary['errors']:
        raise RuntimeError('ALFWorld phase contains infrastructure errors; never silently resample an episode')
    return summary


def training_evidence(root, task_ids=None):
    allowed = {task.task_id for task in load_benchmark_tasks('train')}
    if task_ids is not None:
        if not task_ids or len(set(task_ids)) != len(task_ids) or set(task_ids) - allowed:
            raise ValueError('Reflection task IDs must belong to the train split')
        allowed = set(task_ids)
    groups = defaultdict(list)
    for path in sorted(root.glob('tasks/*/sample*/result.json')):
        row = read(path)
        if row['split'] != 'train' or row['task_id'] not in allowed or row['error']:
            raise ValueError('Evolution evidence must be complete clean train trajectories only')
        attempt = read(path.parent / 'attempt.json')
        groups[row['task_id']].append({'sample': row['sample_index'], 'passed': row['passed'],
            'steps': [{'action': s['action'], 'observation': s.get('observation', '')} for s in attempt['actions']]})
        management_file = path.parent / 'management.jsonl'
        if management_file.exists():
            groups[row['task_id']][-1]['management'] = [json.loads(line) for line in management_file.read_text().splitlines()]
    if set(groups) != allowed or any(sorted(r['sample'] for r in group) != list(range(1, SAMPLES_PER_TASK + 1)) for group in groups.values()):
        raise ValueError('Require exactly eight independent samples for each of39 train tasks')
    return groups


async def analyses(reflector, phase, output):
    groups = training_evidence(phase)
    semaphore = asyncio.Semaphore(8)
    def validate(value):
        if set(value) != {'diagnosis', 'reusable_rules'} or not isinstance(value['diagnosis'], str):
            raise ValueError('Return diagnosis and a reusable_rules list')
        if not isinstance(value['reusable_rules'], list) or any(not isinstance(x, str) for x in value['reusable_rules']):
            raise ValueError('reusable_rules must contain strings')
    async def one(task_id, records):
        # Keep every sampled action and its feedback; bound only the analysis view.
        limit = 240
        while True:
            evidence = [{**row, **({'management': [{**note, 'note': note['note'][:limit * 2]} for note in row['management']]} if 'management' in row else {}), 'steps': [{'action': s['action'][:limit], 'observation': s['observation'][:limit]}
                for s in row['steps']]} for row in records]
            prompt = ('Analyze all eight independent TRAIN trajectories for one ALFWorld task. '
                'Separate action syntax, state/precondition, search, memory and planning failures. '
                'Use native observations only. Derive general lessons, not a task-specific solution, '
                'object coordinates, exact numbered entities or an expert plan. Return '
                '{"diagnosis":"concise causal analysis","reusable_rules":["general lesson"]}.\n'
                + json.dumps(evidence, ensure_ascii=False))
            if len(tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Train analysis cannot fit context without dropping steps')
        async with semaphore:
            value = await ask(reflector, prompt, output / f'{task_id.replace(":", "_")}.json', validate)
        return {'task_id': task_id, **value}
    return await asyncio.gather(*(one(key, rows) for key, rows in groups.items()))


def apply_rules(plan, payload, original=None):
    original = original or []
    validate_plan(plan, original)
    required = {a['rule_id'] for a in plan['actions'] if a['action'] in {'add', 'modify'}}
    if set(payload) != {'edits'} or not isinstance(payload['edits'], list):
        raise ValueError('Return edits only')
    edits = {}
    for edit in payload['edits']:
        if set(edit) != {'rule_id', 'text'} or edit['rule_id'] in edits:
            raise ValueError('Duplicate or malformed rule edit')
        if not isinstance(edit['text'], str) or not 20 <= len(edit['text']) <= 2000:
            raise ValueError('Each reusable rule must contain20..2000 characters')
        if re.search(r'alfworld:|trial_T|game\.tw-pddl|\b(?:cabinet|drawer|fridge|mug|desk)\s+\d+', edit['text'], re.I):
            raise ValueError('Do not memorize task identities, paths or numbered entity locations')
        edits[edit['rule_id']] = edit['text']
    if set(edits) != required:
        raise ValueError('Rule text must match the planned add/modify actions; no_op has no edit')
    if len(set(edits.values())) != len(edits) or sum(len(t) for t in edits.values()) > 12000:
        raise ValueError('Duplicate or oversized rule set')
    actions = {a['rule_id']: a['action'] for a in plan['actions']}
    result = [{'id': r['id'], 'text': edits.get(r['id'], r['text'])}
              for r in original if actions.get(r['id']) != 'delete']
    next_id = max((int(r['id'][1:]) for r in original), default=0) + 1
    for action in plan['actions']:
        if action['action'] == 'add':
            result.append({'id': f'r{next_id:03d}', 'text': edits[action['rule_id']]})
            next_id += 1
    if len({r['text'].strip().casefold() for r in result}) != len(result) or sum(len(r['text']) for r in result) > 12000:
        raise ValueError('Duplicate or oversized resulting rule set')
    return result


async def evolve(layer, reflector, insights, output, current=None, rules=None):
    current = RAW if current is None else current
    if rules is None:
        rules = [{'id': f'r{i:03d}', 'text': text.removeprefix('- ').strip()}
                 for i, text in enumerate(current['skills'].splitlines(), 1) if text.strip()]
    contract = system_prompt(include_initial_skill=not current.get('omit_initial_skill', False)) + '\nFixed workflow: ' + json.dumps(current['workflow'])
    if layer == 'L2':
        contract += '\nFixed rules: ' + current['skills']
    evidence_budget = max(2000, 21000 - len(tokenizer().encode(contract + json.dumps(rules))) - 1000)
    limit = 400
    while True:
        evidence = [{**r, 'diagnosis': r['diagnosis'][:limit * 2],
            'reusable_rules': [s[:limit] for s in r['reusable_rules'][:3]]} for r in insights]
        if len(tokenizer().encode(json.dumps(evidence, ensure_ascii=False))) <= evidence_budget:
            break
        limit //= 2
        if limit < 24:
            raise ValueError('Cannot fit all train analyses in the synthesis context')
    if layer == 'L2':
        def validate(value):
            if set(value) != {'layer', 'workflow', 'rationale'} or value['layer'] != 'L2':
                raise ValueError('Return layer L2, workflow, rationale only')
            if set(value['workflow']) != {'history_turns'} or type(value['workflow']['history_turns']) is not int:
                raise ValueError('Only history_turns is executable under the strict protocol')
            if value['workflow']['history_turns'] not in [0, 4, 8, 16, 32, 64]:
                raise ValueError('history_turns must be0,4,8,16,32,64')
        prompt = ('Update ONLY L2 context retention for one ALFWorld epoch. Return '
            '{"layer":"L2","workflow":{"history_turns":16},"rationale":"train evidence"}. '
            '0 preserves all complete interactions that fit context; other values retain the latest '
            'N complete action/observation groups. Initial task and system always remain. '
            'No early loop stopping, retry, extra tools, expert plan, skills or weight changes. '
            'Each trajectory must still get up to50 native calls. Preserve current settings '
            'if no change is justified. No test data are supplied.\n' + contract + '\nCurrent workflow: ' + json.dumps(current['workflow']) + '\n' + json.dumps(evidence, ensure_ascii=False))
        choice = await ask(reflector, prompt, output / 'proposal.json', validate)
        return {**current, 'workflow': choice['workflow']}
    correction = []
    for attempt in range(1, 9):
        folder = output / f'edit_attempt{attempt:02d}'
        prompt = ('Perform one L1 update of the CURRENT rule set using TRAIN evidence only. '
            'FIRST plan actions, then separate materialization follows. Return '
            '{"actions":[{"action":"add|modify|delete|no_op","rule_id":"new1 for add; existing rNNN for modify/delete/no_op; * for full no_op",'
            '"reason":"train-supported reason"}],"rationale":"reason"}. Keep useful existing rules unchanged, '
            'modify or delete incorrect rules; no_op is allowed. No contradictory rules, '
            'memorized numbered entities or task-specific expert solutions. Respect the base protocol:\n'
            + contract + '\nCurrent rules: ' + json.dumps(rules) + '\nTrain analyses:\n' + json.dumps(evidence, ensure_ascii=False)
            + '\nPrevious conflicts:\n' + json.dumps(correction))
        if len(tokenizer().encode(prompt)) > 23500:
            raise ValueError('Rule synthesis exceeds reserved context')
        plan = await ask(reflector, prompt, folder / 'plan.json', lambda value: validate_plan(value, rules))
        if all(a['action'] == 'no_op' for a in plan['actions']):
            edits = {'edits': []}
        else:
            edits = await ask(reflector, 'Implement ONLY planned add/modify operations. Return '
                '{"edits":[{"rule_id":"new1","text":"general reusable rule"}]}. '
                'No task-specific plan or numbered entities.\n' + json.dumps({'plan': plan, 'current_rules': rules, 'base_protocol': contract}),
                folder / 'edits.json', lambda value: apply_rules(plan, value, rules))
        candidate = apply_rules(plan, edits, rules)
        review = await ask(reflector, 'Audit all candidate rules for mutual contradictions, action-syntax '
            'errors or conflicts with the fixed base protocol. Return {"consistent":true,"conflicts":[]} '
            'or {"consistent":false,"conflicts":[{"rule_ids":["r001"],"reason":"conflict"}]}. '
            'Do not judge test performance.\n' + json.dumps({'rules': candidate, 'base_protocol': contract}),
            folder / 'review.json', lambda value: validate_review(value, candidate))
        if review['consistent']:
            write(output / 'rule_update.json', {'plan': plan, 'edits': edits, 'rules': candidate, 'review': review})
            return {**current, 'skills': current['skills'] if all(a['action'] == 'no_op' for a in plan['actions']) else '\n'.join(f"- {r['text']}" for r in candidate)}
        correction = review['conflicts']
    raise RuntimeError('No consistent L1 update; no policy applied')


async def rl(root, baseline, output=None, initial_adapter=None, omit_initial_skill=False, fixed_state=None):
    output = root / 'L3_RL' if output is None else output
    fixed_experiment = fixed_state is not None
    fixed_state = fixed_state or {**RAW, **({'omit_initial_skill': True} if omit_initial_skill else {})}
    omit_initial_skill = fixed_state.get('omit_initial_skill', omit_initial_skill)
    workflow = fixed_state['workflow']
    if set(workflow) - {'history_turns'}:
        raise ValueError('Fixed RL currently supports the legacy history L2 only')
    from recipe.alfworld.grpo_adapter import runtime_prompt
    env_config = {'terminal_decision_only': fixed_experiment, 'omit_initial_skill': omit_initial_skill, 'fixed_skills': fixed_state['skills'], 'fixed_workflow': workflow}
    train = output / 'train'
    if (output / 'test/summary.json').exists() and (train / 'result.json').exists():
        adapter = read(train / 'result.json')['adapter']
        return await sample(output / 'test', 'test', {**fixed_state, 'adapter': adapter}, 1)
    if not (train / 'result.json').exists():
        catalog = []
        rows = []
        for task in load_benchmark_tasks('train'):
            obs = read(baseline / 'baseline_train/tasks' / task.task_id.replace(':', '_') / 'sample01/initial_observation.json')['observation']
            catalog.append({'task_id': task.task_id, 'game_file': task.game_file, 'observation': obs})
            rows.append({'task_id': task.task_id, 'prompt': [{'role': 'system', 'content': runtime_prompt(env_config)},
                                                          {'role': 'user', 'content': obs}]})
        write(train / 'catalog.json', catalog)
        data = train / 'train.jsonl'
        data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
        config = {'adapter_module': 'recipe.alfworld.grpo_adapter', 'base_model': MODEL,
            'initial_adapter': initial_adapter, 'world_size': 2, 'train_batch_size': 1, 'train': str(data),
            'environment_config': {**env_config, 'catalog_path': str(train / 'catalog.json'), 'sampling': {
                'temperature': TEMPERATURE, 'top_p': 1., 'top_k': 40, 'presence_penalty': 2.}},
            'max_context': 32768, 'max_action_tokens': MAX_OUTPUT_TOKENS, 'max_rounds': MAX_ENV_STEPS,
            'max_response_length': 24576, 'max_prompt_length': 4096, 'total_training_steps': TRAIN_TASKS,
            'learning_rate': 1e-6, 'beta': .02, 'lora_target_modules': 'all-linear',
            'seed': SEED, 'ray_address': '219.223.187.24:6392', 'save_freq': 5,
            'project_name': 'layerevo_alfworld_grpo', 'reward_mode': 'native_success'}
        if fixed_experiment:
            config['max_prompt_length'] = 28160
            config['max_response_length'] = 4096
            config['objective'] = 'terminal decision only with exact bounded actor history'
        write(train / 'config.json', config)
        for folder in ['recipe/alfworld', 'recipe/agent_benchmarks', 'benchmarks/alfworld', 'data/alfworld']:
            await command(['rsync', '-az', '--exclude=__pycache__', str(REPO / folder) + '/', f'{REMOTE}:{REPO / folder}/'])
        await DualBackend(root, tool_calling=True).stop()
        write(root / 'status.json', {'state': 'running', 'arm': 'L3_RL', 'stage': 'train', 'time': time.time()})
        await command(['bash', str(REPO / 'recipe/verl/run_dual_job.sh'), str(train)], train / 'train.log')
        adapter = None if (train / 'no_update.json').exists() else read(train / 'final_export/export.json')['adapter']
        write(train / 'result.json', {'adapter': adapter, 'updated': bool(adapter), 'epochs': 1,
            'training_tasks': TRAIN_TASKS, 'generations_per_task': SAMPLES_PER_TASK, 'training_steps': TRAIN_TASKS, 'world_size': 2})
    adapter = read(train / 'result.json')['adapter']
    await DualBackend(root, tool_calling=True).ensure(adapter)
    write(root / 'status.json', {'state': 'running', 'arm': 'L3_RL', 'stage': 'test', 'time': time.time()})
    return await sample(output / 'test', 'test', {**fixed_state, 'adapter': adapter}, 1)


async def run(root, baseline):
    manifest = {'protocol_version': PROTOCOL_VERSION,
        'observation_template_sha256': hashlib.sha256(OBSERVATION_TEMPLATE.encode()).hexdigest(),
        'arms': list(ARMS), 'model': MODEL, 'epochs_per_evolved_arm': 1,
        'train_tasks': TRAIN_TASKS, 'samples_per_train_task': SAMPLES_PER_TASK,
        'total_train_trajectories': TRAIN_TASKS * SAMPLES_PER_TASK * len(ARMS),
        'test_tasks': TEST_TASKS, 'test_attempts_per_task': 1, 'max_env_steps': MAX_ENV_STEPS,
        'max_output_tokens': MAX_OUTPUT_TOKENS, 'temperature': TEMPERATURE, 'thinking': THINKING,
        'concurrency_limit': CONCURRENCY, 'concurrency': CONCURRENCY,
        'baseline_source': str(baseline), 'independent_raw_initialization': True, 'gpus': 2,
        'baseline_skill': 'Verbatim SkillOpt official initial skill',
        'initial_skill_sha256': hashlib.sha256(INITIAL_SKILL.read_bytes()).hexdigest(),
        'prompt_sha256': hashlib.sha256(system_prompt().encode()).hexdigest(),
        'split_sha256': hashlib.sha256(Path('benchmarks/alfworld/split.json').read_bytes()).hexdigest()}
    if (root / 'manifest.json').exists() and read(root / 'manifest.json') != manifest:
        raise ValueError('ALFWorld arm protocol changed; preserve old results and use a new output root')
    write(root / 'manifest.json', manifest)
    if (root / 'status.json').exists() and read(root / 'status.json').get('state') == 'complete':
        return
    while not (baseline / 'summary.json').exists():
        write(root / 'status.json', {'state': 'waiting_for_baseline', 'source': str(baseline), 'time': time.time()})
        await asyncio.sleep(15)
    if read(baseline / 'summary.json')['errors']:
        raise RuntimeError('Baseline has infrastructure errors; refusing a misleading comparison')
    baseline_manifest = read(baseline / 'manifest.json')
    for key in ('protocol_version', 'observation_template_sha256', 'prompt_sha256', 'initial_skill_sha256', 'split_sha256', 'max_output_tokens',
                'temperature', 'thinking', 'concurrency'):
        if baseline_manifest.get(key) != manifest.get(key):
            raise ValueError(f'Baseline and arms must use the same ALFWorld protocol: {key}')
    if baseline_manifest.get('jobs') != baseline_jobs(baseline):
        raise ValueError('Baseline must sample all39 train tasks eight times and all134 test tasks once')
    if baseline_manifest.get('api_model') != API_MODEL or baseline_manifest.get('adapter') is not None:
        raise ValueError('Baseline must use the original Qwen3.5-4B model without an adapter')
    validate_training_actions(baseline / 'baseline_train')
    results = {'baseline': read(baseline / 'baseline_test/summary.json')}
    backend = DualBackend(root, tool_calling=True)
    for layer in ['L1', 'L2']:
        output = root / layer
        if (output / 'test/summary.json').exists():
            results[layer] = read(output / 'test/summary.json')
            continue
        await backend.ensure(None)
        write(root / 'status.json', {'state': 'running', 'arm': layer, 'stage': 'train_roll', 'time': time.time()})
        await sample(output / 'train', 'train', RAW, SAMPLES_PER_TASK)
        validate_training_actions(output / 'train')
        update_file = output / 'update.json'
        if update_file.exists():
            state = read(update_file)['output_state']
        else:
            write(root / 'status.json', {'state': 'running', 'arm': layer, 'stage': 'analyze_and_update', 'time': time.time()})
            reflector = ModelSelfReflector(base_url='http://127.0.0.1:18092/v1', model=API_MODEL,
                api_key='EMPTY', temperature=TEMPERATURE, max_tokens=MAX_OUTPUT_TOKENS, timeout=1200)
            insights = await analyses(reflector, output / 'train', output / 'analyses')
            state = await evolve(layer, reflector, insights, output)
            write(update_file, {'layer': layer, 'epochs': 1, 'input_state': RAW, 'output_state': state,
                               'train_only': True, 'time': time.time()})
        if state['adapter'] is not None or (layer == 'L1' and state['workflow']) or (layer == 'L2' and state['skills']):
            raise ValueError('An independent arm changed another layer')
        write(root / 'status.json', {'state': 'running', 'arm': layer, 'stage': 'test', 'time': time.time()})
        results[layer] = await sample(output / 'test', 'test', state, 1)
        write(root / 'comparison.json', results)
    results['L3_RL'] = await rl(root, baseline)
    write(root / 'comparison.json', results)
    write(root / 'status.json', {'state': 'complete', 'results': results, 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.baseline.resolve()))


if __name__ == '__main__':
    main()

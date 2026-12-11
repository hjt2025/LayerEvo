import argparse
import asyncio
from copy import copy, deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from layerevo.evolution import skill_reflection_compact as compact
from recipe.alfworld import compact_l1, memory_l1
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted, POLICY, skip_update
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.agent_benchmarks.concurrency import limit as concurrency_limit
from recipe.agent_benchmarks import reflection_evidence
from recipe.math_evolution.dual_backend import DualBackend

REPO = Path('/home/tsinghua/LayerEvo')
BENCH = REPO / '.external/SpreadsheetBench'
MAX_CODE_GENERATION_ROUNDS = 30
MAX_OUTPUT_TOKENS = 4096
PROTOCOL = ('Solve spreadsheet manipulation tasks by generating and executing Python. '
    'Inspect the provided input workbook when necessary. Follow the public instruction, '
    'answer position and output path. Maximum 30 code-generation rounds, 4096 output tokens '
    'per round. No ground-truth access. Skills must be reusable across workbooks; '
    'do not memorize task IDs, answers, filenames or worksheet-specific constants.')


def validate_splits(splits):
    if [len(splits[s]) for s in ('train', 'val', 'test')] != [80, 40, 280]:
        raise ValueError('Require official 80/40/280 partition')
    if len(set(sum((splits[s] for s in ('train', 'val', 'test')), []))) != 400:
        raise ValueError('Split identities overlap')


def l1_contract():
    return {'interface': 'Python code execution with returned output or traceback',
        'operations': 'Inspect and modify the provided workbook using executed Python; no native glob/read/grep or answer function',
        'scope': 'Use task-provided input/output paths and answer position; no ground-truth access',
        'feedback': 'Empty stdout does not imply execution failure or missing workbook data; inspect values explicitly when needed. A traceback identifies the failed operation, not an impossible task',
        'budget': {'code_generation_rounds': MAX_CODE_GENERATION_ROUNDS,
                   'max_output_tokens': MAX_OUTPUT_TOKENS},
        'completion': 'Save the modified workbook at the requested output path, preserving unrelated cells and sheets; successful execution alone does not prove task correctness'}


async def command(args, env=None):
    process = await asyncio.create_subprocess_exec(*map(str, args), cwd=REPO, env=env)
    if await process.wait():
        raise RuntimeError('Spreadsheet benchmark subprocess failed')


async def phase(root, ids, state, samples, label, *, api_base=None, model=None):
    descriptor = {'ids': ids, 'policy': state, 'samples': samples, 'rounds': MAX_CODE_GENERATION_ROUNDS,
                  'temperature': 1., 'thinking': False}
    if api_base is not None or model is not None:
        descriptor.update(api_base=api_base, model=model)
    config = root / 'input.json'
    if config.exists() and read(config) != descriptor:
        raise ValueError('Cached phase uses different policy or tasks')
    write(config, descriptor)
    if (root / 'summary.json').exists():
        return read(root / 'summary.json')
    write(root / 'split.json', {'evolve': ids})
    strategy = root / 'skill.md'
    strategy.write_text(state['skills'])
    total_passed = 0
    for sample in range(1, samples + 1):
        tag = f'{label}-s{sample:02d}'
        saved = root / f'sample{sample:02d}.json'
        if not saved.exists():
            extra = []
            if state.get('_case_memory_file'):
                extra = ['--case-memory-file', state['_case_memory_file']]
            if state.get('_case_memory_dynamic'):
                extra += ['--case-memory-dynamic', '--case-memory-index', state['_case_memory_index'],
                          '--case-memory-index-sha256', state['_case_memory_index_sha256']]
            env = {**os.environ, 'SPLITS': str((root / 'split.json').resolve()),
                   'DATASET': 'spreadsheetbench_verified_400', 'TEST_CASES': '1',
                   'INPUT_NAME': '{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx',
                   'PROVIDER': 'openai',
                   'MAX_SERVICE_ERRORS_PCT': '0', 'RUNNER_WAIT_SECONDS': '86400',
                   'MODEL': model or ('qwen3.5-4b' if state.get('adapter') else 'qwen35-raw'),
                   'BASE_URL': api_base or 'http://127.0.0.1:18092/v1',
                   'CONCURRENCY': str(concurrency_limit('spreadsheetbench',
                        int(os.environ.get('SPREADSHEET_CONCURRENCY', '16')), maximum=48)),
                   'MAX_TOKENS': str(MAX_OUTPUT_TOKENS), 'DISABLE_THINKING': '1',
                   'CONV_ID_PREFIX': 'spreadsheetbench-deepseek'}
            if state.get('_case_memory_dynamic'):
                env['PYTHONPATH'] = str(REPO) + os.pathsep + env.get('PYTHONPATH', '')
            await command(['bash', REPO / 'scripts/run_spreadsheetbench_agent.sh', tag,
                           '--max_turn_num', str(MAX_CODE_GENERATION_ROUNDS), '--temperature', '1', '--strategy-file', strategy.resolve(), *extra], env)
            scores = read(BENCH / f'outputs/eval_react_exec_{tag}.json')
            conversations = [json.loads(line) for line in
                (BENCH / f'inference/outputs/conv_multi_react_exec_{tag}.jsonl').read_text().split('\n') if line.strip()]
            by_id = {str(row['id']): row for row in conversations}
            results = {str(row['id']): row for row in scores}
            if set(by_id) != set(ids) or set(results) != set(ids):
                raise ValueError('Missing task conversations or ground-truth scores; refuse partial evaluation')
            rows = []
            for task in ids:
                conv = by_id[task]['conversation']
                if any('Error occur when running code.' in str(x) for x in conv[2::2]):
                    raise RuntimeError('Execution service error in evidence')
                steps = [{'action': conv[i], 'observation': conv[i+1] if i+1 < len(conv) else ''}
                         for i in range(1, len(conv), 2)]
                if not 1 <= len(steps) <= MAX_CODE_GENERATION_ROUNDS:
                    raise ValueError('Invalid code-generation round count')
                rows.append({'task_id': task, 'sample': sample, 'passed': bool(results[task]['hard_restriction']),
                             'initial_observation': conv[0], 'steps': steps})
            write(saved, rows)
        rows = read(saved)
        total_passed += sum(row['passed'] for row in rows)
        write(root / 'status.json', {'state': 'running', 'completed': len(ids)*sample,
              'total': len(ids)*samples, 'passed': total_passed, 'time': time.time()})
    summary = {'state': 'complete', 'total': len(ids)*samples, 'passed': total_passed,
               'accuracy': total_passed/(len(ids)*samples), 'errors': 0}
    write(root / 'summary.json', summary)
    return summary


async def reflect(model, phase_root, ids, output, evidence_builder=None, evidence_version=None):
    groups = {task: [] for task in ids}
    for sample in range(1, 9):
        for row in read(phase_root / f'sample{sample:02d}.json'):
            groups[row['task_id']].append(row)
    semaphore = asyncio.Semaphore(8)
    policy_path = output / 'input_policy.json'
    if policy_path.exists():
        policy = read(policy_path)
    else:
        # Existing reflection records retain their original evidence protocol.
        legacy = output.exists() and any(output.glob('*.json'))
        policy = {'mode': 'prefix360-legacy' if legacy else (evidence_version or reflection_evidence.VERSION),
                  'full_character_limit': reflection_evidence.FULL_CHARACTERS,
                  'input_token_limit': reflection_evidence.INPUT_TOKENS}
        write(policy_path, policy)
    completed = 0
    failures = 0
    async def prepare(task, rows):
        nonlocal completed, failures
        async with semaphore:
            folder = output / 'evidence' / task.replace(':', '_')
            cache = folder / 'reflection_input.json'
            signature = hashlib.sha256(reflection_evidence.dump(rows).encode()).hexdigest()
            try:
                cached = read(cache) if cache.exists() else {}
                if cached.get('source_sha256') == signature and cached.get('policy') == policy:
                    prompt = cached['prompt']
                elif evidence_builder is not None and policy['mode'] == evidence_version:
                    prompt = await evidence_builder(model, rows, folder, lambda text: len(tokenizer().encode(text)))
                elif policy['mode'] in {reflection_evidence.VERSION, reflection_evidence.LEGACY_VERSION}:
                    build = (reflection_evidence.build if policy['mode'] == reflection_evidence.VERSION
                             else reflection_evidence.build_legacy)
                    prompt = await build(model, rows, folder, lambda text: len(tokenizer().encode(text)))
                else:
                    limit = 360
                    while True:
                        evidence = [{'sample': r['sample'], 'passed': r['passed'], 'steps': [
                            {'step': i, 'action': s['action'][:limit], 'observation': s['observation'][:limit]}
                            for i, s in enumerate(r['steps'], 1)]} for r in rows]
                        prompt = compact.PROMPT + '\n' + json.dumps({'initial_observation': rows[0]['initial_observation'], 'attempts': evidence})
                        if len(tokenizer().encode(prompt)) <= 23500:
                            break
                        limit //= 2
                        if limit < 24:
                            raise ValueError('Reflection context does not fit')
                write(cache, {'policy': policy, 'source_sha256': signature, 'prompt': prompt})
                result = {'task_id': task, 'rows': rows, 'prompt': prompt}
            except ModelAttemptsExhausted as error:
                result = {'task_id': task, '_reflection_failure': error.details}
            except ValueError as error:
                detail = {'path': str(output / f'{task}.json'), 'status': 'evidence_budget_failure',
                          'last_error': str(error), 'attempts': 0}
                write(folder / 'failed.json', detail)
                result = {'task_id': task, '_reflection_failure': detail}
            completed += 1
            failures += int('_reflection_failure' in result)
            write(output / 'evidence_status.json', {'stage': 'summary', 'completed': completed,
                'total': len(groups), 'failed': failures, 'time': time.time()})
            return result

    prepared = await asyncio.gather(*(prepare(task, rows) for task, rows in groups.items()))
    # Epoch-wide barrier: no reflection starts while any training task is being summarized.
    write(output / 'evidence_status.json', {'stage': 'reflection', 'completed': len(prepared),
        'total': len(groups), 'failed': failures, 'all_summaries_processed': True, 'time': time.time()})
    async def one(item):
        if '_reflection_failure' in item:
            return item
        task = item['task_id']
        async with semaphore:
            constrained = copy(model)
            constrained.response_format = compact.reflection_format(item['rows'])
            try:
                value = await ask(constrained, item['prompt'], output / f'{task}.json',
                                  lambda v: compact.validate(v, item['rows']))
                return {'task_id': task, **value}
            except ModelAttemptsExhausted as error:
                return {'task_id': task, '_reflection_failure': error.details}
    return await asyncio.gather(*(one(item) for item in prepared))


async def run(root, after, phase_runner=phase, reflection_runner=reflect,
              split_validator=validate_splits, base_protocol=PROTOCOL, tag='sb-v17-400-20261118',
              continuation=None, max_skill_characters=24000, baseline_reference=None, evolution_runner=None,
              reflection_base_url='http://127.0.0.1:18092/v1', reflection_input_tokens=None,
              reflection_concurrency=8, candidate_gate=None, retained_policy_keys=()):
    while not after.exists() or read(after).get('state') != 'complete':
        write(root / 'status.json', {'state': 'queued', 'after': str(after), 'time': time.time()})
        await asyncio.sleep(30)
    if (root / 'summary.json').exists():
        return
    if baseline_reference is None and (root / 'manifest.json').exists():
        reference = read(root / 'manifest.json').get('baseline_reference')
        if reference:
            baseline_reference = Path(reference)
    splits = read(root / 'splits.json'); split_validator(splits)
    train = splits['train'] + splits['val']
    current = {'skills': '', 'skill_entries': [], 'omit_initial_skill': True, 'workflow': {}, 'adapter': None}
    if os.environ.get('LAYEREVO_EXTERNAL_BACKEND') != '1':
        await DualBackend(root, tool_calling=True).ensure(None)
    model = compact_l1.reflector(base_url=reflection_base_url, model='qwen35-raw',
                                api_key='EMPTY', temperature=1., max_tokens=4096, timeout=1200)
    if reflection_input_tokens is not None:
        model.reflection_input_tokens = reflection_input_tokens
    model.reflection_concurrency = reflection_concurrency
    model.base_protocol = base_protocol
    model.allow_no_op = False
    model.max_evolution_attempts = POLICY['max_attempts']
    if type(max_skill_characters) is not int or max_skill_characters <= 0:
        raise ValueError('Skill character limit must be a positive integer')
    model.max_skill_characters = max_skill_characters
    limits = {'max_skill_characters': max_skill_characters}
    if (root / 'l1_limits.json').exists() and read(root / 'l1_limits.json') != limits:
        raise ValueError('Cannot resume an experiment under a different skill limit')
    write(root / 'l1_limits.json', limits)
    if continuation:
        previous = read(continuation / 'summary.json')
        if previous.get('state') != 'complete':
            raise ValueError('L1 continuation requires a completed parent')
        current = deepcopy(previous['selected_state'])
        baseline = previous['baseline']
        reference = previous['selected_test_score']
        offset = max(row['epoch'] for row in previous['epochs'])
    else:
        write(root / 'status.json', {'state': 'running', 'stage': 'baseline', 'time': time.time()})
        if baseline_reference:
            baseline = read(baseline_reference)
            if (baseline.get('state') != 'complete' or baseline.get('errors')
                    or baseline.get('total') != len(splits['test'])):
                raise ValueError('Require a complete same-protocol baseline reference')
            write(root / 'baseline_reference.json', {'source': str(baseline_reference), 'summary': baseline})
            write(root / 'baseline/summary.json', baseline)
        else:
            baseline = await phase_runner(root / 'baseline', splits['test'], current, 1, tag+'-base')
        reference = baseline['passed']
        offset = 0
    epochs = []
    for epoch in range(offset + 1, offset + 4):
        out = root / f'epoch{epoch:02d}'
        if (out / 'result.json').exists():
            saved = read(out / 'result.json'); current = saved['state']; reference = saved['selected_test_score']
            epochs.append(saved); continue
        parent = deepcopy(current)
        write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': 'train_roll', 'time': time.time()})
        await phase_runner(out / 'train', train, parent, 8, f'{tag}-e{epoch}-train')
        write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': 'reflection', 'time': time.time()})
        insights = await reflection_runner(model, out / 'train', train, out / 'analyses')
        for index, insight in enumerate(insights, 1):
            step = out / f'task{index:03d}'
            path = step / 'update.json'
            write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': 'serial_skill_update',
                                        'task_index': index, 'total': len(train), 'time': time.time()})
            if path.exists():
                current = read(path); continue
            try:
                if insight.get('_reflection_failure'):
                    raise ModelAttemptsExhausted(insight['_reflection_failure'])
                enriched = {**insight, 'source_phase': str((out / 'train').resolve()), 'training_epoch': epoch}
                evolve = evolution_runner or compact_l1.evolve
                current = await evolve('L1', model, [enriched], step, current=current, experience_epoch=epoch)
            except ModelAttemptsExhausted as error:
                current, _ = skip_update(current, step, error)
            write(path, current)
        replay = None
        if candidate_gate:
            write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': 'training_replay', 'time': time.time()})
            replay = await candidate_gate(out, parent, current, train)
        write(root / 'status.json', {'state': 'running', 'epoch': epoch, 'stage': 'test', 'time': time.time()})
        test = await phase_runner(out / 'test', splits['test'], current, 1, f'{tag}-e{epoch}-test')
        candidate = deepcopy(current); accepted = test['passed'] >= reference and (replay is None or replay['accepted'])
        if accepted:
            reference = test['passed']
        else:
            current['skills'] = parent['skills']; current['skill_entries'] = parent['skill_entries']
            for key in retained_policy_keys:
                if key in parent:
                    current[key] = deepcopy(parent[key])
                else:
                    current.pop(key, None)
        saved = {'epoch': epoch, 'test': test, 'accepted': accepted, 'candidate': candidate,
                 'state': current, 'selected_test_score': reference}
        if replay is not None:
            saved['training_replay'] = replay
        write(out / 'result.json', saved); epochs.append(saved)
        write(root / 'selected.json', saved)
        (root / 'skill.md').write_text(current['skills'])
    write(root / 'summary.json', {'state': 'complete', 'baseline': baseline, 'epochs': epochs,
          'selected_test_score': reference, 'selected_state': current, 'test_selected_exploratory': True})
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args(); root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(root, args.after.resolve(), tag=root.name))


if __name__ == '__main__':
    main()

"""Resumable baseline and three-epoch free evolution on OfficeQA and ALFWorld."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import time

from layerevo.core.model_config import ModelConfig
from layerevo.evolution.reflection import ModelSelfReflector, ReflectionTrace
from layerevo.evolution.trajectory_analysis import analyze_trajectory
from recipe.agent_benchmarks.provider import CAPTURE, MODEL, ToolProvider, tokenizer
from recipe.agent_benchmarks.training import collect_examples
from recipe.math_evolution.dual_backend import DualBackend

NAMES = ['officeqa', 'alfworld']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8', errors='replace')
    temporary.write_bytes(payload)
    temporary.replace(path)


def load_tasks(name, split):
    if name == 'officeqa':
        from benchmarks.officeqa.task import load_officeqa_questions
        return load_officeqa_questions(split)
    from benchmarks.alfworld.task import load_benchmark_tasks
    return load_benchmark_tasks(split)


def task_id(task):
    return task.uid if hasattr(task, 'uid') else task.task_id


def task_folder(output, task):
    return output / 'tasks' / task_id(task).replace(':', '_')


def runtime(name, state, output):
    skills = None
    if state['skills']:
        skills = output / 'skills'
        skills.mkdir(parents=True, exist_ok=True)
        (skills / 'SKILL.md').write_text(state['skills'])
    if name == 'officeqa':
        from benchmarks.officeqa.runtime import make_officeqa_runtime
        config = make_officeqa_runtime(logs_dir=output / 'traces', skills_dir=skills, web_tools=True)
    else:
        from benchmarks.alfworld.runtime import make_alfworld_runtime
        config = make_alfworld_runtime(str(output / 'traces'), skills_dir=skills, max_cost_usd=5.)
    if threshold := state['workflow'].get('loop_threshold'):
        for proc in config.processors:
            if proc['_target_'].endswith('.LoopDetectionProcessor'):
                proc.update(threshold=threshold, warn_threshold=min(3, threshold - 1),
                            window_size=max(12, threshold))
    return config


async def phase(root, name, split, state, output, concurrency=8, selected=None):
    tasks = load_tasks(name, split) if selected is None else selected
    output.mkdir(parents=True, exist_ok=True)
    config = runtime(name, state, output)
    protocol = read(root / 'manifest.json')
    budgets = {**protocol['budgets'], **protocol.get('benchmark_budgets', {}).get(name, {})}
    descriptor = {'name': name, 'split': split, 'ids': [task_id(t) for t in tasks], 'policy': state,
                  'runtime_sha256': hashlib.sha256(config.to_yaml().encode()).hexdigest(),
                  'generation': protocol['generation'], 'budgets': budgets}
    manifest = output / 'run_config.json'
    if manifest.exists() and read(manifest) != descriptor:
        raise ValueError(f'Cannot mix changed benchmark protocols in {output}')
    write(manifest, descriptor)
    initial = {'benchmark': name, 'phase': str(output.relative_to(root)), 'state': 'running',
               'completed': len(list(output.glob('tasks/*/result.json'))), 'total': len(tasks), 'time': time.time()}
    write(output / 'progress.json', initial)
    write(root / 'status.json', initial)
    model = ModelConfig(main=ToolProvider(history_turns=state['workflow'].get('history_turns', 0),
                                         max_tokens=protocol['generation']['max_tokens_per_call'],
                                         seed=protocol['generation'].get('seed', 6000)))
    adaptive = read(root / 'adaptive_scheduling.json') if (root / 'adaptive_scheduling.json').exists() else {}
    if adaptive.get('enabled'):
        from recipe.agent_benchmarks.adaptive_concurrency import AdaptiveConcurrency
        semaphore = AdaptiveConcurrency(output, initial=concurrency,
            minimum=adaptive.get('minimum', 16), maximum=adaptive.get('maximum', 32))
        semaphore.start()
    else:
        semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    records = {}

    async def one(task):
        folder = task_folder(output, task)
        saved = folder / 'result.json'
        if saved.exists():
            record = read(saved)
            # Transport failures never become cached benchmark failures.
            error = str(record.get('error', '')).lower()
            transport = any(word in error for word in ['connection', '503', '502', 'server disconnected',
                                                       'timed out', 'timeout', 'rate limit', 'apierror'])
            if not (record.get('exit_reason') == 'error' and transport):
                records[task_id(task)] = record
                return
            history = folder / f'transport_failure_{time.time_ns()}.json'
            saved.replace(history)
        async with semaphore:
            calls = folder / 'calls'
            if calls.exists():
                calls.replace(folder / f'calls_incomplete_{time.time_ns()}')
            token = CAPTURE.set(folder / 'calls')
            try:
                if name == 'officeqa':
                    from benchmarks.officeqa.run import run_question
                    record, _ = await run_question(task, model, config, output, max_steps=budgets['max_steps'],
                                                   token_budget=budgets['token_budget'],
                                                   episode_timeout=budgets['episode_timeout'])
                else:
                    from benchmarks.alfworld.run import run_episode
                    record, _ = await run_episode(task, model, config, output,
                                                  max_steps=budgets['max_steps'],
                                                  max_env_steps=budgets['max_env_steps'],
                                                  token_budget=budgets['token_budget'],
                                                  episode_timeout=budgets['episode_timeout'])
            finally:
                CAPTURE.reset(token)
            record['execution_budgets'] = dict(budgets)
            write(saved, record)
            error = str(record.get('error', '')).lower()
            if record.get('exit_reason') == 'error' and any(word in error for word in [
                    'connection', '503', '502', 'server disconnected', 'timed out', 'timeout', 'apierror']):
                raise RuntimeError(f'Transport failure for {task_id(task)}: {error}')
            async with lock:
                records[task_id(task)] = record
                status = {'benchmark': name, 'phase': str(output.relative_to(root)),
                          'completed': len(records), 'total': len(tasks), 'time': time.time()}
                write(output / 'progress.json', status)
                write(root / 'status.json', status)
                print('TASK', name, split, len(records), '/', len(tasks), task_id(task),
                      record['passed'], record['exit_reason'], flush=True)

    try:
        await asyncio.gather(*(one(task) for task in tasks))
    finally:
        if adaptive.get('enabled'):
            await semaphore.stop()
    ordered = [records[task_id(task)] for task in tasks]
    passed = sum(bool(record['passed']) for record in ordered)
    summary = {'benchmark': name, 'split': split, 'total': len(tasks), 'completed': len(ordered),
               'passed': passed, 'accuracy': passed / len(tasks), 'complete': True,
               'errors': sum(record['exit_reason'] == 'error' for record in ordered),
               'mean_steps': sum(record.get('env_steps', record.get('steps', 0)) for record in ordered) / len(tasks)}
    write(output / 'results.json', ordered)
    write(output / 'summary.json', summary)
    return ordered


async def ask(reflector, prompt, path, validate):
    if path.exists():
        payload = read(path)['payload']
        try:
            validate(payload)
            return payload
        except (ValueError, KeyError, TypeError):
            path.replace(path.with_name(f'{path.stem}.invalid.{time.time_ns()}.json'))
    correction = ''
    if getattr(reflector, 'max_evolution_attempts', None) is not None:
        from recipe.agent_benchmarks.bounded_retry import ask as bounded_ask
        return await bounded_ask(reflector, prompt, path, validate)
    for attempt in range(8):
        payload, raw, response = await asyncio.to_thread(reflector._ask_json, prompt + correction)
        try:
            validate(payload)
        except (ValueError, KeyError, TypeError) as error:
            correction = '\nCorrect the schema error in your prior response: ' + str(error)
            write(path.with_name(path.stem + '_retry.json'), {'attempt': attempt + 1, 'error': str(error), 'payload': payload})
            continue
        write(path, {'prompt': prompt + correction, 'payload': payload, 'raw_response': raw,
                     'usage': response.usage.model_dump() if response.usage else {}})
        return payload
    raise RuntimeError('Model did not produce a valid evolution proposal; resume from cached trajectories')


async def analyze(root, name, output, reflector):
    tasks = {task_id(t): t for t in load_tasks(name, 'train')}
    records = read(output / 'results.json')
    insights = {}
    semaphore = asyncio.Semaphore(8)

    async def one(row):
        key = row.get('uid', row.get('task_id'))
        task = tasks[key]
        folder = task_folder(output, task)
        destination = output / 'analysis' / (key.replace(':', '_') + '.json')
        if destination.exists():
            insights[key] = read(destination)['insight']
            return
        calls = [read(p) for p in sorted((folder / 'calls').glob('*.json'))]
        # Complete call records remain on disk. Model compression is part of analysis only.
        initial = calls[0]['messages'][:-1] if calls else []
        question = next((m['content'] for m in initial if m['role'] == 'user'),
                        getattr(task, 'question', getattr(task, 'description', '')))
        exported = read(folder / 'training_records.json') if (folder / 'training_records.json').exists() else []
        events = []
        for index, call in enumerate(calls):
            action = call['messages'][-1]
            ids = {entry['id'] for entry in action.get('tool_calls', [])}
            following = (calls[index + 1]['messages'] if index + 1 < len(calls)
                         else exported[-1]['messages'] if exported else [])
            observations = [message for message in following if message['role'] == 'tool'
                            and message.get('tool_call_id') in ids]
            events.append({'assistant': action, 'observations': observations})
        trajectory = {'question': question, 'initial_context': initial,
                      'calls': events, 'final_output': row.get('final_output', ''),
                      'exit_reason': row['exit_reason']}
        trace = ReflectionTrace(task_id=key, score=float(row['passed']), passed=row['passed'],
                                trajectory=trajectory, task_type=name,
                                ground_truth={'answer': task.answer} if name == 'officeqa' else None)
        async with semaphore:
            insight, audit = await asyncio.to_thread(analyze_trajectory, reflector, trace)
            record = insight.to_record()
            write(destination, {'insight': record, 'call': audit})
            insights[key] = record
            print('ANALYSIS', name, len(insights), '/', len(tasks), key, flush=True)

    await asyncio.gather(*(one(row) for row in records))
    if set(insights) != set(tasks):
        raise ValueError('Every evolution task must be analyzed; test data is excluded')
    return [insights[key] for key in tasks]


def validate_proposal(payload, available):
    if payload.get('layer') not in available or not isinstance(payload.get('rationale'), str):
        raise ValueError('Choose an available layer and include rationale')
    if payload['layer'] == 'L1':
        if not isinstance(payload.get('skills'), str) or not 1 <= len(payload['skills']) <= 10000:
            raise ValueError('L1 requires the complete reusable skills string, 1..10000 characters')
        if 'UID0' in payload['skills'] or 'train:' in payload['skills']:
            raise ValueError('Skills must not encode benchmark question IDs')
    if payload['layer'] == 'L2':
        workflow = payload.get('workflow')
        if not isinstance(workflow, dict) or not workflow or set(workflow) - {'history_turns', 'loop_threshold'}:
            raise ValueError('L2 requires executable workflow settings: history_turns and/or loop_threshold')
        if 'history_turns' in workflow and (type(workflow['history_turns']) is not int
                                          or workflow['history_turns'] not in [0, 4, 8, 16, 32, 64]):
            raise ValueError('history_turns must be one of 0,4,8,16,32,64; 0 retains all history within context')
        if 'loop_threshold' in workflow and (type(workflow['loop_threshold']) is not int
                                           or not 3 <= workflow['loop_threshold'] <= 10):
            raise ValueError('loop_threshold must be an integer in 3..10')


def comparison(root):
    rows = []
    protocol = read(root / 'manifest.json')
    for name in protocol['benchmarks']:
        for mode in ['baseline', 'layerevo']:
            path = root / name / f'{mode}_test/summary.json'
            if path.exists():
                row = read(path)
                method = mode if mode == 'baseline' else 'layerevo_' + protocol.get('fixed_layer', 'free')
                rows.append({'benchmark': name, 'method': method, 'epochs': 0 if mode == 'baseline' else protocol.get('epochs', 3),
                             'passed': row['passed'], 'total': row['total'], 'accuracy': row['accuracy'],
                             'errors': row['errors']})
    write(root / 'comparison.json', rows)
    lines = ['| Benchmark | Method | Epochs | Success | Accuracy | Errors |',
             '|---|---|---:|---:|---:|---:|']
    lines += [f"| {r['benchmark']} | {r['method']} | {r['epochs']} | {r['passed']}/{r['total']} | {r['accuracy']:.2%} | {r['errors']} |" for r in rows]
    (root / 'comparison.md').write_text('\n'.join(lines) + '\n')


async def pipeline(root, smoke_only=False, smoke_source=None, concurrency=24, baseline_only=False):
    protocol = read(root / 'manifest.json')
    names = list(protocol['benchmarks'])
    epochs, fixed_layer = protocol.get('epochs', 3), protocol.get('fixed_layer')
    if 'officeqa' in names:
        from benchmarks.officeqa.run import preflight
        ready = preflight()
        write(root / 'officeqa_environment.json', ready)
        if not ready['ready']:
            raise RuntimeError('OfficeQA environment preflight failed inside the actual worker process')
    backend = DualBackend(root, tool_calling=True, sft_max_length=8192, keep_sft_checkpoints=2)
    await backend.ensure()
    state0 = {'skills': '', 'workflow': {}, 'adapter': None}
    # Actual end-to-end tool/environment calls on evolution tasks before formal evaluation.
    if smoke_source:
        original, current = read(smoke_source / 'manifest.json'), read(root / 'manifest.json')
        if original['model'] != current['model']:
            raise ValueError('Reused environment checks must match the model')
        for name in names:
            if (original['benchmarks'][name] != current['benchmarks'][name]
                    or original['split_sha256'][name] != current['split_sha256'][name]):
                raise ValueError('Reused environment checks must match benchmark data')
            summary = read(smoke_source / name / 'smoke/summary.json')
            if not summary['complete'] or summary['errors']:
                raise ValueError('Cannot reuse failed environment smoke checks')
        write(root / 'environment_smoke_reuse.json', {
            'source': str(smoke_source), 'scope': 'tool/environment connectivity only; not benchmark scores',
            'baseline_results_reused': False, 'time': time.time()})
    else:
        for name in names:
            rows = await phase(root, name, 'train', state0, root / name / 'smoke', concurrency=1,
                               selected=load_tasks(name, 'train')[:1])
            if any(row['exit_reason'] == 'error' for row in rows):
                raise RuntimeError(f'{name} end-to-end model smoke failed; inspect its task trace')
    if smoke_only:
        return
    if baseline_only:
        for name in names:
            await backend.ensure(None)
            await phase(root, name, 'test', state0, root / name / 'baseline_test', concurrency=concurrency)
        comparison(root)
        write(root / 'status.json', {'state': 'baseline_complete', 'benchmarks': names, 'time': time.time()})
        return
    reflector = ModelSelfReflector(base_url='http://127.0.0.1:18092/v1', model='qwen3.5-4b',
                                   api_key='EMPTY', temperature=1., max_tokens=4096, timeout=1200)
    for name in names:
        # Complete one benchmark on both replicas before moving to the next.
        # Reset weights so the preceding benchmark's L3 cannot affect its baseline.
        await backend.ensure(state0['adapter'])
        if protocol.get('baseline_enabled', True):
            await phase(root, name, 'test', state0, root / name / 'baseline_test', concurrency=concurrency)
            comparison(root)
        state, train_phases = dict(state0), []
        history = []
        for epoch in range(1, epochs + 1):
            directory = root / name / f'epoch{epoch}'
            train_output = directory / 'roll'
            train_phases.append(train_output)
            done = directory / 'outcome.json'
            if done.exists():
                result = read(done)
                state = result['state']
                history.append(result['summary'])
                continue
            await backend.ensure(state['adapter'])
            await phase(root, name, 'train', state, train_output, concurrency=concurrency)
            insights = [] if fixed_layer == 'L3' else await analyze(root, name, train_output, reflector)
            examples, report = collect_examples(train_phases, tokenizer())
            write(directory / 'sft_data_audit.json', report)
            available = ['L1', 'L2'] + (['L3'] if examples else [])
            if fixed_layer == 'L3' and not examples:
                write(root / 'status.json', {'state': 'unavailable_no_sft_data', 'benchmark': name,
                      'epoch': epoch, 'reason': 'No complete verified successful train episodes fit 8192 tokens per action.',
                      'audit': str(directory / 'sft_data_audit.json'), 'time': time.time()})
                return
            if fixed_layer:
                available = [fixed_layer]
            compact = [{'task_id': row['task_id'], 'outcome': row.get('outcome'),
                        'failure_class': row.get('failure_class'),
                        'summary': str(row.get('summary', ''))[:160],
                        'failure_cause': str(row.get('failure_cause', ''))[:220],
                        'required_vs_actual': str(row.get('required_vs_actual', ''))[:160],
                        'reusable_pattern': str(row.get('reusable_pattern', ''))[:160],
                        'reusable_rule': str(row.get('reusable_rule', ''))[:200]}
                       for row in insights]
            prompt = ('You are LayerEvo evolving an interactive tool-using agent. Choose exactly ONE available '
                      'layer for this epoch from all evolution-task analyses. No test trajectories or answers '
                      'are provided. Do not invent scores or memorize task answers. Baseline and final test '
                      'sets are isolated; there is no validation/gate split. Updates that pass mechanical '
                      'checks become the next on-policy agent.\n'
                      'L1 modifies reusable skill content only. Return the COMPLETE replacement skills.\n'
                      'L2 modifies actual memory/control organization: history_turns bounds recent complete '
                      'assistant/tool interaction groups (0=all within fixed context, or 4,8,16,32,64); '
                      'loop_threshold sets the repeated identical-tool-call termination threshold (3..10). '
                      'The task/system anchors and fixed tool/environment budgets remain enforced.\n'
                      'L3 runs real dual-GPU LoRA SFT on complete successful evolution episodes only, '
                      'with actual tool schemas and observations as conditions. Every assistant action is '
                      'supervised; tool outputs and prompts are masked. All actions of an episode must fit '
                      '8192 tokens or the whole episode is excluded. Data from previous epochs is merged '
                      'and deduplicated; each L3 starts from the original instruction model. '
                      'LoRA all-linear excluding vision, rank16/alpha32, lr1e-5, 1 SFT epoch, global batch8.\n'
                      'JSON schemas: {"layer":"L1","skills":"...","rationale":"..."}, or '
                      '{"layer":"L2","workflow":{"history_turns":16,"loop_threshold":5},"rationale":"..."}, '
                      'or {"layer":"L3","rationale":"..."}. Do not claim a workflow, score or training '
                      'action already occurred when proposing it.\n' + json.dumps({
                          'benchmark': name, 'epoch': epoch, 'available': available,
                          'current_state': state, 'history': history, 'sft_data': report,
                          'all_evolution_analyses': compact}, ensure_ascii=False))
            if len(tokenizer().encode(prompt)) > 27000:
                raise ValueError('All-task synthesis prompt exceeds budget; refusing to sample a subset')
            if fixed_layer == 'L3':
                choice = {'layer': 'L3', 'rationale': 'Fixed L3 ablation; SFT on this run\'s complete verified successful train episodes.'}
                write(directory / 'proposal.json', {'payload': choice})
            else:
                choice = await ask(reflector, prompt, directory / 'proposal.json',
                                   lambda payload: validate_proposal(payload, available))
            candidate = {**state}
            if choice['layer'] == 'L1':
                candidate['skills'] = choice['skills']
            elif choice['layer'] == 'L2':
                candidate['workflow'] = choice['workflow']
            else:
                data = directory / 'sft.jsonl'
                data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
                candidate['adapter'] = await backend.fit(data.resolve(), (directory / 'l3').resolve())
            summary = {'epoch': epoch, 'layer': choice['layer'], 'rationale': choice['rationale'],
                       'evolution_tasks': len(load_tasks(name, 'train')), 'sft_actions': len(examples),
                       'selection': 'mechanically validated update; no held-out gating'}
            write(done, {'state': candidate, 'summary': summary})
            state = candidate
            history.append(summary)
        await backend.ensure(state['adapter'])
        await phase(root, name, 'test', state, root / name / 'layerevo_test', concurrency=concurrency)
        write(root / name / 'complete.json', {'epochs': epochs, 'state': state, 'history': history})
        comparison(root)
    write(root / 'status.json', {'state': 'complete', 'benchmarks': names, 'epochs': epochs, 'time': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--smoke-source', type=Path)
    parser.add_argument('--benchmarks', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--max-tokens-per-call', type=int, default=8192)
    parser.add_argument('--token-budget', type=int, default=5000000)
    parser.add_argument('--max-steps', type=int, default=120)
    parser.add_argument('--max-env-steps', type=int, default=100)
    parser.add_argument('--episode-timeout', type=int, default=3600)
    parser.add_argument('--concurrency', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--layer', choices=['free', 'L1', 'L2', 'L3'], default='free')
    parser.add_argument('--skip-baseline', action='store_true')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--alfworld-token-budget', type=int)
    parser.add_argument('--alfworld-max-steps', type=int)
    parser.add_argument('--alfworld-max-env-steps', type=int)
    parser.add_argument('--alfworld-episode-timeout', type=int)
    args = parser.parse_args()
    if args.baseline_only and args.skip_baseline:
        parser.error('baseline-only cannot be combined with skip-baseline')
    if len(set(args.benchmarks)) != len(args.benchmarks):
        parser.error('Do not select a benchmark more than once')
    if not 1 <= args.max_tokens_per_call <= 16384:
        parser.error('max-tokens-per-call must be in 1..16384 for the 32768 context')
    if min(args.token_budget, args.max_steps, args.max_env_steps, args.episode_timeout, args.concurrency, args.epochs) < 1:
        parser.error('All task budgets must be positive')
    alfworld_budgets = {key: value for key, value in {
        'token_budget': args.alfworld_token_budget, 'max_steps': args.alfworld_max_steps,
        'max_env_steps': args.alfworld_max_env_steps, 'episode_timeout': args.alfworld_episode_timeout,
    }.items() if value is not None}
    if any(value < 1 for value in alfworld_budgets.values()):
        parser.error('ALFWorld budget overrides must be positive')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'suite.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger('LiteLLM').setLevel(logging.WARNING)
    ids = {name: {split: [task_id(t) for t in load_tasks(name, split)] for split in ['train', 'test']} for name in args.benchmarks}
    for name in args.benchmarks:
        assert not set(ids[name]['train']) & set(ids[name]['test'])
    environment = {'context_policy_version': 2}
    if 'officeqa' in args.benchmarks:
        from benchmarks.officeqa.tools import ripgrep_binary
        rg = Path(ripgrep_binary())
        environment.update(ripgrep_path=str(rg), ripgrep_sha256=hashlib.sha256(rg.read_bytes()).hexdigest())
    manifest = {'model': MODEL, 'model_variant': 'post-trained instruction model; not Qwen3.5-4B-Base',
                'environment': environment,
                'benchmarks': ids, 'epochs': args.epochs, 'evidence': 'on-policy, full train split each epoch',
                'test_usage': 'baseline and fixed final epoch only; never reflection/training/selection',
                'selection': 'free L1/L2/L3, mechanical validation only; no gate split',
                'target_modules': 'all-linear', 'training_gpus': 2, 'inference_gpus': 2,
                'context_policy': 'whole tool groups; dynamic output reserve; explicitly labeled previews only if still over context',
                'generation': {'temperature': 1., 'thinking': False, 'top_p': 1., 'top_k': 40,
                               'presence_penalty': 2., 'max_tokens_per_call': args.max_tokens_per_call, 'seed': 6000,
                               'context': 32768, 'max_input_tokens': 32768 - args.max_tokens_per_call - 512},
                'budgets': {'max_steps': args.max_steps, 'max_env_steps': args.max_env_steps,
                            'token_budget': args.token_budget, 'episode_timeout': args.episode_timeout},
                'split_sha256': {name: hashlib.sha256(Path(f'benchmarks/{name}/split.json').read_bytes()).hexdigest()
                                 for name in args.benchmarks}}
    if alfworld_budgets:
        manifest['benchmark_budgets'] = {'alfworld': alfworld_budgets}
    if args.layer != 'free':
        manifest['fixed_layer'] = args.layer
        manifest['selection'] = f'fixed {args.layer} ablation; mechanical validation only; no gate split'
    if args.skip_baseline:
        manifest['baseline_enabled'] = False
    if args.baseline_only:
        manifest.update(baseline_only=True, epochs=0, selection='none; pure baseline only')
    if 'alfworld' in args.benchmarks:
        manifest['alfworld_interface_version'] = 2
        manifest['alfworld_observations'] = 'Public admissible commands; no expert plan; literal environment action syntax'
    path = root / 'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Experiment protocol changed; use a new output directory')
    write(path, manifest)
    write(root / 'scheduling.json', {'mode': 'sequential benchmarks, both GPUs per benchmark',
                                    'order': args.benchmarks, 'episode_concurrency': args.concurrency,
                                    'time': time.time()})
    asyncio.run(pipeline(root, args.smoke_only, args.smoke_source.resolve() if args.smoke_source else None,
                         concurrency=args.concurrency, baseline_only=args.baseline_only))


if __name__ == '__main__':
    main()

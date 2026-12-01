"""Matched frozen/on-policy 256-task evolution with final AIME evaluations."""

import argparse
import asyncio
from copy import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import time

from openai import OpenAI

from layerevo.evolution.reflection import ReflectionTrace
from layerevo.evolution.trajectory_analysis import analyze_trajectory, render_l1_rules
from recipe.math_evolution import run_experiment as base
from recipe.math_evolution.dual_backend import DualBackend
from recipe.math_evolution.run_free_experiment import MathReflector, validate_rules
from recipe.math_evolution.tasks import load_tasks, dataset_manifest
from recipe.math_evolution.train_lora import encode_example


ARMS = [(mode, layer, 5 if layer == 'free' else 3)
        for layer in ['free', 'L1', 'L2'] for mode in ['frozen', 'on_policy']]


def suite_manifest(args, evolve, gate, tests, excluded):
    result = {'model': str(args.tokenizer.resolve()), 'model_variant': 'Qwen3.5-4B instruction model',
            'evolution_ids': [t.metadata['task_id'] for t in evolve],
            'acceptance_ids': [t.metadata['task_id'] for t in gate],
            'aime_ids': {year: [t.metadata['task_id'] for t in tasks] for year, tasks in tests.items()},
            'overlap_exclusions': excluded, 'datasets': dataset_manifest(args.data_dir),
            'generation': {'temperature': 1., 'top_p': 1., 'top_k': 40, 'presence_penalty': 2.,
                           'thinking': False, 'max_tokens': 32768, 'seed': 6000},
            'aime_samples_per_task': 12, 'training_gpus': 2, 'inference_gpus': 2,
            'lora_target_modules': 'all-linear',
            'arms': [{'mode': mode, 'layer': layer, 'epochs': epochs} for mode, layer, epochs in ARMS],
            'updates_per_epoch': 1, 'synthesis_coverage': 'all 256 task analyses; no 16-task subsampling',
            'frozen': 'one shared original-policy rollout and analysis pool for every epoch',
            'on_policy': 'same initial shared pool; reroll all 256 tasks at each later epoch under current policy',
            'acceptance': 'strict improvement on separate 128 DAPO tasks; mechanical checks also required',
            'final_selection': 'fixed final epoch (3 or 5); AIME never used for selection',
            'free_allowed_layers': ['L1', 'L2', 'L3'], 'max_l3_attempts_per_free_arm': 5,
            'l3': {'rank': 16, 'alpha': 32, 'dropout': 0, 'learning_rate': 1e-5,
                   'epochs': 1, 'effective_batch': 8, 'max_length': 4096,
                   'data': 'verified successful final solutions; discard complete examples above limit',
                   'initialization': 'original instruction model plus currently accepted adapter',
                   'checkpoint': 'adapter, optimizer, scheduler and RNG after every update'},
            'raw_baseline_aime': 'fresh matched baseline evaluated after the six priority experiments'}
    if getattr(args, 'enable_rl', False):
        result.update(arms=[{'mode': mode, 'layer': 'free', 'epochs': 5} for mode in ['frozen', 'on_policy']],
                      source_suite=str(args.source_suite.resolve()),
                      baseline_reuse='same frozen initial trajectories, acceptance baseline and AIME baseline from source suite',
                      l3_training_methods=['SFT', 'GRPO'],
                      grpo={'reward': 'correct final integer=1, incorrect/incomplete=0', 'tasks': 256,
                            'generations_per_prompt': 8, 'updates': 128, 'learning_rate': 1e-6,
                            'kl_coef': .02, 'context': 8192, 'max_generated_tokens': 4096,
                            'rollouts': 'online for every optimizer update, including the frozen-evidence arm',
                            'scope': 'single solver call with current L1; L2 evaluated after training'},
                      raw_baseline_aime='reuse source suite baseline with identical model and generation protocol')
    return result


def compact_pool(pool, cause_chars=100):
    return [{'task_id': row['task_id'], 'outcome': str(row.get('outcome', ''))[:20],
             'failure': str(row.get('failure_class', ''))[:64],
             'cause': str(row.get('failure_cause') or row.get('summary') or '')[:cause_chars]}
            for row in pool]


def decision_prompt(pool, state, history, request, tokenizer, enable_rl=False):
    assert len(pool) == 256 and len({r['task_id'] for r in pool}) == 256
    for size in [120, 80, 40, 0]:
        prompt = ('You evolve an integer competition mathematics agent. All following evidence is DAPO training data. '
                  'Never encode task-specific answers, identifiers, or copied solutions in reusable rules. '
                  'L1 is reusable mathematical reasoning advice. L2 is an actually executed sequence of additional '
                  'model calls: verify_answer, independent_solution, critique_and_revise. At most TWO extra calls '
                  'are supported in total; modify or replace existing steps instead of appending a third. ' +
                  ('L3 offers real dual-GPU LoRA SFT and online GRPO with exact-integer rewards. '
                   if enable_rl else 'L3 is real dual-GPU LoRA SFT on verified solutions that fit 4096 tokens. ') +
                  'No tools, Python execution, or spreadsheet operations exist in this task. '
                  'Reply with one JSON object only.\n' + request +
                  '\nCurrent state: ' + json.dumps(state['rules'], ensure_ascii=False) +
                  '\nPrevious measured updates: ' + json.dumps(history, ensure_ascii=False) +
                  '\nAll 256 task analyses: ' + json.dumps(compact_pool(pool, size), ensure_ascii=False,
                                                           separators=(',', ':')))
        if len(tokenizer.encode(prompt)) <= 27000:
            assert all(row['task_id'] in prompt for row in pool)
            return prompt
    raise ValueError('Cannot fit all 256 compact analyses without dropping tasks')


def normalize_rules(payload, state, layer, tokenizer):
    if payload.get('no_change') is True:
        return list(state['rules'])
    proposed = payload.get('rules')
    if not isinstance(proposed, list) or not proposed:
        raise ValueError('Return a nonempty replacement rule list or explicit no_change=true')
    current = [r for r in state['rules'] if r['layer'] != layer]
    for index, rule in enumerate(proposed):
        if not isinstance(rule, dict) or rule.get('layer', layer) != layer:
            raise ValueError('The chosen update may replace only its selected layer')
        text = rule.get('text')
        if layer == 'L1' and (not isinstance(text, str) or not text.strip()):
            raise ValueError('L1 text must be reusable reasoning advice')
        if layer == 'L2' and not isinstance(text, (str, dict)):
            raise ValueError('L2 text must be an executable workflow policy object')
        current.append({'id': f'{layer.lower()}_{index + 1}', 'layer': layer,
                        'kind': 'skill' if layer == 'L1' else '',
                        'operator_family': 'skill_library' if layer == 'L1' else 'workflow_graph',
                        'text': text})
    validate_rules(current, tokenizer)
    return current


def policy_prompt(root, state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((root / 'baseline_prompt.j2').read_text().rstrip() + '\n\n' + render_l1_rules(state['rules']) + '\n')
    return path


async def analyze(args, phase, tasks, reflector):
    folder = args.output / phase
    rows = base.read_phase_records(folder)
    insights = {}
    errors = {}
    limit = asyncio.Semaphore(args.workers)

    async def one(task):
        key = task.metadata['task_id']
        row = rows[base.sample_key(key, 0)]
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        path = folder / 'analysis' / f'{key.replace(":", "_")}.json'
        if path.exists():
            stored = base.read(path)
            if stored['source_sha256'] != digest:
                raise ValueError('Cached trajectory analysis has changed input')
            insights[key] = stored['insight']
            return
        async with limit:
            trace = ReflectionTrace(task_id=key, score=float(row['evaluation']['passed']),
                passed=row['evaluation']['passed'], ground_truth=str(task.label), task_type='integer_math',
                trajectory={'question': row['question'], 'reasoning': row['thinking'],
                            'final_output': row['final_output'], 'exit_reason': row['exit_reason'],
                            'workflow_trace': row.get('workflow_trace', [])})
            for attempt in range(4):
                try:
                    insight, call = await asyncio.to_thread(analyze_trajectory, reflector, trace)
                    record = insight.to_record()
                    assert record['task_id'] == key
                    base.write(path, {'source_sha256': digest, 'insight': record, 'call': call})
                    insights[key] = record
                    base.status(args, phase=phase + '/analysis', state='running', completed=len(insights), total=256)
                    print('ANALYSIS', phase, len(insights), '/256', key, flush=True)
                    return
                except Exception as error:
                    if attempt == 3:
                        errors[key] = repr(error)
                    else:
                        await asyncio.sleep(3)

    await asyncio.gather(*(one(task) for task in tasks))
    if errors:
        base.write(folder / 'analysis_errors.json', errors)
        raise RuntimeError(f'{len(errors)} analyses remain pending')
    return [insights[t.metadata['task_id']] for t in tasks], rows


def verified_examples(rows, prompt, tokenizer):
    records = []
    for row in rows.values():
        if not row['evaluation']['passed'] or row['exit_reason'] != 'done':
            continue
        record = {'task_id': row['task_id'], 'messages': [
            {'role': 'system', 'content': prompt.read_text().rstrip('\n')},
            {'role': 'user', 'content': row['question']},
            {'role': 'assistant', 'content': row['final_output']}]}
        if encode_example(tokenizer, record, 4096) is not None:
            records.append(record)
    return records


async def ask_cached(reflector, prompt, path, validate):
    if path.exists():
        stored = base.read(path)
        validate(stored['payload'])
        return stored['payload']
    correction = ''
    for attempt in range(8):
        actual = prompt + correction
        try:
            payload, raw, response = await asyncio.to_thread(reflector._ask_json, actual)
            validate(payload)
            base.write(path, {'prompt': actual, 'payload': payload, 'raw_response': raw,
                              'usage': response.usage.model_dump() if response.usage else {}})
            return payload
        except (ValueError, TypeError, KeyError) as error:
            correction = '\nCorrect your previous invalid output: ' + str(error)[:1000]
            base.write(path.parent / (path.stem + '_retry.json'), {'attempt': attempt + 1, 'reason': str(error)})
    raise RuntimeError('Model did not produce a valid executable update; retry from checkpoints')


async def pipeline(args):
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tests = {year: load_tasks(year, args.data_dir) for year in ['aime2024', 'aime2025']}
    selected, excluded = base.select_training(load_tasks('dapo', args.data_dir),
                                             tests['aime2024'] + tests['aime2025'], 384, 6000)
    evolve = [replace(t, metadata={**t.metadata, 'split': 'evolve'}) for t in selected[:256]]
    gate = [replace(t, metadata={**t.metadata, 'split': 'acceptance'}) for t in selected[256:]]
    manifest = suite_manifest(args, evolve, gate, tests, excluded)
    path = args.output / 'manifest.json'
    if path.exists() and 'lora_target_modules' not in base.read(path):
        manifest.pop('lora_target_modules')
    if path.exists() and base.read(path) != manifest:
        raise ValueError('The frozen experiment protocol changed')
    base.write(path, manifest)
    if args.enable_rl:
        source = base.read(args.source_suite / 'manifest.json')
        for key in ['model', 'generation', 'datasets', 'evolution_ids', 'acceptance_ids', 'aime_ids']:
            if source[key] != manifest[key]:
                raise ValueError('RL additions must match the original experiment protocol: ' + key)
        for phase in ['baseline_roll', 'acceptance_baseline', 'baseline_aime2024', 'baseline_aime2025']:
            origin, target = args.source_suite / 'shared' / phase, args.output / 'shared' / phase
            if not target.exists():
                import shutil
                shutil.copytree(origin, target)
    template = Path(__file__).with_name('math_agent.j2').read_text()
    baseline_prompt = args.output / 'baseline_prompt.j2'
    if not baseline_prompt.exists():
        baseline_prompt.write_text(template)
    elif baseline_prompt.read_text() != template:
        raise ValueError('The original math prompt changed')
    backend = DualBackend(args.output)
    await backend.ensure()
    reflector = MathReflector(base_url=args.api_base, model=args.model, temperature=1.,
        max_tokens=4096, timeout=1200, client=OpenAI(base_url=args.api_base, api_key='EMPTY', timeout=1200, max_retries=2))
    await base.run_phase(args, tokenizer, 'shared/baseline_roll', evolve, baseline_prompt, per_record=True)
    frozen_pool, frozen_rows = await analyze(args, 'shared/baseline_roll', evolve, reflector)
    acceptance = await base.run_phase(args, tokenizer, 'shared/acceptance_baseline', gate, baseline_prompt, per_record=True)

    available_arms = [entry for entry in ARMS if entry[1] == 'free'] if args.enable_rl else ARMS
    selected_arms = [entry for entry in available_arms if not args.arm or f'{entry[0]}_{entry[1].lower()}' == args.arm]
    for mode, locked, epochs in selected_arms:
        arm = f'{mode}_{locked.lower()}'
        arm_root = args.output / 'arms' / arm
        state = {'rules': [], 'adapter': None, 'gate_correct': acceptance['correct']}
        history = []
        l3_attempts = 0
        for epoch in range(1, epochs + 1):
            directory = arm_root / f'epoch{epoch}'
            done = directory / 'outcome.json'
            if done.exists():
                outcome = base.read(done)
                state = outcome['state']
                history.append(outcome['summary'])
                l3_attempts += outcome['summary']['layer'] == 'L3'
                continue
            await backend.ensure(state['adapter'])
            base.status(args, phase='evolution', arm=arm, epoch=epoch, total_epochs=epochs, state='running')
            input_prompt = policy_prompt(args.output, state, directory / 'input_prompt.j2')
            if mode == 'on_policy' and epoch > 1:
                phase = f'arms/{arm}/epoch{epoch}/roll'
                roll_args = copy(args)
                roll_args.seed = 6000 + epoch * 100000
                await base.run_phase(roll_args, tokenizer, phase, evolve, input_prompt,
                                     workflow=validate_rules(state['rules'], tokenizer), per_record=True)
                pool, rows = await analyze(args, phase, evolve, reflector)
                source_prompt = input_prompt
            else:
                phase, pool, rows, source_prompt = 'shared/baseline_roll', frozen_pool, frozen_rows, baseline_prompt
            base.write(directory / 'evidence.json', {'rollout_phase': phase, 'task_ids': manifest['evolution_ids'],
                       'all_256_used_for_synthesis': True, 'input_policy': state,
                       'rollout_policy': state if mode == 'on_policy' and epoch > 1 else {'rules': [], 'adapter': None}})
            sft = verified_examples(rows, source_prompt, tokenizer) if locked == 'free' else []
            allowed = ['L1', 'L2'] + (['L3'] if (sft or args.enable_rl) and l3_attempts < epochs else [])
            if locked == 'free':
                request = ('Choose exactly one layer for this epoch. Available layers: ' + json.dumps(allowed) +
                           '. Reply {"layer":"L1 or L2 or L3","rationale":"..."}. '
                           f'L3 has {len(sft)} complete verified examples available. Choose from evidence.')
                if args.enable_rl:
                    request += (' L3 offers training_method="SFT" or "GRPO". Include training_method when selecting L3. '
                                f'SFT uses {len(sft)} verified short solutions; GRPO uses all 256 training questions, '
                                'samples fresh answers each optimizer update, and rewards only correct final integers. '
                                'GRPO updates the underlying solver with current L1; the L2 workflow is evaluated afterwards.')
                prompt = decision_prompt(pool, state, history, request, tokenizer, args.enable_rl)
                def valid_choice(payload):
                    if 'rationale' not in payload and isinstance(payload.get('reasonale'), str):
                        payload['rationale'] = payload['reasonale']
                    if not isinstance(payload.get('rationale'), str) or not payload['rationale'].strip():
                        raise ValueError('Include a nonempty rationale for the selected layer')
                    if payload.get('layer') not in allowed:
                        raise ValueError('Choose one of ' + ','.join(allowed))
                    if args.enable_rl and payload.get('layer') == 'L3':
                        if payload.get('training_method') not in ['SFT', 'GRPO']:
                            raise ValueError('L3 must select training_method SFT or GRPO')
                        if payload['training_method'] == 'SFT' and not sft:
                            raise ValueError('No complete verified SFT solutions fit; use GRPO, L1 or L2')
                choice = await ask_cached(reflector, prompt, directory / 'routing.json', valid_choice)
                layer = choice['layer']
            else:
                layer = locked
                choice = {'layer': layer, 'rationale': 'Fixed layer ablation'}
            candidate = {**state, 'rules': list(state['rules'])}
            if layer in ['L1', 'L2']:
                schema = ('{"rules":[{"layer":"L1","text":"reusable mathematical advice"}],"rationale":"..."}'
                          if layer == 'L1' else '{"rules":[{"layer":"L2","text":{"steps":[{"add_step":"verify_answer","instruction":"..."}]}}],"rationale":"..."}')
                request = (f'Improve only {layer}. Return the COMPLETE REPLACEMENT rule list for {layer}; '
                           'rules from the other layer are preserved automatically. Schema: ' + schema +
                           '. Prefer specific reusable corrections supported by the evidence. '
                           'If no defensible change exists return {"no_change":true,"rationale":"..."}. '
                           'Keep FINAL ANSWER: <integer>. For L2 the entire workflow must have at most two extra calls.')
                prompt = decision_prompt(pool, state, history, request, tokenizer, args.enable_rl)
                proposal = await ask_cached(reflector, prompt, directory / 'proposal.json',
                                            lambda payload: normalize_rules(payload, state, layer, tokenizer))
                candidate['rules'] = normalize_rules(proposal, state, layer, tokenizer)
            else:
                l3_attempts += 1
                method = choice.get('training_method', 'SFT')
                if method == 'GRPO':
                    candidate['adapter'] = await backend.fit_grpo(evolve, input_prompt, args.output / 'manifest.json',
                                                                 directory / 'l3_grpo', state['adapter'])
                else:
                    data = directory / 'verified_sft.jsonl'
                    data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in sft))
                    candidate['adapter'] = await backend.fit(data.resolve(), (directory / 'l3').resolve(), state['adapter'])
                await backend.ensure(candidate['adapter'])
            prompt = policy_prompt(args.output, candidate, directory / 'candidate_prompt.j2')
            no_change = candidate['rules'] == state['rules'] and candidate['adapter'] == state['adapter']
            measured = ({'correct': state['gate_correct']} if no_change else
                        await base.run_phase(args, tokenizer, f'arms/{arm}/epoch{epoch}/acceptance', gate, prompt,
                                             workflow=validate_rules(candidate['rules'], tokenizer), per_record=True))
            accepted = measured['correct'] > state['gate_correct']
            summary = {'epoch': epoch, 'layer': layer, 'accepted': accepted, 'no_change': no_change,
                       'incumbent_correct': state['gate_correct'], 'candidate_correct': measured['correct'],
                       'acceptance_total': 128, 'evidence_tasks': 256, 'rollout_phase': phase,
                       'reason': choice['rationale']}
            if args.enable_rl and layer == 'L3':
                summary['training_method'] = choice['training_method']
            if accepted:
                state = {**candidate, 'gate_correct': measured['correct']}
            base.write(done, {'state': state, 'candidate': candidate, 'summary': summary})
            history.append(summary)
            print('EPOCH COMPLETE', arm, json.dumps(summary), flush=True)
        frozen = arm_root / 'frozen.json'
        final_prompt = policy_prompt(args.output, state, arm_root / 'final_prompt.j2')
        base.write(frozen, {'state': state, 'epoch': epochs, 'history': history,
                            'workflow': validate_rules(state['rules'], tokenizer), 'selection': 'fixed final epoch'})
        await backend.ensure(state['adapter'])
        for year, tasks in tests.items():
            await base.run_phase(args, tokenizer, f'arms/{arm}/{year}', tasks, final_prompt, samples=12,
                                 workflow=validate_rules(state['rules'], tokenizer), per_record=True)
        base.write(arm_root / 'status.json', {'state': 'complete', 'epoch': epochs,
                                             'completed_at': time.time(), 'history': history})
        await update_comparison(args)
    if args.arm and args.arm != 'baseline':
        base.status(args, phase='arm_complete', state='complete', arm=args.arm)
        return
    await backend.ensure()
    for year, tasks in tests.items():
        await base.run_phase(args, tokenizer, f'shared/baseline_{year}', tasks, baseline_prompt, samples=12, per_record=True)
    await update_comparison(args)
    total = 2 if args.enable_rl else 6
    base.status(args, phase='complete', state='complete', completed=total, total=total)
    await backend.stop()


async def update_comparison(args):
    results = {}
    for arm in ['baseline'] + [f'{mode}_{layer.lower()}' for mode, layer, _ in ARMS]:
        directory = args.output / ('shared' if arm == 'baseline' else f'arms/{arm}')
        entries = {}
        for year in ['aime2024', 'aime2025']:
            path = directory / (f'baseline_{year}' if arm == 'baseline' else year) / 'summary.json'
            if path.exists():
                row = base.read(path)
                if row['total'] != 30 or row['total_samples'] != 360:
                    raise ValueError('Incomplete AIME evaluation')
                entries[year] = {k: row[k] for k in ['correct', 'total_samples', 'average_at_12', 'pass_at_12']}
        if len(entries) == 2:
            results[arm] = entries
    base.write(args.output / 'comparison.json', results)
    lines = ['| Experiment | AIME 2024 Average@12 | Pass@12 | AIME 2025 Average@12 | Pass@12 |',
             '|---|---:|---:|---:|---:|']
    for arm, row in results.items():
        values = [f'{row[year][metric]:.2%}' for year in ['aime2024', 'aime2025']
                  for metric in ['average_at_12', 'pass_at_12']]
        lines.append('| ' + arm + ' | ' + ' | '.join(values) + ' |')
    (args.output / 'comparison.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=[f'{m}_{l.lower()}' for m, l, _ in ARMS] + ['baseline'])
    parser.add_argument('--enable-rl', action='store_true')
    parser.add_argument('--source-suite', type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.enable_rl and not args.source_suite:
        parser.error('--enable-rl requires --source-suite')
    args.tokenizer = Path('/home/tsinghua/LayerEvo/.models/Qwen3.5-4B')
    args.data_dir = Path('/home/tsinghua/LayerEvo/data/slime/retool')
    args.api_base, args.model = 'http://127.0.0.1:18092/v1', 'qwen3.5-4b'
    args.workers, args.timeout = 32, 3000
    args.temperature, args.top_p, args.top_k, args.presence_penalty = 1., 1., 40, 2.
    args.seed, args.disable_thinking, args.max_tokens = 6000, True, 32768
    asyncio.run(pipeline(args))


if __name__ == '__main__':
    main()

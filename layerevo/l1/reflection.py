"""Evidence-separated per-trajectory Map-Reduce reflection for L1 skill evolution."""

from __future__ import annotations

import asyncio
from copy import copy, deepcopy
import json
from pathlib import Path
import re

from layerevo.bounded_retry import ModelAttemptsExhausted, ask
from layerevo.concurrency import Slots
from layerevo.io import read_json, write_json
from layerevo.l1 import evidence
from layerevo.l1.contract import validate_contract_strict
from layerevo.l1.schema import other_format, success_format
from layerevo.provider import tokenizer

REFLECTION_FORMAT = 'isolated_success'

SUCCESS = '''Summarize a reusable workflow using ONLY the supplied operations from
successful training attempts. Explicitly failed operations and model commentary have
been removed. A successful attempt does not prove that every remaining action was
necessary. Keep supported operations, their prerequisites and observed completion;
do not invent missing steps, APIs, searches or repairs to make the workflow complete.
Obey the supplied environment protocol. Generalize instance-specific names, identifiers,
and literal values into roles; preserve valid operation names and required relationships.
Return only {"applicability":"when this workflow applies","steps":["observed operation"],
"completion":"observed completion condition"}. Do not output citations or evidence IDs.'''

OTHER = '''Summarize the supplied unsuccessful attempts and excluded operations.
Distinguish actual tool feedback from the model's intended action or claimed result.
An excluded operation can come from an attempt that eventually succeeded; that does
not make this operation successful. Report observed problems separately from untested
suggestions. A failed search does not establish missing data or an impossible task.
Do not reconstruct or declare a successful workflow from this context.
Return only {"observed_problems":["observed problem"],
"unverified_suggestions":["optional untested suggestion"]}. No citations or evidence IDs.'''

SUCCESS_MERGE = (
    SUCCESS
    + '\nCombine these independently reflected single-trajectory successful workflows from the same task. '
      'Keep only recurring, contract-valid operations supported across trajectories; generalize task-specific '
      'names, identifiers, and literal values into roles; never invent new operations or tool names.'
)

OTHER_MERGE = (
    OTHER
    + '\nCombine these independently reflected single-trajectory failure/excluded notes from the same task. '
      'Deduplicate overlapping issues, prioritize recurrent concrete tool/execution problems, keep untested '
      'suggestions strictly separate, and never invent tools or conclude data is absent from failed searches.'
)

MATERIALIZATION = '''Write one reusable skill for the approved operation using ONLY
the supplied success-only procedures and public tool protocol. Preserve supported
operations; do not invent APIs, concrete task answers or unsupported recovery methods.
Use roles or variables for entities. Recovery may describe observed checks, otherwise
state that no recovery was established. Return only {"edits":[{"rule_id":"target ID",
"skill":{"category":"general capability family","title":"...","applicability":"...",
"steps":["supported ordered operation"],"completion":"observable completion",
"recovery":"observed check or recovery not established"}}]}. No evidence/citation fields.'''


def failed_feedback(text: str) -> bool:
    return bool(
        re.search(
            r'\b[A-Z]\w*(?:Error|Exception)\b|Traceback|\[no matches\]|\[empty file\]|\[tool error:|Tool execution error:',
            text,
        )
    )


def operation_views(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Partition trajectory operations into verified successful steps vs failed/excluded steps."""
    successful, other, provenance = [], [], []
    for row in rows:
        kept, excluded, indices = [], [], []
        observed_operations = 0
        for index, step in enumerate(row['steps'], 1):
            if not row['passed']:
                excluded.append(deepcopy(step))
                continue
            if 'environment_action' in step:
                observation = str(step.get('observation') or '').strip()
                if (
                    step['environment_action'] is True
                    and step.get('format_error') is False
                    and str(step.get('action') or '').strip()
                    and observation
                    and not failed_feedback(observation)
                    and not re.search(r"nothing happens|invalid action|don't understand", observation, re.I)
                ):
                    kept.append({'action': step['action'], 'observation': step['observation']})
                    indices.append(index)
                    observed_operations += 1
                else:
                    excluded.append(deepcopy(step))
                continue
            try:
                action = json.loads(step['action'])
            except (ValueError, TypeError):
                action = None
            if isinstance(action, dict) and action.get('tool_calls'):
                try:
                    feedback = json.loads(step['observation'])
                except (ValueError, TypeError):
                    feedback = None
                calls = action['tool_calls']
                if not isinstance(feedback, list) or len(feedback) != len(calls):
                    excluded.append(deepcopy(step))
                    continue
                for call, observed in zip(calls, feedback):
                    operation = {
                        'action': json.dumps(call['function'], ensure_ascii=False),
                        'observation': json.dumps(observed, ensure_ascii=False),
                    }
                    if not observed.get('result') or failed_feedback(str(observed['result'])):
                        excluded.append(operation)
                    else:
                        kept.append(operation)
                        indices.append(index)
                        observed_operations += 1
            elif isinstance(action, dict):
                answer = re.search(r'<answer>.*?</answer>', action.get('content') or '', re.I | re.S)
                if answer:
                    kept.append({'action': answer.group(), 'observation': 'Final answer from a passed attempt'})
                    indices.append(index)
                else:
                    excluded.append(deepcopy(step))
            elif failed_feedback(step['observation']):
                excluded.append(deepcopy(step))
            else:
                blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', step['action'], re.S)
                if blocks:
                    kept.append({'action': '\n\n'.join(blocks), 'observation': step['observation']})
                    indices.append(index)
                    observed_operations += 1
                elif (
                    len(row['steps']) == 1
                    and not str(step.get('observation') or '').strip()
                    and re.search(r'<answer>.*?</answer>', str(step['action']), re.I | re.S)
                ):
                    kept.append({
                        'action': str(step['action']),
                        'observation': 'Single-turn response from a passed attempt',
                    })
                    indices.append(index)
                    observed_operations += 1
                else:
                    excluded.append(deepcopy(step))
        if not observed_operations:
            excluded.extend(kept)
            kept, indices = [], []
        common = {key: row[key] for key in ('sample', 'passed', 'initial_observation')}
        if '## Retrieved training cases' in common['initial_observation']:
            common['initial_observation'] = common['initial_observation'].split('## Retrieved training cases')[0].rstrip()
        if kept:
            successful.append({**common, 'steps': kept})
        if excluded:
            other.append({**common, 'steps': excluded})
        provenance.append({
            'sample': row['sample'],
            'trajectory_passed': row['passed'],
            'included_original_steps': sorted(set(indices)),
            'included_operations': len(kept),
            'other_operations': len(excluded),
        })
    return successful, other, provenance


def validate_success(value: dict) -> None:
    if set(value) != {'applicability', 'steps', 'completion'}:
        raise ValueError('Return applicability, steps and completion only; no citations')
    if any(not isinstance(value[k], str) or not value[k].strip() for k in ('applicability', 'completion')):
        raise ValueError('Describe applicability and completion')
    if (
        not isinstance(value['steps'], list)
        or not 1 <= len(value['steps']) <= 12
        or any(not isinstance(s, str) or not s.strip() for s in value['steps'])
    ):
        raise ValueError('Return 1..12 observed operating steps')


def validate_other(value: dict) -> None:
    if set(value) != {'observed_problems', 'unverified_suggestions'}:
        raise ValueError('Return observed_problems and unverified_suggestions only')
    if any(
        not isinstance(notes, list)
        or len(notes) > 8
        or any(not isinstance(note, str) or not note.strip() for note in notes)
        for notes in value.values()
    ):
        raise ValueError('Each part contains at most eight substantive notes')


async def build_context(model, rows: list[dict], instruction: str, output: Path):
    public = rows[0]['initial_observation']
    protocol = getattr(model, 'base_protocol', '')

    def render(att):
        return instruction + '\n' + evidence.dump({
            'tool_protocol': protocol,
            'public_task': public,
            'attempts': att,
        })

    full = render(evidence.attempts(rows))
    encode = tokenizer().encode
    tokens = lambda text: len(encode(text))
    input_limit = getattr(model, 'reflection_input_tokens', evidence.INPUT_TOKENS)
    raw = getattr(model, 'raw_reflection', False)
    full_tokens = await asyncio.to_thread(tokens, full)
    if full_tokens <= input_limit and (raw or len(full) <= evidence.FULL_CHARACTERS):
        write_json(output / 'receipt.json', {'mode': 'full', 'tokens': full_tokens})
        return full

    if raw:
        def render_parts(parts):
            return (
                instruction
                + '\nThis is a verbatim input fragment; do not invent missing links.\n'
                + evidence.dump({'tool_protocol': protocol, 'public_task': public, 'fragments': parts})
            )

        def build_chunks():
            fragments = []
            for row in rows:
                def fits(items):
                    return tokens(render_parts([{**item, 'sample': row['sample'], 'passed': row['passed']} for item in items])) <= input_limit

                fragments.extend(
                    {**item, 'sample': row['sample'], 'passed': row['passed']}
                    for item in evidence.raw_fragments(row, fits)
                )
            groups = evidence.pack(fragments, lambda items: tokens(render_parts(items)) <= input_limit)
            prompts = [render_parts(items) for items in groups]
            return prompts, [tokens(p) for p in prompts]

        prompts, counts = await asyncio.to_thread(build_chunks)
        write_json(output / 'receipt.json', {'mode': 'verbatim_chunks', 'chunks': len(prompts), 'input_tokens': counts})
        return prompts

    summarizer_model = copy(model)
    summarizer_model.summary_purpose = (
        'Recover a supported successful workflow'
        if instruction == SUCCESS
        else 'Describe observed problems; separate unverified suggestions'
    )
    maximum = min(12000, max(5000, 40000 // len(rows)))
    budgets = sorted({maximum, 5000, 3500, 2500}, reverse=True)
    for budget in budgets:
        compressed = [
            await evidence.summarize_row(
                summarizer_model,
                protocol + '\n' + public,
                row,
                output / f'target{budget}/sample{row["sample"]:02d}',
                tokens,
                budget,
            )
            for row in rows
        ]
        prompt = render(compressed)
        if tokens(prompt) <= input_limit:
            write_json(
                output / 'receipt.json',
                {'mode': 'summary', 'tokens': tokens(prompt), 'characters_per_trajectory': budget},
            )
            return prompt
    raise ValueError('Isolated reflection context exceeds token budget')


async def reflect_per_trajectory(model, phase_dir: Path, ids: list[str], output: Path) -> list[dict]:
    """Map-Reduce per-trajectory reflection with strict contract validation."""
    groups: dict[str, list[dict]] = {task: [] for task in ids}
    for sample in range(1, 9):
        for row in read_json(phase_dir / f'sample{sample:02d}.json'):
            groups[row['task_id']].append(row)
    raw = getattr(model, 'raw_reflection', False)
    conc = int(getattr(model, 'reflection_concurrency', 8))
    semaphore = Slots(
        'long_reflection' if raw else 'reflection',
        conc,
        maximum=2 if raw else max(16, conc),
    )
    contract = getattr(model, 'l1_environment_contract', None)
    benchmark = getattr(model, 'benchmark_name', None)

    def check_success(value):
        validate_success(value)
        validate_contract_strict(value, contract, is_success=True, benchmark=benchmark)

    def check_other(value):
        validate_other(value)
        validate_contract_strict(value, contract, is_success=False, benchmark=benchmark)

    async def prepare(task, rows):
        async with semaphore:
            folder = output / task.replace(':', '_')
            positive, other, provenance = operation_views(rows)
            write_json(folder / 'partition.json', {'method': 'per_trajectory_mapreduce', 'sources': provenance})
            prompts: dict[str, list] = {'success': [], 'other': []}
            for name, subset, instruction in (('success', positive, SUCCESS), ('other', other, OTHER)):
                for row in subset:
                    sample_idx = int(row['sample'])
                    try:
                        prompt = await build_context(model, [row], instruction, folder / f'{name}_s{sample_idx:02d}')
                        write_json(
                            folder / f'{name}_s{sample_idx:02d}_input.json',
                            {'sample': sample_idx, 'prompt': prompt},
                        )
                        prompts[name].append((sample_idx, prompt))
                    except (ValueError, ModelAttemptsExhausted) as error:
                        detail = getattr(error, 'details', {'last_error': str(error), 'sample': sample_idx})
                        write_json(folder / f'{name}_s{sample_idx:02d}_failed.json', detail)
                        if name == 'success' and not prompts['success'] and row is subset[-1]:
                            return task, folder, {'_reflection_failure': detail}
            return task, folder, prompts

    prepared = await asyncio.gather(*(prepare(task, rows) for task, rows in groups.items()))

    async def reflect_single(constrained, prompt, target, validator):
        if isinstance(prompt, list):
            parts = [
                await ask(constrained, part, target.with_name(f'{target.stem}_p{i:02d}.json'), validator)
                for i, part in enumerate(prompt, 1)
            ]
            if len(parts) == 1:
                write_json(target, parts[0])
                return parts[0]
            merge_inst = SUCCESS_MERGE if validator is check_success else OTHER_MERGE
            return await ask(constrained, merge_inst + '\n' + evidence.dump(parts), target, validator)
        return await ask(constrained, prompt, target, validator)

    async def one(task, folder, prompts):
        async with semaphore:
            try:
                if '_reflection_failure' in prompts:
                    return {'task_id': task, '_reflection_failure': prompts['_reflection_failure']}
                positive = None
                if prompts['success']:
                    constrained = copy(model)
                    constrained.response_format = success_format()
                    parts = []
                    for sample_idx, prompt in prompts['success']:
                        try:
                            part = await reflect_single(
                                constrained, prompt, folder / f'success_s{sample_idx:02d}.json', check_success
                            )
                            parts.append({'sample': sample_idx, **part})
                        except (ValueError, ModelAttemptsExhausted) as error:
                            detail = getattr(error, 'details', {'last_error': str(error), 'sample': sample_idx})
                            write_json(folder / f'success_s{sample_idx:02d}_failed.json', detail)
                    if not parts:
                        raise ValueError('All per-trajectory success reflections failed')
                    if len(parts) == 1:
                        positive = {k: parts[0][k] for k in ('applicability', 'steps', 'completion')}
                        write_json(folder / 'success.json', positive)
                    else:
                        positive = await ask(
                            constrained,
                            SUCCESS_MERGE + '\n' + evidence.dump(parts),
                            folder / 'success.json',
                            check_success,
                        )

                other = {'observed_problems': [], 'unverified_suggestions': []}
                if prompts['other']:
                    constrained = copy(model)
                    constrained.response_format = other_format()
                    parts = []
                    for sample_idx, prompt in prompts['other']:
                        try:
                            part = await reflect_single(
                                constrained, prompt, folder / f'other_s{sample_idx:02d}.json', check_other
                            )
                            parts.append({'sample': sample_idx, **part})
                        except (ValueError, ModelAttemptsExhausted) as error:
                            detail = getattr(error, 'details', {'last_error': str(error), 'sample': sample_idx})
                            write_json(folder / f'other_s{sample_idx:02d}_failed.json', detail)
                    if len(parts) == 1:
                        other = {k: parts[0][k] for k in ('observed_problems', 'unverified_suggestions')}
                        write_json(folder / 'other.json', other)
                    elif len(parts) > 1:
                        try:
                            other = await ask(
                                constrained,
                                OTHER_MERGE + '\n' + evidence.dump(parts),
                                folder / 'other.json',
                                check_other,
                            )
                        except (ValueError, ModelAttemptsExhausted) as error:
                            write_json(
                                folder / 'other_merge_failed.json',
                                getattr(error, 'details', {'last_error': str(error)}),
                            )
                            other = {
                                key: list(dict.fromkeys(note for part in parts for note in part[key]))[:8]
                                for key in other
                            }
                            write_json(folder / 'other.json', {'payload': other, 'merge': 'fallback_dedup_top8'})

                row = {
                    'task_id': task,
                    'reflection_format': REFLECTION_FORMAT,
                    'reflection_method': 'per_trajectory_mapreduce',
                    'evidence_policy': REFLECTION_FORMAT,
                    'applicability': positive['applicability'] if positive else 'No successful workflow observed',
                    'successful_procedure': {k: positive[k] for k in ('steps', 'completion')} if positive else None,
                    'other_reflection': other,
                    'comparisons': [{
                        'difference': 'Per-trajectory isolated success/other reflection + merge',
                        'lesson': 'Preserve contract-valid observed operations',
                    }],
                }
                write_json(folder / 'analysis.json', row)
                return row
            except (ValueError, ModelAttemptsExhausted) as error:
                detail = getattr(error, 'details', {'last_error': str(error), 'status': 'reflection_context_failure'})
                write_json(folder / 'failed.json', detail)
                return {'task_id': task, '_reflection_failure': detail}

    return await asyncio.gather(*(one(*item) for item in prepared))

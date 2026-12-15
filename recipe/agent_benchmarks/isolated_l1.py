import asyncio
from copy import copy, deepcopy
import json
import re

from layerevo.evolution import skill_reflection_compact as compact
from recipe.agent_benchmarks import reflection_evidence as base
from recipe.agent_benchmarks import reflection_evidence_v20 as summary
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
from recipe.agent_benchmarks.concurrency import Slots
from recipe.agent_benchmarks.provider import tokenizer
from recipe.agent_benchmarks.run_suite import ask, read, write

VERSION = 'isolated-success-v1'
SUCCESS = '''Summarize a reusable workflow using ONLY the supplied operations from
successful training attempts. Explicitly failed operations and model commentary have
been removed. A successful attempt does not prove that every remaining action was
necessary. Keep supported operations, their prerequisites and observed completion;
do not invent missing steps, APIs, searches or repairs to make the workflow complete.
Obey the supplied tool protocol. Generalize filenames, dates, sheet names and numerical
answers into roles; preserve real API names and operand/unit relationships.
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
MATERIALIZATION = '''Write one reusable skill for the approved operation using ONLY
the supplied success-only procedures and public tool protocol. Preserve supported
operations; do not invent APIs, concrete task answers or unsupported recovery methods.
Use roles or variables for entities. Recovery may describe observed checks, otherwise
state that no recovery was established. Return only {"edits":[{"rule_id":"target ID",
"skill":{"category":"general capability family","title":"...","applicability":"...",
"steps":["supported ordered operation"],"completion":"observable completion",
"recovery":"observed check or recovery not established"}}]}. No evidence/citation fields.'''
FAILURE_MATERIALIZATION = '''Write one reusable skill for the approved operation using
the supplied successful procedures, observed failure problems and public tool protocol.
Failed attempts can justify preventative checks and corrections to existing instructions,
even when no successful procedure was observed. Do not present failed operations as a
working solution. Separate observed errors from unverified suggestions: only describe a
repair as verified if the supplied evidence demonstrates it. A failed search does not
prove absence of data. Preserve useful successful behavior. Abstract task identities and
answer constants into roles; never invent tools. Return only {"edits":[{"rule_id":"target ID",
"skill":{"category":"general capability family","title":"...","applicability":"...",
"steps":["supported operation or preventative check"],"completion":"observable check",
"recovery":"evidence-supported precaution; state uncertainty when unverified"}}]}.
Do not write evidence/citation fields.'''


def failed_feedback(text):
    return bool(re.search(r'\b[A-Z]\w*(?:Error|Exception)\b|Traceback|\[no matches\]|'
                          r'\[empty file\]|\[(?:tool|read|grep|glob) error:|Tool execution error:', text))


def operation_views(rows):
    successful, other, provenance = [], [], []
    for row in rows:
        kept, excluded, indices = [], [], []
        observed_operations = 0
        for index, step in enumerate(row['steps'], 1):
            if not row['passed']:
                excluded.append(deepcopy(step))
                continue
            if 'environment_action' in step:
                # Native ALFWorld records plain commands, not tool-call JSON or code.
                observation = str(step.get('observation') or '').strip()
                if (step['environment_action'] is True and step.get('format_error') is False
                        and str(step.get('action') or '').strip() and observation
                        and not failed_feedback(observation)
                        and not re.search(r"nothing happens|invalid action|don't understand", observation, re.I)):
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
                    operation = {'action': json.dumps(call['function'], ensure_ascii=False),
                                 'observation': json.dumps(observed, ensure_ascii=False)}
                    if not observed.get('result') or failed_feedback(str(observed['result'])):
                        excluded.append(operation)
                    else:
                        kept.append(operation); indices.append(index)
                        observed_operations += 1
            elif isinstance(action, dict):
                # Free-form narration is not an executed operation. Keep only final answers.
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
                elif (len(row['steps']) == 1 and not str(step.get('observation') or '').strip()
                        and re.search(r'<answer>.*?</answer>', str(step['action']), re.I | re.S)):
                    # Single-turn no-tool reasoning benchmarks (e.g. DocVQA, LiveMathematicianBench).
                    kept.append({'action': str(step['action']),
                                 'observation': 'Single-turn response from a passed attempt'})
                    indices.append(index)
                    observed_operations += 1
                else:
                    # Without executed code or tool feedback, narration cannot establish an operation.
                    excluded.append(deepcopy(step))
        if not observed_operations:
            # Correct final text alone does not establish a reusable executed workflow.
            excluded.extend(kept)
            kept, indices = [], []
        common = {key: row[key] for key in ['sample', 'passed', 'initial_observation']}
        if '## Retrieved training cases' in common['initial_observation']:
            common['initial_observation'] = common['initial_observation'].split('## Retrieved training cases')[0].rstrip()
        if kept:
            successful.append({**common, 'steps': kept})
        if excluded:
            other.append({**common, 'steps': excluded})
        provenance.append({'sample': row['sample'], 'trajectory_passed': row['passed'],
                           'included_original_steps': sorted(set(indices)),
                           'included_operations': len(kept), 'other_operations': len(excluded)})
    return successful, other, provenance


def success_view(row):
    return {key: deepcopy(row[key]) for key in ['task_id', 'applicability', 'successful_procedure']}


def failure_aware_view(row):
    return {**success_view(row), 'other_reflection': deepcopy(row['other_reflection'])}


def without_citations(entries):
    return [{'id': row['id'], 'skill': deepcopy(row['skill'])} for row in entries]


def materialization_format(rule_id, records):
    result = compact.materialization_format(rule_id, records)
    edit = result['json_schema']['schema']['properties']['edits']['items']
    edit['properties'].pop('evidence')
    edit['required'].remove('evidence')
    return result


def with_sources(payload, records):
    result = deepcopy(payload)
    if set(result) != {'edits'} or not isinstance(result['edits'], list):
        raise ValueError('Return edits only')
    for edit in result['edits']:
        if set(edit) != {'rule_id', 'skill'}:
            raise ValueError('Return rule_id and skill only; do not write citations')
        # Compatibility metadata records the supplied context, not model-claimed support.
        edit['evidence'] = [{'task_id': row['task_id'], 'comparison_index': 0} for row in records]
    return result


async def context(model, rows, instruction, output):
    public = rows[0]['initial_observation']
    protocol = getattr(model, 'base_protocol', '')
    def render(attempts):
        return instruction + '\n' + base.dump({'tool_protocol': protocol,
            'public_task': public, 'attempts': attempts})
    full = render(base.attempts(rows))
    # Initialize transformers' lazy tokenizer once on the event-loop thread.
    encode = tokenizer().encode
    tokens = lambda text: len(encode(text))
    input_limit = getattr(model, 'reflection_input_tokens', base.INPUT_TOKENS)
    raw = getattr(model, 'raw_reflection', False)
    full_tokens = await asyncio.to_thread(tokens, full)
    if full_tokens <= input_limit and (raw or len(full) <= base.FULL_CHARACTERS):
        write(output/'receipt.json', {'mode': 'full', 'version': VERSION, 'tokens': full_tokens})
        return full
    if raw:
        def render_parts(parts):
            return instruction + '\nThis is a verbatim input fragment; do not invent missing links.\n' + base.dump({
                'tool_protocol': protocol, 'public_task': public, 'fragments': parts})
        def build_chunks():
            fragments = []
            for row in rows:
                def fits(items):
                    return tokens(render_parts([{**item, 'sample': row['sample'], 'passed': row['passed']}
                                                for item in items])) <= input_limit
                fragments.extend({**item, 'sample': row['sample'], 'passed': row['passed']}
                                 for item in base.raw_fragments(row, fits))
            groups = base.pack(fragments, lambda items: tokens(render_parts(items)) <= input_limit)
            prompts = [render_parts(items) for items in groups]
            return prompts, [tokens(p) for p in prompts]
        prompts, counts = await asyncio.to_thread(build_chunks)
        write(output/'receipt.json', {'mode': 'verbatim_chunks', 'version': VERSION,
            'chunks': len(prompts), 'input_tokens': counts, 'pre_summary': False})
        return prompts
    summarizer = getattr(model, 'summary_module', summary)
    summarizer_model = copy(model)
    summarizer_model.summary_purpose = ('Recover a supported successful workflow' if instruction == SUCCESS
                                        else 'Describe observed problems; separate unverified suggestions')
    maximum = getattr(summarizer, 'TRAJECTORY_CHARACTERS', min(12000, max(5000, 40000 // len(rows))))
    budgets = ([maximum, 24000, 16000] if hasattr(summarizer, 'MINIMUM_STEP_CHARACTERS')
               else sorted({maximum, 5000, 3500, 2500}, reverse=True))
    try:
        for budget in budgets:
            attempts = [await summarizer.summarize_row(summarizer_model, protocol+'\n'+public, row,
                output/f'target{budget}/sample{row["sample"]:02d}', tokens, budget) for row in rows]
            prompt = render(attempts)
            if tokens(prompt) <= input_limit:
                write(output/'receipt.json', {'mode': 'summary', 'version': VERSION,
                    'tokens': tokens(prompt), 'characters_per_trajectory': budget})
                return prompt
        raise ValueError('Isolated reflection context exceeds token budget')
    except (ValueError, ModelAttemptsExhausted) as error:
        if not getattr(summarizer, 'VERBATIM_FALLBACK', False):
            raise
        fallback = copy(model)
        fallback.raw_reflection = True
        prompts = await context(fallback, rows, instruction, output/'verbatim_fallback')
        write(output/'receipt.json', {'mode': 'verbatim_fallback', 'version': summarizer.VERSION,
            'reason': str(error), 'raw_trajectories_modified': False,
            'mechanical_truncation': False, 'summary_attempts_reset': False,
            'input_tokens': [tokens(p) for p in prompts] if isinstance(prompts, list) else [tokens(prompts)]})
        return prompts


def success_format():
    text = {'type': 'string', 'minLength': 1}
    return {'type': 'json_schema', 'json_schema': {'name': 'successful_workflow', 'strict': True,
        'schema': compact.obj({'applicability': text,
            'steps': {'type': 'array', 'items': text, 'minItems': 1, 'maxItems': 12}, 'completion': text})}}


def other_format():
    notes = {'type': 'array', 'items': {'type': 'string', 'minLength': 1}, 'maxItems': 8}
    return {'type': 'json_schema', 'json_schema': {'name': 'other_observations', 'strict': True,
        'schema': compact.obj({'observed_problems': notes, 'unverified_suggestions': notes})}}


def validate_success(value):
    if set(value) != {'applicability', 'steps', 'completion'}:
        raise ValueError('Return applicability, steps and completion only; no citations')
    if any(not isinstance(value[k], str) or not value[k].strip() for k in ['applicability', 'completion']):
        raise ValueError('Describe applicability and completion')
    if not isinstance(value['steps'], list) or not 1 <= len(value['steps']) <= 12 or any(
            not isinstance(s, str) or not s.strip() for s in value['steps']):
        raise ValueError('Return 1..12 observed operating steps')


def validate_other(value):
    if set(value) != {'observed_problems', 'unverified_suggestions'}:
        raise ValueError('Return observed_problems and unverified_suggestions only')
    if any(not isinstance(notes, list) or len(notes) > 8 or any(
            not isinstance(note, str) or not note.strip() for note in notes) for notes in value.values()):
        raise ValueError('Each part contains at most eight substantive notes')


SUCCESS_MERGE = (
    SUCCESS
    + '\nCombine these independently reflected single-trajectory successful workflows from the same task. '
      'Keep only recurring, contract-valid operations supported across trajectories; generalize task-specific '
      'years, filenames and constants into roles; never invent new tool or function names.'
)
OTHER_MERGE = (
    OTHER
    + '\nCombine these independently reflected single-trajectory failure/excluded notes from the same task. '
      'Deduplicate overlapping issues, prioritize recurrent concrete tool/execution problems, keep untested '
      'suggestions strictly separate, and never invent tools or conclude data is absent from failed searches.'
)


def _allowed_tool_names(contract):
    if not isinstance(contract, dict) or not isinstance(contract.get('tool_schemas'), list):
        return None
    names = set()
    for schema in contract['tool_schemas']:
        fn = schema.get('function') if isinstance(schema, dict) else None
        if isinstance(fn, dict) and fn.get('name'):
            names.add(str(fn['name']).lower())
    return names or None


def validate_against_contract(value, contract, *, is_success):
    if not isinstance(contract, dict):
        return
    allowed = _allowed_tool_names(contract)
    unavailable = str(contract.get('unavailable') or '').lower()
    if is_success:
        comp = str(value.get('completion') or '').lower()
        if re.search(r'\b(data does not exist|data is absent|verify absence|impossible task|no data available)\b', comp):
            raise ValueError('Success completion must not declare absence or an impossible task')
        body_texts = list(value.get('steps') or []) + [str(value.get('completion') or '')]
    else:
        body_texts = list(value.get('observed_problems') or []) + list(value.get('unverified_suggestions') or [])
    joined = '\n'.join(body_texts)
    if allowed is not None:
        # Catch hallucinated snake_case pseudo-tool calls like read_instrument(...) or {action: gparse_table_cell}.
        invented = set()
        for match in re.finditer(r'\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\s*\(', joined):
            name = match.group(1).lower()
            if name not in allowed:
                invented.add(name)
        for match in re.finditer(r'["\']?(?:action|tool|function)["\']?\s*[:=]\s*["\']?([a-z][a-z0-9]*(?:_[a-z0-9]+)+)', joined, re.I):
            name = match.group(1).lower()
            if name not in allowed:
                invented.add(name)
        if invented:
            raise ValueError(f'Hallucinated non-contract tool/function names: {sorted(invented)}; allowed tools: {sorted(allowed)}')
    if is_success and 'no web search' in unavailable:
        for step in value.get('steps') or []:
            low = step.lower()
            if 'calculator' in unavailable and re.search(r'\b(use|call|run|invoke)\s+(a\s+)?(python|calculator|shell|bash)\b', low):
                raise ValueError('Success step references unavailable tool forbidden by environment contract')


async def reflect_per_trajectory(model, phase, ids, output):
    """v2.9 Map-Reduce reflection: reflect each trajectory individually (preserving full-context
    trigger threshold; summarize only if a single trajectory exceeds it), then merge per-task
    success reflections and failure/other reflections separately."""
    groups = {task: [] for task in ids}
    for sample in range(1, 9):
        for row in read(phase/f'sample{sample:02d}.json'):
            groups[row['task_id']].append(row)
    raw = getattr(model, 'raw_reflection', False)
    semaphore = Slots('long_reflection' if raw else 'reflection',
        getattr(model, 'reflection_concurrency', 8), maximum=2 if raw else 16)
    contract = getattr(model, 'l1_environment_contract', None)

    def check_success(value):
        validate_success(value)
        validate_against_contract(value, contract, is_success=True)

    def check_other(value):
        validate_other(value)
        validate_against_contract(value, contract, is_success=False)

    async def prepare(task, rows):
        async with semaphore:
            folder = output/task.replace(':', '_')
            positive, other, provenance = operation_views(rows)
            write(folder/'partition.json', {'version': 'per-trajectory-mapreduce-v29', 'sources': provenance})
            prompts = {'success': [], 'other': []}
            for name, subset, instruction in [('success', positive, SUCCESS), ('other', other, OTHER)]:
                for row in subset:
                    sample_idx = int(row['sample'])
                    try:
                        prompt = await context(model, [row], instruction, folder/f'{name}_s{sample_idx:02d}')
                        write(folder/f'{name}_s{sample_idx:02d}_input.json',
                              {'version': 'per-trajectory-mapreduce-v29', 'sample': sample_idx, 'prompt': prompt})
                        prompts[name].append((sample_idx, prompt))
                    except (ValueError, ModelAttemptsExhausted) as error:
                        detail = getattr(error, 'details', {'last_error': str(error), 'sample': sample_idx})
                        write(folder/f'{name}_s{sample_idx:02d}_failed.json', detail)
                        if name == 'success' and not prompts['success'] and row is subset[-1]:
                            return task, folder, {'_reflection_failure': detail}
            return task, folder, prompts

    prepared = await asyncio.gather(*(prepare(task, rows) for task, rows in groups.items()))

    async def reflect_single(constrained, prompt, target, validator):
        if isinstance(prompt, list):
            parts = [await ask(constrained, part, target.with_name(f'{target.stem}_p{i:02d}.json'), validator)
                     for i, part in enumerate(prompt, 1)]
            if len(parts) == 1:
                write(target, parts[0])
                return parts[0]
            merge_inst = SUCCESS_MERGE if validator is check_success else OTHER_MERGE
            combined = merge_inst + '\n' + base.dump(parts)
            return await ask(constrained, combined, target, validator)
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
                                constrained, prompt, folder/f'success_s{sample_idx:02d}.json', check_success)
                            parts.append({'sample': sample_idx, **part})
                        except (ValueError, ModelAttemptsExhausted) as error:
                            detail = getattr(error, 'details', {'last_error': str(error), 'sample': sample_idx})
                            write(folder/f'success_s{sample_idx:02d}_failed.json', detail)
                    if not parts:
                        raise ValueError('All per-trajectory success reflections failed')
                    if len(parts) == 1:
                        positive = {k: parts[0][k] for k in ['applicability', 'steps', 'completion']}
                        write(folder/'success.json', positive)
                    else:
                        combined = SUCCESS_MERGE + '\n' + base.dump(parts)
                        positive = await ask(constrained, combined, folder/'success.json', check_success)

                other = {'observed_problems': [], 'unverified_suggestions': []}
                if prompts['other']:
                    constrained = copy(model)
                    constrained.response_format = other_format()
                    parts = []
                    for sample_idx, prompt in prompts['other']:
                        try:
                            part = await reflect_single(
                                constrained, prompt, folder/f'other_s{sample_idx:02d}.json', check_other)
                            parts.append({'sample': sample_idx, **part})
                        except (ValueError, ModelAttemptsExhausted) as error:
                            detail = getattr(error, 'details', {'last_error': str(error), 'sample': sample_idx})
                            write(folder/f'other_s{sample_idx:02d}_failed.json', detail)
                    if len(parts) == 1:
                        other = {k: parts[0][k] for k in ['observed_problems', 'unverified_suggestions']}
                        write(folder/'other.json', other)
                    elif len(parts) > 1:
                        try:
                            combined = OTHER_MERGE + '\n' + base.dump(parts)
                            other = await ask(constrained, combined, folder/'other.json', check_other)
                        except (ValueError, ModelAttemptsExhausted) as error:
                            write(folder/'other_merge_failed.json', getattr(error, 'details', {'last_error': str(error)}))
                            other = {key: list(dict.fromkeys(note for part in parts for note in part[key]))[:8]
                                     for key in other}
                            write(folder/'other.json', {'payload': other, 'merge': 'fallback_dedup_top8'})

                row = {
                    'task_id': task,
                    'reflection_format': VERSION,
                    'reflection_method': 'per-trajectory-mapreduce-v29',
                    'evidence_policy': VERSION,
                    'applicability': positive['applicability'] if positive else 'No successful workflow observed',
                    'successful_procedure': {k: positive[k] for k in ['steps', 'completion']} if positive else None,
                    'other_reflection': other,
                    'comparisons': [{'difference': 'Per-trajectory isolated success/other reflection + merge',
                                     'lesson': 'Preserve contract-valid observed operations'}],
                }
                write(folder/'analysis.json', row)
                return row
            except (ValueError, ModelAttemptsExhausted) as error:
                detail = getattr(error, 'details', {'last_error': str(error), 'status': 'reflection_context_failure'})
                write(folder/'failed.json', detail)
                return {'task_id': task, '_reflection_failure': detail}

    return await asyncio.gather(*(one(*item) for item in prepared))


async def reflect(model, phase, ids, output):
    groups = {task: [] for task in ids}
    for sample in range(1, 9):
        for row in read(phase/f'sample{sample:02d}.json'):
            groups[row['task_id']].append(row)
    raw = getattr(model, 'raw_reflection', False)
    semaphore = Slots('long_reflection' if raw else 'reflection',
        getattr(model, 'reflection_concurrency', 8), maximum=2 if raw else 16)
    async def prepare(task, rows):
        async with semaphore:
            folder = output/task.replace(':', '_')
            positive, other, provenance = operation_views(rows)
            write(folder/'partition.json', {'version': VERSION, 'sources': provenance})
            prompts = {}
            for name, subset, instruction in [('success', positive, SUCCESS), ('other', other, OTHER)]:
                if subset:
                    try:
                        prompts[name] = await context(model, subset, instruction, folder/name)
                        write(folder/f'{name}_input.json', {'version': VERSION, 'prompt': prompts[name]})
                    except (ValueError, ModelAttemptsExhausted) as error:
                        detail = getattr(error, 'details', {'last_error': str(error)})
                        write(folder/f'{name}_failed.json', detail)
                        if name == 'success':
                            return task, folder, {'_reflection_failure': detail}
            return task, folder, prompts
    prepared = await asyncio.gather(*(prepare(task, rows) for task, rows in groups.items()))
    async def one(task, folder, prompts):
        async with semaphore:
            try:
                if '_reflection_failure' in prompts:
                    return {'task_id': task, '_reflection_failure': prompts['_reflection_failure']}
                positive = None
                if 'success' in prompts:
                    constrained = copy(model); constrained.response_format = success_format()
                    inputs = prompts['success']
                    if isinstance(inputs, list):
                        parts = [await ask(constrained, prompt, folder/f'success_part{i:02d}.json', validate_success)
                                 for i, prompt in enumerate(inputs, 1)]
                        combined = (SUCCESS+'\nCombine these independently reflected success-only fragments. '
                                    'Preserve supported order; do not invent links or recovery.\n'+base.dump(parts))
                        if len(tokenizer().encode(combined)) > getattr(model, 'reflection_input_tokens', base.INPUT_TOKENS):
                            raise ValueError('Success reflection merge exceeds context; no fragments were omitted')
                        positive = await ask(constrained, combined, folder/'success.json', validate_success)
                    else:
                        positive = await ask(constrained, inputs, folder/'success.json', validate_success)
                other = {'observed_problems': [], 'unverified_suggestions': []}
                if 'other' in prompts:
                    constrained = copy(model); constrained.response_format = other_format()
                    try:
                        inputs = prompts['other']
                        if isinstance(inputs, list):
                            parts = [await ask(constrained, prompt, folder/f'other_part{i:02d}.json', validate_other)
                                     for i, prompt in enumerate(inputs, 1)]
                            other = {key: list(dict.fromkeys(note for part in parts for note in part[key]))
                                     for key in other}
                            write(folder/'other.json', {'payload': other, 'merge': 'program deduplication; all chunk notes retained'})
                        else:
                            other = await ask(constrained, inputs, folder/'other.json', validate_other)
                    except ModelAttemptsExhausted as error:
                        write(folder/'other_failed.json', error.details)
                row = {'task_id': task, 'reflection_format': VERSION, 'evidence_policy': VERSION,
                    'applicability': positive['applicability'] if positive else 'No successful workflow observed',
                    'successful_procedure': {k: positive[k] for k in ['steps', 'completion']} if positive else None,
                    'other_reflection': other,
                    'comparisons': [{'difference': 'Success-only input context', 'lesson': 'Preserve observed operations'}]}
                write(folder/'analysis.json', row)
                return row
            except (ValueError, ModelAttemptsExhausted) as error:
                detail = getattr(error, 'details', {'last_error': str(error), 'status': 'reflection_context_failure'})
                write(folder/'failed.json', detail)
                return {'task_id': task, '_reflection_failure': detail}
    return await asyncio.gather(*(one(*item) for item in prepared))


async def evolve(layer, model, insights, output, current=None, experience_epoch=None):
    from recipe.alfworld import memory_l1
    include_failures = getattr(model, 'skill_uses_failure_lessons', False)
    model.require_success_evidence = not include_failures
    model.isolated_success_context = True
    if include_failures:
        insights = [{**row, 'skill_uses_failure_lessons': True} for row in insights]
    return await memory_l1.evolve(layer, model, insights, output, current=current,
                                 experience_epoch=experience_epoch)

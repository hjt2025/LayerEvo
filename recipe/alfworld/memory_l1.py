"""Adapt generic procedure reflection and experience organization to ALFWorld."""

import asyncio
from copy import copy
import json
import re

from layerevo.evolution import skill_memory
from layerevo.evolution.skill_reflection import reflection_format
from recipe.alfworld import arms, structured_l1
from recipe.agent_benchmarks.officeqa_l1_rules import validate_plan, validate_review
from recipe.agent_benchmarks.run_suite import ask, read, write
from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted


def reflector(**kwargs):
    model = arms.ModelSelfReflector(**kwargs)
    model.reflection_system_prompt = ('Reply with one valid JSON object. Preserve evidence-backed '
        'procedures, required fields and applicability conditions. Use concise but complete steps.')
    return model


def evidence_reflector(model, records):
    constrained = copy(model)
    constrained.response_format = reflection_format(records)
    return constrained


def validate_reflection(value, records):
    expected = {'diagnosis', 'reusable_rules', 'comparisons', 'task_pattern', 'procedure'}
    if set(value) != expected:
        raise ValueError('Return paired analysis, task_pattern and full procedure')
    structured_l1.validate_contrasts({key: value[key] for key in ('diagnosis', 'reusable_rules', 'comparisons')}, records)
    if not isinstance(value['task_pattern'], str) or not value['task_pattern'].strip():
        raise ValueError('Describe the abstract task pattern')
    proc = value['procedure']
    if not isinstance(proc, dict) or set(proc) != {'applicability', 'steps', 'completion', 'recovery', 'status', 'success_sample', 'evidence_steps'}:
        raise ValueError('Return the full evidence-backed procedure schema')
    if any(not isinstance(proc[key], str) or not proc[key].strip() for key in ('applicability', 'completion', 'recovery')):
        raise ValueError('Procedure needs conditions, completion and recovery')
    if not isinstance(proc['steps'], list) or not 1 <= len(proc['steps']) <= 8 or any(not isinstance(step, str) or not step.strip() for step in proc['steps']):
        raise ValueError('Return ordered reusable procedure steps')
    successes = {row['sample']: row for row in records if row['passed']}
    if not successes:
        if proc['status'] != 'hypothesis' or proc['success_sample'] is not None or proc['evidence_steps'] != []:
            raise ValueError('All-failure procedures must be marked as hypotheses')
        return
    sample = proc['success_sample']
    if proc['status'] != 'observed_success' or type(sample) is not int or sample not in successes:
        raise ValueError('Cite an actual successful sample')
    steps = proc['evidence_steps']
    if not isinstance(steps, list) or not steps or any(type(step) is not int or not 1 <= step <= len(successes[sample]['steps']) for step in steps):
        raise ValueError('Procedure evidence must cite real successful steps')


async def analyses(reflector, phase, output, task_ids=None, skip_exhausted=False):
    groups = arms.training_evidence(phase) if task_ids is None else arms.training_evidence(phase, task_ids=task_ids)
    semaphore = asyncio.Semaphore(8)
    async def one(task_id, records):
        folder = phase / 'tasks' / task_id.replace(':', '_') / 'sample01'
        initial = read(folder / 'initial_observation.json')
        limit = 360
        while True:
            evidence = [{**row, 'steps': [{'step': i, 'action': step['action'][:limit],
                          'observation': step['observation'][:limit]} for i, step in enumerate(row['steps'], 1)]}
                        for row in records]
            prompt = skill_memory.REFLECTION + '\nComparison schema:\n' + (
                '{"success_sample":1,"failure_sample":2,"success_step":5,"failure_step":4,'
                '"difference":"observed divergence","lesson":"bounded reusable procedure"}')
            prompt += '\nPublic task context and attempts:\n' + json.dumps({'initial_observation': initial['observation'], 'attempts': evidence})
            if len(arms.tokenizer().encode(prompt)) <= 23500:
                break
            limit //= 2
            if limit < 24:
                raise ValueError('Task reflection exceeds context budget')
        async with semaphore:
            try:
                value = await ask(evidence_reflector(reflector, records), prompt, output / f'{task_id.replace(":", "_")}.json',
                                  lambda v: validate_reflection(v, records))
            except ModelAttemptsExhausted as error:
                if not skip_exhausted:
                    raise
                write(output / 'skipped' / f'{task_id.replace(":", "_")}.json',
                    {'task_id': task_id, 'skipped': True, 'reason': 'reflection_model_attempt_limit',
                     'failed_step': error.details})
                return None
        return {'task_id': task_id, **value}
    return [row for row in await asyncio.gather(*(one(task, rows) for task, rows in groups.items()))
            if row is not None]


def memory_index(records):
    result = []
    for row in records:
        if row.get('reflection_format') == 'isolated-success-v1':
            procedure = row['successful_procedure']
            item = {'id': row['task_id'], 'epoch': row['epoch'], 'pattern': row['applicability'],
                'steps': procedure['steps'] if procedure else [],
                'completion': procedure['completion'] if procedure else None}
            if row.get('skill_uses_failure_lessons'):
                item['observed_problems'] = row['other_reflection']['observed_problems']
            result.append(item)
            continue
        if row.get('reflection_format') == 'compact-v1':
            procedure = row['successful_procedure']
            result.append({'id': row['task_id'], 'epoch': row['epoch'], 'pattern': row['applicability'],
                'status': 'observed_success' if procedure else 'hypothesis',
                'steps': procedure['steps'] if procedure else [],
                'completion': procedure['completion'] if procedure else None,
                'success_evidence': procedure['evidence'] if procedure else None,
                'failure_lessons': row['failure_lessons']})
            continue
        result.extend([{'id': row['task_id'], 'epoch': row['epoch'], 'pattern': row['task_pattern'],
             'status': row['procedure']['status'], 'steps': list(row['procedure']['steps']),
             'lesson': row['comparisons'][0]['lesson']}])
    return result


def experience_view(row):
    if row.get('reflection_format') == 'isolated-success-v1':
        from recipe.agent_benchmarks.isolated_l1 import success_view, failure_aware_view
        return failure_aware_view(row) if row.get('skill_uses_failure_lessons') else success_view(row)
    if row.get('evidence_policy') == 'successful-procedure-v2.0':
        from layerevo.evolution.success_evidence import view
        return view(row)
    if row.get('reflection_format') == 'compact-v1':
        from layerevo.evolution.skill_reflection_compact import record_view
        return record_view(row)
    return row


def organization_batches(items, instruction):
    batches, batch = [], []
    for item in items:
        proposed = batch + [item]
        if len(arms.tokenizer().encode(instruction + '\n' + json.dumps(proposed))) > 23500:
            if not batch:
                raise ValueError('One complete memory item exceeds the organization context budget')
            batches.append(batch)
            batch = []
            if len(arms.tokenizer().encode(instruction + '\n' + json.dumps([item]))) > 23500:
                raise ValueError('One complete memory item exceeds the organization context budget')
        batch.append(item)
    if batch:
        batches.append(batch)
    return batches


async def organize_memory(reflector, records, output):
    index = memory_index(records)
    extra = getattr(reflector, 'l1_method_instructions', '')
    instruction = skill_memory.ORGANIZATION + ('\n' + extra if extra else '')
    merge_instruction = skill_memory.ORGANIZATION_MERGE + ('\n' + extra if extra else '')
    batches = organization_batches(index, instruction)
    if not batches:
        raise ValueError('Skill organization requires training experience records')
    by_id = {row['task_id']: row for row in records}
    semaphore = asyncio.Semaphore(8)
    repair_coverage = getattr(reflector, 'repair_outline_coverage', False)

    def constrained_model(subset):
        if not getattr(reflector, 'structured_skill_edits', False):
            return reflector
        constrained = copy(reflector)
        constrained.response_format = skill_memory.outline_format(subset)
        return constrained

    async def organize(prompt, subset, path):
        outline = await ask(constrained_model(subset), prompt, path,
            lambda v: skill_memory.validate_outline(v, subset, require_coverage=not repair_coverage))
        if not repair_coverage:
            return outline
        covered = {ref for section in outline['sections'] for ref in section['record_ids']}
        missing = {row['task_id'] for row in subset} - covered
        instruction = ('Assign each missing experience to one existing capability section by its zero-based index. '
            'Preserve existing sections and assignments. Return assignments only. Use null when classification '
            'is uncertain; such experiences remain available for later skill planning.\nSections:\n' +
            json.dumps([{'index': i, 'name': s['name'], 'scope': s['scope']}
                        for i, s in enumerate(outline['sections'])]))
        pending = memory_index([row for row in subset if row['task_id'] in missing])
        for index, group in enumerate(organization_batches(pending, instruction), 1):
            refs = {row['id'] for row in group}
            classifier = copy(reflector)
            classifier.response_format = skill_memory.coverage_format(refs, len(outline['sections']))
            try:
                value = await ask(classifier, instruction + '\nMissing experiences:\n' + json.dumps(group),
                    path.with_name(f'{path.stem}_coverage{index:02d}.json'),
                    lambda v: skill_memory.apply_coverage(outline, v, refs))
            except ModelAttemptsExhausted:
                value = {'assignments': {ref: None for ref in refs}}
            outline = skill_memory.apply_coverage(outline, value, refs)
        skill_memory.validate_outline(outline, subset, allow_unassigned=True)
        write(path.with_name(path.stem + '_covered.json'), outline)
        return outline

    async def organize_batch(number, batch):
        subset = [by_id[row['id']] for row in batch]
        path = output / ('memory_outline.json' if len(batches) == 1 else f'memory_outline_batch{number:02d}.json')
        async with semaphore:
            return await organize(instruction + '\n' + json.dumps(batch), subset, path)

    outlines = await asyncio.gather(*(organize_batch(i, batch) for i, batch in enumerate(batches, 1)))
    level = 0
    while len(outlines) > 1:
        level += 1
        groups = organization_batches(outlines, merge_instruction)
        if len(groups) == len(outlines):
            raise ValueError('Partial outlines cannot be merged within the organization context budget')
        merged = []
        for number, group in enumerate(groups, 1):
            if len(group) == 1:
                merged.append(group[0])
                continue
            ids = {key for outline in group for section in outline['sections'] for key in section['record_ids']}
            ids.update(key for outline in group for key in outline.get('unassigned_record_ids', []))
            subset = [row for row in records if row['task_id'] in ids]
            path = output / ('memory_outline.json' if len(groups) == 1
                             else f'memory_outline_merge{level:02d}_{number:02d}.json')
            value = await organize(merge_instruction + '\n' + json.dumps(group), subset, path)
            merged.append(value)
        outlines = merged
    write(output / 'memory_organization.json', {'records': len(records), 'batches': len(batches),
        'max_input_tokens': 23500, 'field_truncation': False, 'merge_levels': level,
        'longest_step_characters': max((len(step) for row in index for step in row['steps']), default=0)})
    return outlines[0]


def render_runtime(entries):
    runtime = structured_l1.render(entries)
    if re.search(r'\bm\d{4}\b', runtime):
        raise ValueError('Memory references belong in evidence metadata, not runtime skill text; remove them from all skill fields')
    return runtime


async def evolve(layer, reflector, insights, output, current=None, experience_epoch=None):
    if layer != 'L1':
        raise ValueError('Procedure memory optimizer supports L1')
    max_characters = getattr(reflector, 'max_skill_characters', 12000)
    previous = read(current['skill_memory_path']) if current.get('skill_memory_path') else []
    epoch = experience_epoch if experience_epoch is not None else max((row['epoch'] for row in previous), default=0) + 1
    if type(epoch) is not int or epoch < max((row['epoch'] for row in previous), default=1):
        raise ValueError('Experience epoch must preserve memory chronology')
    records = skill_memory.merge_experiences(previous, insights, epoch)
    bank = output / 'experience_memory.json'
    write(bank, records)
    success_only = getattr(reflector, 'require_success_evidence', False)
    isolated = getattr(reflector, 'isolated_success_context', False)
    include_failures = getattr(reflector, 'skill_uses_failure_lessons', False)
    if isolated:
        from recipe.agent_benchmarks import isolated_l1
        if any(row.get('reflection_format') != isolated_l1.VERSION for row in records):
            raise ValueError('Isolated reflection requires a separate memory; do not reuse mixed-context experiences')
        if any(bool(row.get('skill_uses_failure_lessons')) != include_failures for row in records):
            raise ValueError('Failure-aware skill generation requires a separate memory policy')
    if success_only:
        from layerevo.evolution import success_evidence
        if not any(row.get('successful_procedure') for row in insights):
            write(output / 'skill_update.json', {'skipped': True, 'reason': 'no_observed_success',
                'experience_preserved': True, 'memory_records': len(records)})
            return {**current, 'skill_memory_path': str(bank.resolve())}
        records = success_evidence.eligible(records)
    outline = await organize_memory(reflector, records, output)
    original = current['skill_entries']
    contract = getattr(reflector, 'base_protocol', None)
    if contract is None:
        contract = arms.system_prompt(include_initial_skill=not current.get('omit_initial_skill', False))
    context = {'outline': outline,
               'current_skills': isolated_l1.without_citations(original) if isolated else original,
               'base_protocol': contract,
               'runtime_budget': {'maximum_characters': max_characters,
                                  'current_characters': len(render_runtime(original))},
               'fixed_workflow': current['workflow']}
    if len(arms.tokenizer().encode(json.dumps(context))) > 20000:
        raise ValueError('Skill planning context exceeds reserved budget')
    by_id = {row['task_id']: row for row in records}
    allow_no_op = getattr(reflector, 'allow_no_op', True)
    planning = skill_memory.PLANNING
    if getattr(reflector, 'max_skill_actions', None) is not None:
        planning += f'\nFor this method propose at most {reflector.max_skill_actions} action; preserve unrelated rules.'
    if isolated and include_failures:
        planning += ('\nBoth successful procedures and observed failure problems are eligible. '
                     'Use failures to correct rules and add preventative checks, including all-failure '
                     'experiences. Never treat an unverified suggestion as a demonstrated solution. '
                     'Memory IDs select actual input records, not claims of successful execution.')
    elif isolated:
        planning += ('\nAll supplied procedures were summarized in a separate success-only context. '
                     'Failure notes are stored separately and are not available for formal skill generation. '
                     'Memory IDs select input records only; do not write evidence or step citations.')
    elif success_only:
        planning += ('\nOnly supplied observed-success experiences are eligible for formal skills. '
                     'Every add/modify must preserve a cited successful procedure. '
                     'Unverified failure corrections are withheld, not executable recovery rules.')
    if getattr(reflector, 'repair_outline_coverage', False):
        planning += ('\nUnassigned_record_ids are retained experiences with uncertain categorization, '
                     'not discarded evidence. You may cite these IDs and inspect their full experiences; '
                     'do not infer a capability or operation merely from an unassigned label.')
    if not allow_no_op:
        planning = planning.replace('add/modify/delete/no_op', 'add/modify/delete').replace(
            'add|modify|delete|no_op', 'add|modify|delete')
        planning += '\nEvery update must propose an evidence-supported add, modify or delete. No no_op actions are allowed.'
    def validate(value):
        validate_plan(value, original)
        if len(value['actions']) > getattr(reflector, 'max_skill_actions', len(value['actions'])):
            raise ValueError('Propose only one focused skill operation for this update')
        if not allow_no_op and any(action['action'] == 'no_op' for action in value['actions']):
            raise ValueError('no_op is disabled; choose evidence-supported add, modify or delete')
        for action in value['actions']:
            if action['action'] in {'add', 'modify'}:
                refs = re.findall(r'\bm\d{4}\b', action['reason'])
                if not refs or len(set(refs)) > 4 or any(ref not in by_id for ref in refs):
                    raise ValueError('Add/modify reason must identify one to four actual memory record IDs')
    correction = []
    plan_model = reflector
    if getattr(reflector, 'structured_skill_edits', False):
        from layerevo.evolution.skill_reflection_compact import planning_format, materialization_format
        plan_model = copy(reflector)
        plan_model.response_format = planning_format(original)
    edit_limit = getattr(reflector, 'max_evolution_attempts', 8)
    for attempt in range(1, edit_limit + 1):
        folder = output / f'edit_attempt{attempt:02d}'
        failed = folder / 'materialization_failed.json'
        if failed.exists():
            correction = read(failed)['conflicts']
            continue
        plan = await ask(plan_model, planning + '\n' + json.dumps(context)
                         + '\nPrevious conflicts:\n' + json.dumps(correction), folder / 'plan.json', validate)
        edits = []
        materialization_failed = False
        for action in plan['actions']:
            if action['action'] not in {'add', 'modify'}:
                continue
            refs = list(dict.fromkeys(re.findall(r'\bm\d{4}\b', action['reason'])))
            retrieved = [by_id[ref] for ref in refs]
            target = [row for row in original if row['id'] == action['rule_id']]
            material_context = {'operation': action,
                'existing_target': isolated_l1.without_citations(target) if isolated else target,
                'full_experiences': [experience_view(row) for row in retrieved], 'base_protocol': contract}
            if not isolated:
                material_context['evidence_reference_indices'] = {
                    row['task_id']: list(range(len(row['comparisons']))) for row in retrieved}
            prompt = ((isolated_l1.FAILURE_MATERIALIZATION if include_failures else isolated_l1.MATERIALIZATION)
                      if isolated else skill_memory.MATERIALIZATION)
            prompt += '\n' + json.dumps(material_context)
            if success_only and not isolated:
                prompt += ('\nFor v2.0 records, comparison_index 0 ALWAYS refers to successful_procedure. '
                    'Index i>=1 refers to paired failure_lessons[i-1]. Each skill MUST cite index 0 '
                    'of a supplied observed-success experience and preserve that complete workflow. '
                    'Failure lessons may add bounded precautions, never establish that data is absent '
                    'or that a task is impossible merely because a search failed.')
            elif not isolated and any(row.get('reflection_format') == 'compact-v1' for row in retrieved):
                prompt += ('\nFor compact records, comparison_index i refers to failure_lessons[i]. '
                    'If failure_lessons is empty, index 0 refers to successful_procedure. '
                    'Preserve the complete successful procedure when present. A null successful_procedure '
                    'means no successful workflow was observed; keep unsupported corrections hypothetical.')
            if len(arms.tokenizer().encode(prompt)) > 23500:
                raise ValueError('Retrieve fewer relevant memory records for one skill')
            leaf_plan = {'actions': [action], 'rationale': plan['rationale']}
            def validate_materialization(value):
                if isolated:
                    value = isolated_l1.with_sources(value, retrieved)
                entries = structured_l1.apply_entries(original, leaf_plan, value, retrieved,
                                                       generic=True, check_library=False, max_characters=max_characters)
                if success_only:
                    success_evidence.validate_references(value['edits'], retrieved)
                render_runtime(entries)
            materializer = reflector
            if getattr(reflector, 'structured_skill_edits', False):
                materializer = copy(reflector)
                format_builder = isolated_l1.materialization_format if isolated else materialization_format
                materializer.response_format = format_builder(action['rule_id'], retrieved)
            try:
                payload = await ask(materializer, prompt, folder / f"skill_{action['rule_id']}.json",
                    validate_materialization)
            except RuntimeError as error:
                if str(error) != 'Model did not produce a valid evolution proposal; resume from cached trajectories':
                    raise
                retry = folder / f"skill_{action['rule_id']}_retry.json"
                detail = read(retry).get('error', str(error)) if retry.exists() else str(error)
                correction = [{'rule_ids': [action['rule_id']], 'reason':
                    'The planned skill could not pass materialization validation: ' + detail
                    + '. Replan the update instead of repeating this operation. Respect the runtime '
                      'budget by modifying, merging or deleting existing content when needed.'}]
                write(failed, {'conflicts': correction, 'failed_operation': action})
                materialization_failed = True
                break
            edits.extend((isolated_l1.with_sources(payload, retrieved) if isolated else payload)['edits'])
        if materialization_failed:
            continue
        payload = {'edits': edits}
        try:
            candidate = structured_l1.apply_entries(original, plan, payload, records, generic=True,
                max_characters=max_characters)
            if success_only:
                success_evidence.validate_references(candidate, records)
        except ValueError as error:
            correction = [{'rule_ids': [action['rule_id'] for action in plan['actions']],
                'reason': 'The complete update plan failed validation: ' + str(error)
                          + '. Replan the combined add/modify/delete operations.'}]
            write(failed, {'conflicts': correction, 'phase': 'complete_library_validation'})
            continue
        runtime = render_runtime(candidate)
        review_data = {'rules': isolated_l1.without_citations(candidate) if isolated else candidate,
                       'outline': outline, 'base_protocol': contract,
                       'evidence': [experience_view(by_id[ref]) for ref in sorted({e['task_id'] for r in candidate for e in r['evidence']})]}
        if getattr(reflector, 'generalization_contract', None) is not None:
            changed_ids = {action['rule_id'] for action in plan['actions']}
            previous_rules = [row for row in original if row['id'] in changed_ids]
            review_data['previous_changed_rules'] = isolated_l1.without_citations(previous_rules) if isolated else previous_rules
        limit = 500
        def shorten(value):
            if isinstance(value, str):
                return value[:limit]
            if isinstance(value, list):
                return [shorten(item) for item in value]
            if isinstance(value, dict):
                return {key: shorten(item) for key, item in value.items()}
            return value
        while True:
            evidence_view = review_data if isolated else {**review_data, 'evidence': shorten(review_data['evidence'])}
            review_limit = getattr(reflector, 'reflection_input_tokens', 22000) if isolated else 22000
            if len(arms.tokenizer().encode(json.dumps(evidence_view))) <= review_limit:
                break
            if isolated:
                raise ModelAttemptsExhausted({'path': str((folder/'review.json').resolve()),
                    'status': 'full_context_too_large', 'attempts': 0,
                    'last_error': 'Complete success-only review exceeds context; no evidence was truncated'})
            limit //= 2
            if limit < 40:
                raise ValueError('Review cannot fit all cited records in context')
        review_prompt = ('Audit the skill library for contradictions, unsupported claims, '
            'lost successful procedures, coverage gaps and unjustified termination. Check cited evidence '
            'against the supplied experiences. Return {"consistent":true,"conflicts":[]} or '
            '{"consistent":false,"conflicts":[{"rule_ids":["r001"],"reason":"..."}]}.\n')
        if isolated and include_failures:
            review_prompt += ('Both successful procedures and failure observations are supplied. '
                              'Failure-supported precautions and contract-supported corrections are allowed. '
                              'Reject invented tools, data-absence claims based on a failed search and '
                              'unverified repairs presented as demonstrated success.\n')
        elif isolated:
            review_prompt += ('Only success-only procedures and the tool protocol are supplied. '
                              'Check the operations themselves; do not request citations or infer recovery.\n')
        elif success_only:
            review_prompt += ('Each skill must cite comparison_index 0 of an observed successful_procedure. '
                              'Do not approve a guessed recovery or a data-absence conclusion based only on failed searches.\n')
        review_prompt += getattr(reflector, 'skill_review_instructions', '')
        review = await ask(reflector, review_prompt
            + json.dumps(evidence_view), folder / 'review.json', lambda v: validate_review(v, candidate))
        if review['consistent']:
            write(output / 'skill_update.json', {'plan': plan, 'entries': candidate, 'review': review})
            return {**current, 'skills': runtime, 'skill_entries': candidate, 'skill_memory_path': str(bank.resolve())}
        correction = review['conflicts']
    if hasattr(reflector, 'max_evolution_attempts'):
        from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
        raise ModelAttemptsExhausted({'path': str((output / 'skill_update.json').resolve()),
            'limit': edit_limit, 'attempts': edit_limit, 'status': 'exhausted',
            'last_error': 'Procedure skill library failed review', 'conflicts': correction})
    raise RuntimeError('Procedure skill library failed review')

from copy import deepcopy
from types import SimpleNamespace

import pytest

from layerevo.evolution import skill_handbook
from recipe.alfworld import handbook_l1, run_handbook_l1
from recipe.agent_benchmarks.run_suite import read, write


def test_handbook_reflection_exhaustion_skips_only_failed_task(tmp_path, monkeypatch):
    import asyncio
    from recipe.agent_benchmarks.bounded_retry import ModelAttemptsExhausted
    memory = handbook_l1.memory_l1
    records = [{'sample': 1, 'passed': False, 'steps': []}]
    monkeypatch.setattr(memory.arms, 'training_evidence', lambda phase: {'good': records, 'bad': records})
    monkeypatch.setattr(memory.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: []))
    monkeypatch.setattr(memory, 'evidence_reflector', lambda model, records: model)
    calls = []
    async def ask(model, prompt, path, validate):
        calls.append(path.stem)
        if path.stem == 'bad':
            raise ModelAttemptsExhausted({'path': str(path), 'attempts': 5})
        return {'procedure': {'status': 'hypothesis'}}
    monkeypatch.setattr(memory, 'ask', ask)
    phase, output = tmp_path / 'train', tmp_path / 'analyses'
    for task in ['good', 'bad']:
        write(phase / 'tasks' / task / 'sample01/initial_observation.json', {'observation': 'Task'})
    for _ in range(2):
        rows = asyncio.run(handbook_l1.analyses(None, phase, output))
        assert rows == [{'task_id': 'good', 'procedure': {'status': 'hypothesis'},
                         'source_phase': str(phase.resolve())}]
        status = read(output / 'reflection_status.json')
        assert status['completed'] == 1 and len(status['skipped']) == 1
        assert read(output / 'skipped/bad.json')['failed_step']['attempts'] == 5
    assert calls == ['good', 'bad', 'good', 'bad']
    with pytest.raises(ModelAttemptsExhausted):
        asyncio.run(memory.analyses(None, phase, output))


def test_handbook_reflection_does_not_hide_other_errors(tmp_path, monkeypatch):
    import asyncio
    def evidence(phase):
        raise ValueError('training provenance changed')
    monkeypatch.setattr(handbook_l1.arms, 'training_evidence', evidence)
    with pytest.raises(ValueError, match='training provenance changed'):
        asyncio.run(handbook_l1.analyses(None, tmp_path / 'train', tmp_path / 'analyses'))


@pytest.mark.parametrize('budget', [500, 1939, 2400])
def test_plain_paragraph_output_fits_budget_without_model_markdown_layout(budget):
    from jsonschema import validate, ValidationError
    schema = skill_handbook.section_format(budget, 'recovery')['json_schema']['schema']
    value = {'paragraphs': ['Check the observed failure before retrying the action.'] * 3}
    validate(value, schema)
    text = skill_handbook.paragraph_body(value)
    assert len(text.splitlines()) == 5 and len(text) <= budget
    skill_handbook.validate_section({'body': text}, 'recovery', budget)
    with pytest.raises(ValidationError): validate({'paragraphs': value['paragraphs'][:1]}, schema)
    with pytest.raises(ValidationError): validate({'paragraphs': ['x' * budget] * 3}, schema)


def test_24k_guide_budget_allocates_more_room_without_exceeding_total():
    assert skill_handbook.MAX_GUIDE_CHARS == 24000
    assert skill_handbook.MAX_SECTION_CHARS == 4800
    assert str(skill_handbook.MAX_GUIDE_CHARS) in skill_handbook.ACTION_PLANNING
    actions = [dict(plan()['actions'][i % 4], rule_id=f'new{i + 1}') for i in range(12)]
    proposed = {'actions': actions}
    budget = skill_handbook.section_budget([], proposed)
    assert 1900 < budget < 2000  # Previously roughly 980 with twelve sections.
    assert skill_handbook.section_budget([], {'actions': actions[:4]}) == 4800
    payloads = {}
    for action in actions:
        text = body(action['kind'])
        payloads[action['rule_id']] = {'body': text + '\n' + 'x' * (budget - len(text) - 1)}
    sections, _ = skill_handbook.apply_sections([], proposed, payloads)
    assert 12000 < len(skill_handbook.render(sections)) <= 24000


def reflection(phase):
    return {'task_id': 'train:example', 'task_pattern': 'Acquire and deliver a required input',
        'diagnosis': 'One attempt omitted the acquisition prerequisite',
        'reusable_rules': ['Observe, acquire, deliver and verify the requested input.'],
        'comparisons': [{'success_sample': 1, 'failure_sample': 2, 'success_step': 2, 'failure_step': 1,
                         'difference': 'Successful sample acquired the input before delivery',
                         'lesson': 'Acquire before dependent operations'}],
        'procedure': {'applicability': 'A requested input must reach its destination',
            'steps': ['Locate the observed input.', 'Acquire and deliver it.', 'Verify native goal feedback.'],
            'completion': 'Native feedback confirms delivery', 'recovery': 'Check which prerequisite failed',
            'status': 'observed_success', 'success_sample': 1, 'evidence_steps': [1, 2]},
        'source_phase': str(phase)}


def plan():
    return {'actions': [{'action': 'add', 'rule_id': f'new{i}', 'kind': kind,
        'title': f'{kind.capitalize()} guidance', 'record_ids': ['m0001'],
        'reason': 'Supported by the successful procedure and failure comparison'}
        for i, kind in enumerate(skill_handbook.KINDS, 1)],
        'coverage': {'m0001': ['new2', 'new3']}, 'rationale': 'Build a complete operating guide'}


def body(kind):
    if kind == 'workflow':
        return ('### Applicability\nA required input must reach its destination.\n'
            '### Preconditions\nObserve the requested input and verify access.\n'
            '### Procedure\n1. Locate and acquire the requested input, checking possession.\n'
            '2. Deliver the input and verify native goal feedback.\n'
            '### Completion\nNative feedback confirms the requested delivery.\n'
            '### Recovery\nInspect failed prerequisites and retry an available alternative.')
    return (f'{kind.capitalize()} uses the observed goal and prerequisites.\n'
        'Track completed subgoals and inspect native feedback before advancing.\n'
        'Recover a failed prerequisite using a supported alternative and verify the goal.')


def test_handbook_rejects_single_sentence_skills_and_uncovered_successful_families():
    records = {'m0001': reflection('unused')}
    skill_handbook.validate_plan(plan(), [], records, {'m0001'})
    invalid = plan()
    invalid['coverage']['m0001'] = ['new3']
    with pytest.raises(ValueError, match='workflow coverage'):
        skill_handbook.validate_plan(invalid, [], records, {'m0001'})
    invalid = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Existing skills suffice'}],
               'coverage': {'m0001': []}, 'rationale': 'Keep empty library'}
    with pytest.raises(ValueError):
        skill_handbook.validate_plan(invalid, [], records, {'m0001'})
    with pytest.raises(ValueError):
        skill_handbook.validate_section({'body': 'Stop after three null observations.'}, 'workflow', 2400)
    value = body('workflow').replace('2. Deliver', 'Deliver')
    with pytest.raises(ValueError, match='two explicit'):
        skill_handbook.validate_section({'body': value}, 'workflow', 2400)


def test_planning_schema_requires_top_level_rationale_and_all_real_coverage_keys():
    from jsonschema import validate, ValidationError
    schema = skill_handbook.planning_format([], {'m0001': reflection('unused')}, {'m0001'})['json_schema']['schema']
    validate(plan(), schema)
    invalid = plan()
    invalid['coverage']['rationale'] = invalid.pop('rationale')
    with pytest.raises(ValidationError): validate(invalid, schema)
    invalid = plan(); invalid['coverage'] = {}
    with pytest.raises(ValidationError): validate(invalid, schema)
    invalid = plan(); invalid['coverage']['m0001'] = ['recovery_hypothesis_1']
    with pytest.raises(ValidationError): validate(invalid, schema)
    invalid = plan(); invalid['actions'][0]['record_ids'] = ['invented']
    with pytest.raises(ValidationError): validate(invalid, schema)
    invalid = plan(); invalid['actions'][0] = {'action': 'no_op', 'rule_id': '*', 'reason': 'Empty'}
    with pytest.raises(ValidationError): validate(invalid, schema)
    sections, _ = skill_handbook.apply_sections([], plan(), {f'new{i}': {'body': body(kind)}
        for i, kind in enumerate(skill_handbook.KINDS, 1)})
    schema = skill_handbook.planning_format(sections, {'m0001': {}}, {'m0001'})['json_schema']['schema']
    validate({'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Covered'}],
        'coverage': {'m0001': ['r002']}, 'rationale': 'Keep'}, schema)


def test_compact_plan_uses_only_actions_and_keeps_real_evidence_checks():
    from jsonschema import validate, ValidationError
    records = {'m0001': reflection('unused'), 'm0002': reflection('unused')}
    schema = skill_handbook.planning_format([], records, set(records), compact=True)['json_schema']['schema']
    value = {'actions': plan()['actions']}
    validate(value, schema)
    skill_handbook.validate_plan(value, [], records, set(records), require_coverage=False)
    invalid = deepcopy(value);invalid['coverage'] = {}
    with pytest.raises(ValidationError): validate(invalid, schema)
    invalid = deepcopy(value);invalid['actions'][0]['record_ids'] = ['invented']
    with pytest.raises(ValueError, match='actual supporting'):
        skill_handbook.validate_plan(invalid, [], records, set(records), require_coverage=False)
    _, links = skill_handbook.apply_sections([], value, {f'new{i}': {'body': body(kind)}
        for i, kind in enumerate(skill_handbook.KINDS, 1)})
    assert 'm0002' not in links  # No fabricated coverage for uncited records.


def test_guide_review_schema_rejects_object_issues_and_extra_fields():
    from jsonschema import validate, ValidationError
    original = SimpleNamespace(max_tokens=4096)
    reviewer = handbook_l1.review_model(original)
    schema = reviewer.response_format['json_schema']['schema']
    assert not hasattr(original, 'response_format')
    for value in [{'consistent': True, 'issues': []},
                  {'consistent': False, 'issues': ['Missing acquisition prerequisite']}]:
        validate(value, schema)
        handbook_l1.check_review(value)
    for value in [{'consistent': False, 'issues': [{'description': 'Missing step'}]},
                  {'consistent': True, 'issues': [], 'description': 'Extra'}]:
        with pytest.raises(ValidationError): validate(value, schema)


def test_complete_guide_has_stable_ids_canonical_provenance_and_independent_sections():
    sections, coverage = skill_handbook.apply_sections([], plan(), {f'new{i}': {'body': body(kind)}
        for i, kind in enumerate(skill_handbook.KINDS, 1)})
    assert [row['id'] for row in sections] == ['r001', 'r002', 'r003', 'r004']
    assert coverage == {'m0001': ['r002', 'r003']}
    text = skill_handbook.render(sections)
    assert text.startswith('# Task operation guide') and '### Preconditions' in text and '2. Deliver' in text
    assert 'm0001' not in text and 'r002' not in text
    before = deepcopy(sections)
    keep = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Observed flows remain covered'}],
            'coverage': {'m0002': ['r002']}, 'rationale': 'Reuse successful procedure'}
    updated, _ = skill_handbook.apply_sections(sections, keep, {})
    assert sections == before and skill_handbook.render(updated) == text
    assert updated[1]['record_ids'] == ['m0001', 'm0002']


def test_inline_markdown_is_formatted_without_adding_missing_content():
    single = body('workflow').replace('\n', '  ')
    formatted = skill_handbook.normalize_section_markdown(single)
    skill_handbook.validate_section({'body': formatted}, 'workflow', 2400)
    assert ''.join(single.split()) == ''.join(formatted.split())
    assert skill_handbook.normalize_section_markdown(formatted) == formatted
    missing = single.replace('### Recovery', 'Recovery')
    with pytest.raises(ValueError, match='Recovery subsections'):
        skill_handbook.validate_section({'body': skill_handbook.normalize_section_markdown(missing)}, 'workflow', 2400)
    with pytest.raises(ValueError, match='provenance metadata'):
        skill_handbook.validate_section({'body': formatted + '\nm0001'}, 'workflow', 2400)


@pytest.mark.asyncio
async def test_handbook_normal_update_retrieves_raw_success_failure_and_preserves_next_epoch_procedure(tmp_path, monkeypatch):
    phase = tmp_path / 'baseline/L1/epoch01/train'
    for sample in [1, 2]:
        source = phase / f'tasks/train_example/sample{sample:02d}'
        write(source / 'initial_observation.json', {'observation': 'Deliver the observed target input'})
        write(source / 'attempt.json', {'task_id': 'train:example', 'actions': [
            {'action': 'inspect target', 'observation': 'Target available'},
            {'action': 'acquire target', 'observation': 'Target held'}]})
    monkeypatch.setattr(handbook_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    events = []
    async def ask(model, prompt, path, validate):
        events.append(path.name)
        if path.name == 'plan.json':
            assert model.max_tokens == 8192
            assert model.response_format['type'] == 'json_schema'
            value = {'actions': plan()['actions']}
        elif path.name.startswith('section_'):
            assert model.max_tokens == 4096
            assert 'Target held' in prompt and 'failure_sample' in prompt and 'full_reflections' in prompt
            number = int(path.stem.removeprefix('section_new'))
            if skill_handbook.KINDS[number - 1] == 'workflow':
                assert model.response_format['json_schema']['name'] == 'workflow_content'
                value = {'applicability': 'Deliver an observed input to a destination.',
                    'preconditions': 'Observe the target and confirm it can be acquired.',
                    'steps': ['Locate and acquire the input, checking possession.',
                        'Deliver it to the observed destination and inspect feedback.'],
                    'completion': 'Native feedback confirms the requested delivery.',
                    'recovery': 'Check the failed prerequisite and try a supported alternative.'}
            else:
                assert model.response_format['json_schema']['name'] == 'section_paragraphs'
                value = {'paragraphs': body(skill_handbook.KINDS[number - 1]).splitlines()}
        else:
            assert model.response_format['json_schema']['name'] == 'guide_review'
            value = {'consistent': True, 'issues': []}
        validate(value)
        return value
    monkeypatch.setattr(handbook_l1, 'ask', ask)
    initial = {**handbook_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    model = SimpleNamespace(max_tokens=4096)
    first = await handbook_l1.evolve('L1', model, [reflection(phase)], tmp_path / 'epoch01', initial)
    assert model.max_tokens == 4096 and not hasattr(model, 'response_format')
    assert len([name for name in events if name.startswith('section_')]) == 4
    assert (tmp_path / 'epoch01/SKILL.md').read_text() == first['skills'] + '\n'
    assert read(tmp_path / 'epoch01/guide_update.json')['evidence_links'] == {'m0001': ['r001', 'r002', 'r003', 'r004']}
    assert first['workflow'] == {} and first['adapter'] is None
    async def keep(model, prompt, path, validate):
        if path.name == 'plan.json':
            value = {'actions': [{'action': 'no_op', 'rule_id': '*', 'reason': 'Current task procedure covered'}],
                }
        else:
            if path.name.startswith('review_coverage'):
                assert '### Procedure' in prompt  # Review the full guide, including uncited tasks.
            value = {'consistent': True, 'issues': []}
        validate(value)
        return value
    monkeypatch.setattr(handbook_l1, 'ask', keep)
    second = await handbook_l1.evolve('L1', None, [reflection(phase)], tmp_path / 'epoch02', first)
    assert second['skills'] == first['skills']
    state = read(second['guide_state_path'])
    assert len(state['evidence']) == 2 and state['evidence'][0]['epoch'] == 1
    assert state['sections'][1]['record_ids'] == ['m0001']


@pytest.mark.asyncio
async def test_v5_runner_waits_for_v4_reuses_baseline_and_runs_three_epochs(tmp_path, monkeypatch):
    root, previous, source = tmp_path / 'v5', tmp_path / 'v4', tmp_path / 'v0/L1/epoch01/train'
    events = []
    async def sleep(seconds):
        assert read(root / 'status.json')['state'] == 'waiting_for_predecessor'
        events.append('wait')
        write(previous / 'summary.json', {'state': 'complete'})
    async def sequence(*args, **kwargs):
        assert args[4] == 3 and args[3]['skills'] == '' and args[3]['omit_initial_skill']
        assert kwargs['first_train_source'] == source
        assert kwargs['evolve_fn'] is handbook_l1.evolve
        events.append('run')
        return []
    monkeypatch.setattr(run_handbook_l1.asyncio, 'sleep', sleep)
    monkeypatch.setattr(run_handbook_l1, 'sequence', sequence)
    await run_handbook_l1.run(root, previous, source)
    assert events == ['wait', 'run'] and read(root / 'manifest.json')['version'] == 'v0.1'
    await run_handbook_l1.run(root, previous, source)
    assert events == ['wait', 'run']


@pytest.mark.asyncio
async def test_review_repairs_current_draft_and_resumes_without_new_attempts(tmp_path, monkeypatch):
    output = tmp_path / 'epoch01'
    initial = {**handbook_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    edits, audits = [], []
    crash = True
    class Crash(BaseException): pass
    async def edit(model, sections, evidence, fresh, contract, directory, issues):
        cache = directory / 'fake_result.json'
        if cache.exists(): return read(cache), {}
        edits.append((deepcopy(sections), list(issues)))
        candidate = deepcopy(sections) if sections else [{'id': 'r001', 'kind': 'strategy',
            'title': 'Guide', 'body': 'Initial candidate', 'record_ids': ['m0001']}]
        candidate[0]['body'] += f' revision{len(edits)}'
        write(cache, candidate)
        return candidate, {}
    async def audit(model, sections, fresh, contract, previous, directory):
        nonlocal crash
        if directory.parent.name == 'round01' and crash:
            crash = False
            raise Crash()
        audits.append(deepcopy(sections))
        good = directory.parent.name == 'round02'
        return [{'consistent': good, 'issues': [] if good else ['Fix the failed transition']}]
    monkeypatch.setattr(handbook_l1, 'edit_sections', edit)
    monkeypatch.setattr(handbook_l1, 'audit_sections', audit)
    with pytest.raises(Crash):
        await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, initial)
    state = await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, initial)
    assert len(edits) == 3 and len(audits) == 3
    assert edits[0][0] == []
    assert 'revision1' in edits[1][0][0]['body']
    assert 'revision2' in edits[2][0][0]['body']
    assert edits[1][1] == ['Fix the failed transition']
    assert 'revision3' in state['skills']
    result = read(output / 'guide_update.json')
    assert result['accepted'] and result['repairs_attempted'] == 2
    assert await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, initial) == state
    assert len(edits) == 3 and len(audits) == 3
    with pytest.raises(ValueError, match='lineage'):
        await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, {**initial, 'workflow': {'changed': True}})


@pytest.mark.asyncio
async def test_three_failed_repairs_keep_previous_guide_and_evidence_then_finish(tmp_path, monkeypatch):
    output = tmp_path / 'epoch01'
    initial = {**handbook_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    calls = []
    async def edit(model, sections, evidence, fresh, contract, directory, issues):
        calls.append('edit')
        return [{'id': 'r001', 'kind': 'strategy', 'title': 'Rejected guide',
            'body': f'Unverified revision {len(calls)}', 'record_ids': ['m0001']}], {}
    async def audit(*args):
        calls.append('audit')
        return [{'consistent': False, 'issues': ['Still unsupported']}]
    monkeypatch.setattr(handbook_l1, 'edit_sections', edit)
    monkeypatch.setattr(handbook_l1, 'audit_sections', audit)
    result = await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, initial)
    assert calls == ['edit', 'audit'] * 4  # Initial draft plus at most three repairs.
    assert result['skills'] == initial['skills'] and result['workflow'] == initial['workflow']
    saved = read(output / 'guide_update.json')
    assert not saved['accepted'] and saved['repairs_attempted'] == 3
    assert saved['status'] == 'skipped_review_limit'
    bank = read(result['guide_state_path'])
    assert bank['sections'] == [] and len(bank['evidence']) == 1
    assert (output / 'audit_repair/rejected_SKILL.md').exists()
    assert await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, initial) == result
    assert len(calls) == 8


@pytest.mark.asyncio
async def test_existing_candidate_is_repaired_in_place_without_repeating_generation(tmp_path, monkeypatch):
    output = tmp_path / 'epoch01'
    initial = {**handbook_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    legacy = output / 'guide_attempt08'
    write(legacy / 'plan.json', {'payload': {'actions': plan()['actions']}})
    for i, kind in enumerate(skill_handbook.KINDS, 1):
        write(legacy / f'section_new{i}.json', {'payload': {'body': body(kind)}})
    for name in ['review_coverage_00.json', 'review_global.json']:
        write(legacy / name, {'payload': {'consistent': False, 'issues': ['Improve completion check']}})
    calls = []
    async def edit(model, sections, evidence, fresh, contract, directory, issues):
        assert len(sections) == 4 and sections[0]['id'] == 'r001'
        assert '### Procedure' in skill_handbook.render(sections)
        assert issues == ['Improve completion check']
        assert directory.parent.name == 'round01'
        calls.append('repair')
        return deepcopy(sections), {}
    async def audit(*args):
        calls.append('review')
        return [{'consistent': True, 'issues': []}]
    monkeypatch.setattr(handbook_l1, 'edit_sections', edit)
    monkeypatch.setattr(handbook_l1, 'audit_sections', audit)
    result = await handbook_l1.evolve('L1', None, [reflection(tmp_path)], output, initial)
    assert calls == ['repair', 'review'] and '### Procedure' in result['skills']
    assert read(output / 'guide_update.json')['repairs_attempted'] == 1


@pytest.mark.asyncio
async def test_repair_editor_sees_full_draft_and_changes_only_target_section(tmp_path, monkeypatch):
    phase = tmp_path / 'train'
    for sample in [1, 2]:
        folder = phase / f'tasks/train_example/sample{sample:02d}'
        write(folder / 'initial_observation.json', {'observation': 'Deliver the observed input'})
        write(folder / 'attempt.json', {'task_id': 'train:example', 'actions': [
            {'action': 'take input', 'observation': 'Input held'}]})
    sections, _ = skill_handbook.apply_sections([], plan(), {f'new{i}': {'body': body(kind)}
        for i, kind in enumerate(skill_handbook.KINDS, 1)})
    records = [{**reflection(phase), 'task_id': 'm0001', 'source_task_id': 'train:example', 'epoch': 1}]
    prompts = []
    async def ask(model, prompt, path, validate):
        prompts.append(prompt)
        if path.name == 'plan.json':
            assert 'Do not restart from an empty guide' in prompt
            assert 'Strategy guidance' in prompt and 'Workflow guidance' in prompt
            value = {'actions': [{'action': 'modify', 'rule_id': 'r002', 'kind': 'workflow',
                'title': 'Workflow guidance', 'record_ids': ['m0001'], 'reason': 'Restore final placement'}]}
        else:
            assert 'current_guide' in prompt and 'Verification guidance' in prompt
            value = {'body': body('workflow').replace('Deliver the input', 'Place the acquired input')}
        assert 'Restore final placement' in prompt
        validate(value)
        return value
    monkeypatch.setattr(handbook_l1, 'ask', ask)
    monkeypatch.setattr(handbook_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    before = deepcopy(sections)
    result, _ = await handbook_l1.edit_sections(SimpleNamespace(max_tokens=4096), sections,
        records, records, 'Base protocol', tmp_path / 'repair', ['Restore final placement'])
    assert sections == before and len(prompts) == 2
    assert result[0] == before[0] and result[2:] == before[2:]
    assert 'Place the acquired input' in result[1]['body']

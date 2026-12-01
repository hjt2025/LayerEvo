import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from layerevo.evolution import skill_contract
from recipe.agent_benchmarks import isolated_l1, skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.alfworld import memory_l1
from recipe.officeqa import v17 as office
from recipe.spreadsheet_evolution import v17 as sheet


def test_contract_uses_live_adapter_limits_and_keeps_actor_protocol_unchanged(monkeypatch):
    schemas = deepcopy(office.offline._TOOL_SCHEMAS)
    monkeypatch.setattr(office.tool_runtime, '_MAX_READ_CHARS', 1234)
    monkeypatch.setattr(office, 'MAX_TOOL_TURNS', 19)
    contract = office.l1_contract()
    assert contract['tool_schemas'] == schemas
    assert contract['semantics']['read']['max_returned_characters'] == 1234
    assert contract['budget']['model_rounds_including_final'] == 19
    assert 'not regular expressions' in contract['semantics']['grep']['matching']
    assert 'no answer function' in contract['completion']
    assert office.offline._TOOL_SCHEMAS == schemas
    monkeypatch.setattr(sheet, 'MAX_CODE_GENERATION_ROUNDS', 17)
    assert sheet.l1_contract()['budget']['code_generation_rounds'] == 17
    assert 'Empty stdout does not imply' in sheet.l1_contract()['feedback']


def test_bind_contract_is_generic_idempotent_and_rejects_midrun_changes():
    contract = {'interface': 'robot actions', 'completion': 'environment reports goal reached'}
    model = SimpleNamespace(base_protocol='Original protocol')
    skill_contract.bind_contract(model, contract)
    first = model.base_protocol
    skill_contract.bind_contract(model, contract)
    assert model.base_protocol == first and model.skill_uses_failure_lessons
    assert 'cannot establish missing resources' in first
    assert 'data' not in json.dumps(contract)
    with pytest.raises(ValueError, match='Cannot change'):
        skill_contract.bind_contract(model, {**contract, 'interface': 'another runtime'})


def test_failure_observations_are_retained_but_invalid_rules_are_repaired_before_adoption(tmp_path, monkeypatch):
    model = SimpleNamespace(base_protocol='Original protocol', structured_skill_edits=True,
        allow_no_op=False, max_evolution_attempts=5)
    skill_contract.bind_contract(model, office.l1_contract())
    monkeypatch.setattr(memory_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda s: range(len(s)//4)))
    row = {'task_id': 'task:a', 'reflection_format': isolated_l1.VERSION,
        'applicability': 'No successful workflow observed', 'successful_procedure': None,
        'other_reflection': {'observed_problems': ['Literal search returned [no matches]'],
                             'unverified_suggestions': ['Maybe the requested resource is unavailable']},
        'comparisons': [{'difference': 'Observed feedback', 'lesson': 'Search failed'}]}
    stages = []; reviews = 0
    async def ask(model, prompt, path, validate):
        nonlocal reviews
        stages.append(path.name)
        assert 'cannot establish missing resources' in prompt
        if path.name == 'memory_outline.json':
            value = {'sections': [{'name': 'Retrieval', 'scope': 'Bounded searches',
                'record_ids': ['m0001'], 'gaps': 'No successful workflow observed'}]}
        elif path.name == 'plan.json':
            assert 'literal substring' in prompt
            if reviews: assert 'False absence conclusion' in prompt
            value = {'actions': [{'action': 'add', 'rule_id': 'new1', 'reason': 'Correct invocation using m0001'}],
                     'rationale': 'Use the runtime contract'}
        elif path.name == 'skill_new1.json':
            value = {'edits': [{'rule_id': 'new1', 'skill': {
                'category': 'Retrieval', 'title': 'Use the available retrieval interface',
                'applicability': 'Literal search returns no matches',
                'steps': ['Conclude the requested data does not exist'] if not reviews else
                         ['Search one alternative literal phrase in the supplied candidate file'],
                'completion': 'Submit the requested answer in the specified format',
                'recovery': 'Unsuccessful retrieval is not proof of absence'}}]}
        else:
            assert path.name == 'review.json'
            assert 'Check each changed instruction' in prompt
            assert 'Literal search returned [no matches]' in prompt
            value = {'consistent': bool(reviews), 'conflicts': [] if reviews else
                     [{'rule_ids': ['r001'], 'reason': 'False absence conclusion'}]}
            reviews += 1
        validate(value); return value
    monkeypatch.setattr(memory_l1, 'ask', ask)
    current = {'skills': '', 'skill_entries': [], 'workflow': {}}
    result = asyncio.run(isolated_l1.evolve('L1', model, [row], tmp_path/'update', current=current, experience_epoch=1))
    assert reviews == 2 and 'alternative literal phrase' in result['skills']
    assert 'Conclude the requested data does not exist' not in result['skills']
    assert current['skills'] == ''
    assert read(tmp_path/'update/experience_memory.json')[0]['other_reflection'] == row['other_reflection']


def test_v25_manifest_pins_contract_and_preserves_baseline_protocol(tmp_path, monkeypatch):
    source = tmp_path/'old'; output = tmp_path/'officeqa_l1_v25_date'
    def prepare(root, name, source, after):
        write(root/'manifest.json', {'version': 'L1 v2.0', 'source_sha256': {},
                                    'supplemental_gpu': {'obsolete': True}})
    monkeypatch.setattr(skillopt_v21.skillopt_v20, 'prepare', prepare)
    manifest = skillopt_v21.prepare(output, 'officeqa', source, tmp_path/'after', 'v2.5')
    assert manifest['skill_uses_failure_lessons'] is True
    assert manifest['actor_protocol_changed'] is False and manifest['training_replay_gate'] is False
    assert manifest['reflection_input_policy']['reflection_context'] == 32768
    assert 'supplemental_gpu' not in manifest
    assert read(output/'l1_environment_contract.json') == office.l1_contract()
    skillopt_v21.prepare(output, 'officeqa', source, tmp_path/'after', 'v2.5')
    contract = read(output/'l1_environment_contract.json'); contract['completion'] = 'changed'
    write(output/'l1_environment_contract.json', contract)
    with pytest.raises(ValueError, match='different environment contract'):
        skillopt_v21.prepare(output, 'officeqa', source, tmp_path/'after', 'v2.5')

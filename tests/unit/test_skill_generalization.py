import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from layerevo.evolution import skill_generalization as method
from recipe.agent_benchmarks import skill_replay, skillopt_v21
from recipe.agent_benchmarks.run_suite import read, write
from recipe.spreadsheet_evolution import v17 as sheet


def test_policy_is_domain_independent_idempotent_and_contract_pinned():
    model = SimpleNamespace(base_protocol='public interface')
    contract = {'interface': 'text actions', 'completion': 'environment reports task achieved'}
    method.bind_policy(model, contract)
    original = model.base_protocol
    method.bind_policy(model, deepcopy(contract))
    assert model.base_protocol == original
    assert model.max_skill_actions == 1
    assert model.skill_uses_failure_lessons
    assert 'previous library' in model.skill_review_instructions
    with pytest.raises(ValueError, match='contract'):
        method.bind_policy(model, {**contract, 'completion': 'different'})


def test_anchors_are_stratified_deterministic_training_only():
    rows = [{'task_id': str(i), 'passed': i < 10} for i in range(20)]
    anchors = method.select_anchors(rows, [r['task_id'] for r in rows])
    assert len(anchors) == 16
    assert list(anchors.values()).count('observed_success') == 8
    assert anchors == method.select_anchors(rows[::-1], [r['task_id'] for r in rows][::-1])
    with pytest.raises(ValueError, match='training tasks only'):
        method.select_anchors(rows, ['0'])


def test_new_gains_cannot_hide_regressions_on_supported_training_tasks():
    anchors = {'a': 'observed_success', 'b': 'unresolved', 'c': 'unresolved'}
    parent = [{'task_id': task, 'sample': 1, 'passed': task == 'a'} for task in anchors]
    candidate = [{**r, 'passed': r['task_id'] != 'a'} for r in parent]
    result = method.compare_replay(anchors, parent, candidate, samples=1)
    assert result['candidate_passed'] > result['parent_passed']
    assert result['accepted'] is False and result['lost'] == 1
    candidate[0]['passed'] = True
    assert method.compare_replay(anchors, parent, candidate, samples=1)['accepted']
    with pytest.raises(ValueError, match='identical tasks'):
        method.compare_replay(anchors, parent, candidate[:-1], samples=1)


def test_replay_uses_adapter_environment_outcomes_and_resumes_selection(tmp_path):
    for i in range(1, 9):
        write(tmp_path/'train'/f'sample{i:02d}.json', [
            {'task_id': t, 'sample': i, 'passed': t == 'a'} for t in ['a', 'b']])
    calls = []
    async def phase(root, ids, state, samples, label):
        calls.append((list(ids), samples))
        for i in range(1, samples+1):
            write(root/f'sample{i:02d}.json', [{'task_id': t, 'sample': i,
                'passed': t == 'a' or state['skills'] == 'candidate'} for t in ids])
        return {'state': 'complete', 'total': len(ids)*samples, 'errors': 0}
    gate = skill_replay.make_gate(phase, 'generic')
    result = asyncio.run(gate(tmp_path, {'skills': ''}, {'skills': 'candidate'}, ['a', 'b']))
    assert result['accepted'] and result['candidate_passed'] == 4
    assert len(calls) == 2 and calls[0] == calls[1]
    assert read(tmp_path/'training_replay/result.json') == result


@pytest.mark.parametrize('gate_accepted', [True, False])
def test_training_regression_can_veto_higher_test_score(tmp_path, monkeypatch, gate_accepted):
    root = tmp_path/'run'; source = tmp_path/'baseline.json'
    write(source, {'state': 'complete', 'errors': 0, 'total': 1, 'passed': 0})
    write(root/'splits.json', {'train': ['a'], 'val': ['b'], 'test': ['heldout']})
    async def ensure(*a): pass
    monkeypatch.setattr(sheet.DualBackend, 'ensure', ensure)
    monkeypatch.setattr(sheet.compact_l1, 'reflector', lambda **kw: SimpleNamespace())
    async def phase(folder, ids, state, samples, label):
        return {'state': 'complete', 'errors': 0, 'total': len(ids)*samples, 'passed': 1}
    async def reflect(*a): return [{'task_id': 'a'}]
    async def evolve(layer, model, insights, folder, current, experience_epoch):
        return {**current, 'skills': 'candidate'}
    async def gate(folder, parent, candidate, ids):
        assert ids == ['a', 'b'] and 'heldout' not in ids
        assert candidate['skills'] == 'candidate'
        return {'accepted': gate_accepted}
    asyncio.run(sheet.run(root, source, phase_runner=phase, reflection_runner=reflect,
        split_validator=lambda s: None, baseline_reference=source, evolution_runner=evolve,
        candidate_gate=gate))
    result = read(root/'summary.json')
    assert all(row['accepted'] == gate_accepted for row in result['epochs'])
    assert result['selected_state']['skills'] == ('candidate' if gate_accepted else '')
    assert result['selected_test_score'] == (1 if gate_accepted else 0)


def test_v26_manifest_enables_replay_without_changing_actor(tmp_path, monkeypatch):
    def prepare(root, name, source, after):
        write(root/'manifest.json', {'source_sha256': {}})
    monkeypatch.setattr(skillopt_v21.skillopt_v20, 'prepare', prepare)
    manifest = skillopt_v21.prepare(tmp_path/'new', 'officeqa', tmp_path/'old',
                                   tmp_path/'after', 'v2.6')
    assert manifest['training_replay_gate'] and manifest['skill_uses_failure_lessons']
    assert manifest['actor_protocol_changed'] is False
    assert manifest['replay_tasks'] == 16

from copy import deepcopy
from types import SimpleNamespace

import pytest

from layerevo.evolution.skill_documents import validate_document, render_document
from recipe.alfworld import document_l1
from recipe.agent_benchmarks.run_suite import write


def attempts():
    return [{'sample': i, 'passed': i == 1,
             'steps': [{'action': 'inspect object', 'observation': 'Object observed'},
                       {'action': 'acquire object', 'observation': 'Object held'}]} for i in range(1, 9)]


def document():
    return {'task_summary': 'Acquire the target object',
        'attempts': [{'sample': i, 'passed': i == 1, 'key_steps': [1], 'explanation': 'Observed object before acting'} for i in range(1, 9)],
        'successful_procedure': ['Observe the target and acquire it'],
        'failure_causes': [{'samples': [2], 'cause': 'Required precondition missing',
                           'correction': 'Confirm observed prerequisites', 'verified_success_sample': 1}],
        'invariants': ['Use observed object roles'], 'uncertainties': ['Recovery has limited evidence']}


def reflection():
    return {'diagnosis': 'Missing precondition', 'reusable_rules': ['Observe prerequisites'],
        'comparisons': [{'success_sample': 1, 'failure_sample': 2, 'success_step': 1, 'failure_step': 1,
                         'difference': 'Prerequisite observation differed', 'lesson': 'Check the observed prerequisite'}],
        'task_pattern': 'Acquire an observed object',
        'procedure': {'applicability': 'Object acquisition tasks', 'steps': ['Observe target', 'Acquire target'],
            'completion': 'Feedback confirms possession', 'recovery': 'Inspect prerequisites',
            'status': 'observed_success', 'success_sample': 1, 'evidence_steps': [1]}}


def test_document_requires_all_eight_real_outcomes_and_valid_steps():
    validate_document(document(), attempts())
    for mutate in [lambda v: v['attempts'].pop(),
                   lambda v: v['attempts'][0].update(passed=False),
                   lambda v: v['attempts'][0].update(key_steps=[99]),
                   lambda v: v['failure_causes'][0].update(verified_success_sample=2)]:
        value = document()
        mutate(value)
        with pytest.raises(ValueError):
            validate_document(value, attempts())
    rows, value = attempts(), document()
    rows[0]['passed'] = False
    value['attempts'][0]['passed'] = False
    value['successful_procedure'] = []
    value['failure_causes'][0]['verified_success_sample'] = None
    validate_document(value, rows)


def test_document_contains_native_evidence_and_reflection_cannot_invent_visible_steps():
    text = render_document(document(), 'Public goal', attempts())
    assert 'Public goal' in text and 'inspect object' in text and 'Object observed' in text
    document_l1.validate_document_reflection(reflection(), document(), attempts())
    value = reflection()
    value['comparisons'][0]['success_step'] = 2
    with pytest.raises(ValueError, match='visible'):
        document_l1.validate_document_reflection(value, document(), attempts())


@pytest.mark.asyncio
async def test_v4_builds_markdown_before_reflection_and_preserves_v1_evolution(tmp_path, monkeypatch):
    task = 'train:example'
    phase, output = tmp_path / 'train', tmp_path / 'analyses'
    write(phase / 'tasks/train_example/sample01/initial_observation.json', {'observation': 'Public initial goal'})
    monkeypatch.setattr(document_l1.arms, 'training_evidence', lambda p: {task: attempts()})
    monkeypatch.setattr(document_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    events = []
    async def ask(model, prompt, path, validate):
        if path.parent.name == 'intermediate_documents':
            assert 'Public initial goal' in prompt
            value = document()
            events.append('document')
        else:
            assert (output / 'intermediate_documents/train_example.md').exists()
            assert 'Native feedback excerpt Object observed' in prompt
            value = reflection()
            events.append('reflection')
        validate(value)
        path.parent.mkdir(parents=True, exist_ok=True)
        return deepcopy(value)
    monkeypatch.setattr(document_l1, 'ask', ask)
    rows = await document_l1.analyses(SimpleNamespace(), phase, output)
    assert events == ['document', 'reflection']
    assert rows[0]['task_id'] == task
    assert rows[0]['intermediate_document_path'].endswith('train_example.md')
    assert document_l1.evolve is document_l1.memory_l1.evolve

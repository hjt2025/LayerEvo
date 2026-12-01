from copy import deepcopy
from types import SimpleNamespace
import json

import pytest

from layerevo.evolution import skill_wiki
from recipe.alfworld import wiki_l1
from recipe.agent_benchmarks.run_suite import read, write


def maintenance(epoch=1):
    return {'create_patterns': [{'name': 'observed-prerequisites.md', 'content': 'Inspect observed prerequisites before acting.',
                                'evidence': [f'e{epoch:02d}:t0001']}], 'update_patterns': [],
            'update_index': '- [Prerequisites](wiki/patterns/observed-prerequisites.md) Inspect prerequisites.',
            'append_log': 'Learned an evidence-backed acquisition procedure.'}


def proposal():
    return {'action': 'create', 'name': 'observed_acquisition',
        'skill_md': '---\nname: observed_acquisition\ndescription: Acquire an observed target\n---\n'
                    '## Applicability\nTarget acquisition tasks.\n## Exclusions\nUnobserved locations.\n'
                    '## Instructions\nObserve prerequisites, acquire the target, check possession.',
        'purpose_md': 'Origin in observed-prerequisites.md. Preserve the verified procedure.',
        'patterns': ['observed-prerequisites.md']}


def test_wiki_patches_preserve_history_and_reject_unknown_evidence_and_paths():
    previous = skill_wiki.empty_wiki()
    state = skill_wiki.apply_wiki_update(previous, maintenance(), 1, {'e01:t0001'})
    assert previous == skill_wiki.empty_wiki()
    value = {'create_patterns': [], 'update_patterns': [{'name': 'observed-prerequisites.md',
        'edits': [{'op': 'append', 'content': 'Confirm native feedback.'}], 'evidence': ['e02:t0001']}],
        'update_index': state['index'], 'append_log': 'Confirmed prior pattern.'}
    updated = skill_wiki.apply_wiki_update(state, value, 2, {'e02:t0001'})
    assert updated['patterns']['observed-prerequisites.md']['evidence'] == ['e01:t0001', 'e02:t0001']
    assert len(updated['logs']) == 2 and len(state['logs']) == 1
    with pytest.raises(ValueError):
        skill_wiki.apply_wiki_update(previous, maintenance(), 1, {'e01:t9999'})
    invalid = maintenance()
    invalid['create_patterns'][0]['name'] = '../escape.md'
    with pytest.raises(ValueError):
        skill_wiki.apply_wiki_update(previous, invalid, 1, {'e01:t0001'})
    with pytest.raises(ValueError):
        skill_wiki.patch_text('repeat repeat', [{'op': 'replace', 'target': 'repeat', 'content': 'new'}])


def test_atomic_skill_creation_patch_and_provenance_separation():
    state = skill_wiki.apply_wiki_update(skill_wiki.empty_wiki(), maintenance(), 1, {'e01:t0001'})
    original = skill_wiki.apply_skill_proposal({}, proposal(), state['patterns'])
    patch = {'action': 'patch', 'name': 'observed_acquisition', 'purpose_md': 'Confirmed evidence.',
             'patterns': ['observed-prerequisites.md'], 'edits': [{'op': 'append', 'content': 'Recheck feedback after acting.'}]}
    updated = skill_wiki.apply_skill_proposal(original, patch, state['patterns'])
    assert updated != original and updated['observed_acquisition']['skill_md'].startswith('---\n')
    assert 'Origin in' not in skill_wiki.render_skills(original)
    assert skill_wiki.apply_skill_proposal(updated, {'action': 'no_action', 'reason': 'Preserve supported skill'}, state['patterns']) == updated
    invalid = proposal()
    invalid['patterns'] = ['missing.md']
    with pytest.raises(ValueError):
        skill_wiki.apply_skill_proposal({}, invalid, state['patterns'])


def test_read_tool_is_allowlisted_paginated_and_checks_complete_coverage():
    files = {'traces/e01:t0001.json': 'abcdefghij'}
    request = {'tool': 'read_file', 'path': 'traces/e01:t0001.json', 'offset': 2, 'length': 4, 'reason': 'Inspect evidence'}
    result = wiki_l1.read_request(files, request)
    assert result['text'] == 'cdef' and result['next_offset'] == 6 and result['total_characters'] == 10
    with pytest.raises(ValueError):
        wiki_l1.read_request(files, {**request, 'path': '../test/answers.json'})
    assert not wiki_l1.fully_read([(0, 4), (5, 10)], 10)
    assert wiki_l1.fully_read([(0, 4), (3, 10)], 10)


def test_trace_view_keeps_every_action_and_declares_its_excerpt_budget():
    raw = json.dumps({'initial_observation': 'Public goal', 'passed': False,
        'actions': [{'action': f'inspect target_{i}', 'observation': 'a' * 2000,
                     'raw_model_output': 'b' * 3000} for i in range(50)]})
    text = wiki_l1.trace_view(raw)
    view = json.loads(text)
    assert len(text) <= 15000 and len(view['actions']) == 50
    assert view['full_trace_characters'] == len(raw)
    assert view['actions'][-1]['action'] == 'inspect target_49'


def source_phase(root, epoch, current):
    phase = root / f'epoch{epoch:02d}/train'
    records = []
    for i in range(1, 9):
        folder = phase / f'tasks/train_example/sample{i:02d}'
        actions = [{'action': 'inspect object', 'observation': 'Object observed', 'raw_model_output': 'Inspect the target'}]
        write(folder / 'attempt.json', {'actions': actions})
        write(folder / 'initial_observation.json', {'observation': 'Find the target object'})
        records.append({'sample': i, 'passed': i == 1, 'steps': actions})
    write(phase / 'arm_protocol.json', {'policy': current})
    return phase, {'train:example': records}


@pytest.mark.asyncio
async def test_wiki_normal_entry_reads_four_traces_updates_skill_and_retains_next_epoch_history(tmp_path, monkeypatch):
    current = {**wiki_l1.arms.RAW, 'omit_initial_skill': True, 'skill_entries': []}
    monkeypatch.setattr(wiki_l1.arms, 'tokenizer', lambda: SimpleNamespace(encode=lambda text: text.split()))
    phase, groups = source_phase(tmp_path, 1, current)
    monkeypatch.setattr(wiki_l1.arms, 'training_evidence', lambda p: groups)
    insights = await wiki_l1.analyses(None, phase, tmp_path / 'epoch01/analyses')
    async def ask(model, prompt, path, validate):
        if path.name == 'wiki_maintenance.json':
            value = maintenance()
        elif path.name.startswith('review'):
            value = {'consistent': True, 'reason': 'Evidence-backed procedure'}
        else:
            turn = int(path.stem.removeprefix('turn'))
            if turn == 2:
                with pytest.raises(ValueError, match='four complete'):
                    validate({'tool': 'finish', 'proposal': proposal()})
            if turn <= 5:
                file = 'wiki/patterns/observed-prerequisites.md' if turn == 1 else f'traces/e01:t{turn - 1:04d}.json'
                value = {'tool': 'read_file', 'path': file, 'offset': 0, 'length': 12000, 'reason': 'Inspect evidence'}
            else:
                value = {'tool': 'finish', 'proposal': proposal()}
        validate(value)
        return deepcopy(value)
    monkeypatch.setattr(wiki_l1, 'ask', ask)
    first = await wiki_l1.evolve('L1', None, insights, tmp_path / 'epoch01', current)
    state = read(first['wiki_state_path'])
    assert state['epoch'] == 1 and state['impacts'][0]['outcome'] == 'applied'
    assert first['adapter'] is None and first['workflow'] == {}
    assert 'wiki/patterns' not in first['skills'] and '## Instructions' in first['skills']
    receipt = read(tmp_path / 'epoch01/wiki_update.json')
    assert len([p for p in receipt['fully_read_files'] if p.startswith('traces/')]) == 4
    phase, groups = source_phase(tmp_path, 2, first)
    insights = await wiki_l1.analyses(None, phase, tmp_path / 'epoch02/analyses')
    async def second_ask(model, prompt, path, validate):
        if path.name == 'wiki_maintenance.json':
            value = {'create_patterns': [], 'update_patterns': [{'name': 'observed-prerequisites.md',
                'edits': [{'op': 'append', 'content': 'Confirmed in another epoch.'}], 'evidence': ['e02:t0001']}],
                'update_index': state['index'], 'append_log': 'Confirmed earlier procedure.'}
        elif path.name.startswith('review'):
            value = {'consistent': True, 'reason': 'Preserved supported procedure'}
        else:
            value = {'tool': 'finish', 'proposal': {'action': 'no_action', 'reason': 'Preserve supported procedure'}}
        validate(value)
        return deepcopy(value)
    monkeypatch.setattr(wiki_l1, 'ask', second_ask)
    second = await wiki_l1.evolve('L1', None, insights, tmp_path / 'epoch02', first)
    updated = read(second['wiki_state_path'])
    assert len(updated['logs']) == 2 and len(updated['impacts']) == 2
    assert updated['impacts'][0]['subsequent_train_successes'] == {'train:example': 1}
    assert second['skills'] == first['skills']
    row = insights[0]['records'][0]
    from pathlib import Path
    Path(row['attempt']).write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        wiki_l1.trace_text(row)

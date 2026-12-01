import asyncio
import json
from pathlib import Path

import pytest

from recipe.spreadsheet_evolution import v17


def test_reject_overlapping_official_split():
    splits = {'train': [str(i) for i in range(80)],
              'val': [str(i) for i in range(80,120)],
              'test': [str(i) for i in range(120,400)]}
    v17.validate_splits(splits)
    splits['test'][0] = splits['train'][0]
    with pytest.raises(ValueError, match='overlap'):
        v17.validate_splits(splits)


@pytest.mark.parametrize('missing_score', [False, True])
def test_phase_scores_complete_population_and_resumes(tmp_path, monkeypatch, missing_score):
    bench = tmp_path / 'bench'
    monkeypatch.setattr(v17, 'BENCH', bench)
    calls = []
    async def fake_command(args, env):
        calls.append(args)
        assert args[args.index('--max_turn_num')+1] == '30'
        assert env['BASE_URL'].endswith('18092/v1')
        tag = args[2]
        v17.write(bench / f'outputs/eval_react_exec_{tag}.json',
                  [] if missing_score else [{'id': 'a', 'hard_restriction': 1}])
        p = bench / f'inference/outputs/conv_multi_react_exec_{tag}.jsonl'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({'id': 'a', 'conversation': ['task with unicode separator \u2028 in question', 'code', 'feedback']}, ensure_ascii=False)+'\n')
    monkeypatch.setattr(v17, 'command', fake_command)
    root = tmp_path / 'run'
    state = {'skills': ''}
    if missing_score:
        with pytest.raises(ValueError, match='Missing task'):
            asyncio.run(v17.phase(root, ['a'], state, 1, 'test'))
        assert not (root / 'summary.json').exists()
    else:
        result = asyncio.run(v17.phase(root, ['a'], state, 1, 'test'))
        assert result['passed'] == result['total'] == 1
        assert v17.read(root/'sample01.json')[0]['steps'] == [{'action': 'code', 'observation': 'feedback'}]
        asyncio.run(v17.phase(root, ['a'], state, 1, 'test'))
        assert len(calls) == 1


def test_continuation_preserves_best_skill_threshold_and_epoch_numbers(tmp_path, monkeypatch):
    from types import SimpleNamespace
    parent=tmp_path/'parent';root=tmp_path/'continued'
    state={'skills':'existing best','skill_entries':[],'workflow':{},'adapter':None}
    v17.write(parent/'summary.json',{'state':'complete','baseline':{'passed':1},
        'selected_state':state,'selected_test_score':5,'epochs':[{'epoch':3}]})
    v17.write(root/'splits.json',{'train':['a'],'val':['b'],'test':['c']})
    async def ensure(*a):pass
    monkeypatch.setattr(v17.DualBackend,'ensure',ensure)
    monkeypatch.setattr(v17.compact_l1,'reflector',lambda **kw:SimpleNamespace())
    epochs=[]
    async def evolve(layer,model,insights,output,current,experience_epoch):
        assert model.max_skill_characters == 12000
        epochs.append(experience_epoch)
        return {**current,'skills':'candidate'}
    monkeypatch.setattr(v17.compact_l1,'evolve',evolve)
    policies=[]
    async def phase(root,ids,current,samples,label):
        if samples==8:policies.append(current['skills'])
        return {'state':'complete','passed':4,'total':10,'errors':0}
    async def reflect(*a):return [{'task_id':'a'},{'task_id':'b'}]
    asyncio.run(v17.run(root,parent/'summary.json',phase_runner=phase,reflection_runner=reflect,
                       split_validator=lambda x:None,continuation=parent,max_skill_characters=12000))
    summary=v17.read(root/'summary.json')
    assert [r['epoch'] for r in summary['epochs']]==[4,5,6]
    assert policies==['existing best']*3
    assert summary['selected_test_score']==5
    assert epochs==[4,4,5,5,6,6]


def test_reused_baseline_never_calls_baseline_generation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    root=tmp_path/'new';source=tmp_path/'old_baseline.json'
    baseline={'state':'complete','errors':0,'total':1,'passed':1}
    v17.write(source,baseline)
    v17.write(root/'splits.json',{'train':['a'],'val':['b'],'test':['c']})
    async def ensure(*a):pass
    monkeypatch.setattr(v17.DualBackend,'ensure',ensure)
    monkeypatch.setattr(v17.compact_l1,'reflector',lambda **kw:SimpleNamespace())
    labels=[]
    async def phase(root,ids,current,samples,label):
        assert not label.endswith('-base')
        labels.append(label)
        return {'state':'complete','passed':0,'total':len(ids)*samples,'errors':0}
    async def reflect(*a):return []
    asyncio.run(v17.run(root,source,phase_runner=phase,reflection_runner=reflect,
                       split_validator=lambda x:None,baseline_reference=source))
    assert len(labels)==6
    assert v17.read(root/'baseline/summary.json')==baseline
    assert v17.read(root/'summary.json')['baseline']==baseline


def test_all_evidence_is_ready_before_any_reflection_and_resume_uses_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    phase = tmp_path/'train'; output = tmp_path/'analyses'
    for sample in range(1, 9):
        v17.write(phase/f'sample{sample:02d}.json', [
            {'task_id': task, 'sample': sample, 'passed': True, 'initial_observation': 'public',
             'steps': [{'action': 'operation', 'observation': 'result'}]} for task in ['a', 'b']])
    prepared = []
    async def build(model, rows, folder, tokens):
        await asyncio.sleep(0)
        prepared.append(folder.name)
        return 'evidence ready'
    async def ask(model, prompt, path, validate):
        assert sorted(prepared) == ['a', 'b']
        assert v17.read(output/'evidence_status.json')['all_summaries_processed']
        value = {'applicability': 'tasks', 'successful_procedure': {
            'steps': ['operation'], 'completion': 'result', 'evidence': {'sample': 1, 'steps': [1]}},
            'failure_lessons': []}
        validate(value)
        return value
    monkeypatch.setattr(v17.reflection_evidence, 'build', build)
    monkeypatch.setattr(v17, 'ask', ask)
    results = asyncio.run(v17.reflect(SimpleNamespace(), phase, ['a', 'b'], output))
    assert [r['task_id'] for r in results] == ['a', 'b']
    asyncio.run(v17.reflect(SimpleNamespace(), phase, ['a', 'b'], output))
    assert len(prepared) == 2

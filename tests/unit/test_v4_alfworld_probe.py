import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import v4_alfworld_probe as probe


def test_both_sync_reflection_and_async_actor_receive_independent_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, 'check_owner', lambda: None)
    calls = []
    response = SimpleNamespace(model_dump=lambda: {'choices': []})
    def sync_create(**kwargs):
        calls.append(kwargs)
        return response
    async def async_create(**kwargs):
        calls.append(kwargs)
        return response
    sync = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=sync_create)))
    actor = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=async_create)))
    probe.instrument(sync, 42, tmp_path/'reflection', asynchronous=False)
    probe.instrument(actor, 99, tmp_path/'actor')
    request = {'model': 'qwen35-raw', 'messages': [{'role': 'user', 'content': 'visible context'}]}
    assert sync.chat.completions.create(**request) is response
    assert sync.chat.completions.create(**request) is response
    assert asyncio.run(actor.chat.completions.create(**request)) is response
    assert len({x['seed'] for x in calls}) == 3
    assert len(list(tmp_path.rglob('generation_audit/*.json'))) == 3


def test_owner_release_or_adapter_change_stops_shared_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, 'OWNER', tmp_path)
    probe.write(tmp_path/'status.json', {'state': 'running'})
    probe.write(tmp_path/'backend_state.json', {'adapter': ''})
    probe.check_owner()
    probe.write(tmp_path/'backend_state.json', {'adapter': 'other-policy'})
    with pytest.raises(probe.SharedInferenceReleased):
        probe.check_owner()
    probe.write(tmp_path/'backend_state.json', {'adapter': ''})
    probe.write(tmp_path/'gpu_released.json', {})
    with pytest.raises(probe.SharedInferenceReleased):
        probe.check_owner()


def test_three_joint_levels_preserve_epoch_provenance_and_never_test(tmp_path, monkeypatch):
    train = ['a','b','c','d']
    spec = {'scope':'smoke', 'splits':{'train':train,'val':['v1','v2'],'test':['heldout']},
            'validation_metric':'accuracy', 'l2':{'timing':'dynamic','embedding_model':'Qwen/Qwen3-Embedding-0.6B'}}
    def prepare(root):
        probe.write(root/'empty_seed.json', [])
        return deepcopy(spec)
    monkeypatch.setattr(probe, 'prepare', prepare)
    monkeypatch.setattr(probe, 'check_owner', lambda: None)
    monkeypatch.setattr(probe, 'embed', lambda texts: [[0.0]*1024])
    monkeypatch.setattr(probe.adapter, 'items', lambda: {t:{'question':t} for t in train+['v1','v2']})
    calls=[]
    async def update(root, epoch, ids, current, model, status):
        assert ids == train
        previous = probe.read(Path(current['skill_memory_path'])) if current.get('skill_memory_path') else []
        assert not previous or epoch > max(r['epoch'] for r in previous)
        calls.append(('update',epoch))
        bank=root/'bank.json'
        probe.write(bank,previous+[{'source_task_id':t,'epoch':epoch} for t in train])
        return {**current,'skills':'learned-'+str(epoch),'skill_memory_path':str(bank)}
    async def lookup(folder, ids, state, empty, training, query, cache, **kwargs):
        assert training == train and kwargs['dynamic'] is True
        assert set(ids) <= set(train+['v1','v2'])
        return {**state,'_case_memory_dynamic':True,'_case_memory_index_sha256':'a'*64}
    async def phase(folder,ids,state,samples,label):
        assert set(ids) <= set(train+['v1','v2'])
        assert state['_case_memory_dynamic']
        calls.append(('phase',folder.name,samples))
        return {'state':'complete','total':len(ids)*samples,'errors':0,'accuracy':0}
    monkeypatch.setattr(probe.v3,'update_l1',update)
    monkeypatch.setattr(probe,'prepare_lookup',lookup)
    monkeypatch.setattr(probe.adapter,'phase',phase)
    asyncio.run(probe.run(tmp_path))
    assert [x[1] for x in calls if x[0]=='update']==[1,2,3,4]
    assert len([x for x in calls if x[0]=='phase' and x[2]==8])==3
    summary=probe.read(tmp_path/'summary.json')
    assert summary['test_evaluations']==0 and summary['rl_epochs']==0
    assert summary['official_result'] is False
    assert (tmp_path/'selected_l1_l2.json').exists()


def test_restart_appends_audit_instead_of_overwriting_completed_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(probe,'check_owner',lambda:None)
    response=SimpleNamespace(model_dump=lambda:{'choices':[]})
    def client():
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs:response)))
    request={'model':'qwen35-raw','messages':[{'role':'user','content':'same task prompt'}]}
    a=probe.instrument(client(),42,tmp_path,asynchronous=False)
    a.chat.completions.create(**request)
    first=next(tmp_path.rglob('generation_audit/*.json'));contents=first.read_bytes()
    b=probe.instrument(client(),42,tmp_path,asynchronous=False)
    b.chat.completions.create(**request)
    assert len(list(tmp_path.rglob('generation_audit/*.json')))==2
    assert first.read_bytes()==contents

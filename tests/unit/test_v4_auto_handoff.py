"""Exercise the real handoff control flow without Git/network/GPU side effects."""
import asyncio
from types import SimpleNamespace

import pytest

from recipe.agent_benchmarks import v4_alfworld_pipeline as pipeline


def setup_flow(tmp_path, monkeypatch, failure=None):
    root=tmp_path/'smoke'
    search=tmp_path/'search'
    office=tmp_path/'office'
    full=tmp_path/'full'
    events=[]
    pipeline.write(search/'summary.json',{'state':'complete'})
    pipeline.write(office/'gpu_released.json',{'state':'complete'})
    monkeypatch.setattr(pipeline.probe,'OWNER',office)
    monkeypatch.setattr(pipeline.probe,'OUTPUT',search)
    monkeypatch.setattr(pipeline,'FULL',full)
    monkeypatch.setattr(pipeline,'SMOKE',root)
    monkeypatch.setattr(pipeline,'idle_ray',lambda:True)
    monkeypatch.setattr(pipeline,'verify_candidate',lambda *a,**k:events.append('verify'))
    monkeypatch.setattr(pipeline,'queue_pause',lambda *a:events.append('pause_queue'))
    async def boundary(*a):events.append('boundary')
    monkeypatch.setattr(pipeline,'wait_training_boundary',boundary)
    class Backend:
        def __init__(self,*args,**kwargs):pass
        async def ensure(self,*a):pytest.fail('Search is already complete; never reload inference')
        async def stop(self):events.append('release_inference')
    monkeypatch.setattr(pipeline,'DualBackend',Backend)
    async def prepare(*a):
        events.append('prepare_rl')
        return {'train_ids':['train1','train2','train3','train4']}
    monkeypatch.setattr(pipeline,'prepare_rl',prepare)
    monkeypatch.setattr(pipeline,'sync',lambda *a:events.append('sync'))
    def train(*a):
        events.append('train')
        if failure=='train':raise RuntimeError('training failed')
    monkeypatch.setattr(pipeline,'distributed',train)
    def accept(*a):
        events.append('accept')
        if failure=='accept':raise ValueError('acceptance failed')
        pipeline.write(root/'acceptance.json',{'state':'passed'})
    monkeypatch.setattr(pipeline,'acceptance',accept)
    def publish(*a):
        events.append('publish')
        assert pipeline.read(root/'acceptance.json')['state']=='passed'
        if failure=='publish':raise RuntimeError('push failed')
        pipeline.write(root/'published.json',{'commit':'verified-commit'})
    monkeypatch.setattr(pipeline,'publish',publish)
    def command(args,**kwargs):
        assert args[0]=='systemd-run'
        assert '--full' in args
        assert '--unit=layerevo-v4-alfworld-full' in args
        assert pipeline.read(root/'published.json')['commit']=='verified-commit'
        events.append('launch_full')
        if failure=='launch':raise RuntimeError('launch failed')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(pipeline,'command',command)
    monkeypatch.setattr(pipeline,'ctl',lambda action,unit:events.append('queue_'+action))
    return root,full,events


def test_success_accepts_then_publishes_then_launches_full_without_releasing_new_owner(tmp_path,monkeypatch):
    root,full,events=setup_flow(tmp_path,monkeypatch)
    asyncio.run(pipeline.run(root))
    assert events.index('train')<events.index('accept')<events.index('publish')<events.index('launch_full')
    # Once the full unit starts, the smoke's finally must not kill its replicas or resume old GRPO.
    assert events.count('release_inference')==1
    assert 'queue_start' not in events
    assert not (root/'gpu_handoff_released.json').exists()
    assert pipeline.read(root/'supervisor_status.json')['started_full'] is True
    assert pipeline.read(full/'concurrency.json')=={'reflection':8,'alfworld':16,'long_reflection':4}


@pytest.mark.parametrize('failure', ['train','accept','publish'])
def test_failed_train_acceptance_or_push_never_launches_full(tmp_path,monkeypatch,failure):
    root,full,events=setup_flow(tmp_path,monkeypatch,failure)
    with pytest.raises((ValueError,RuntimeError)):
        asyncio.run(pipeline.run(root))
    assert 'launch_full' not in events
    if failure in {'train','accept'}:assert 'publish' not in events
    assert events[-1]=='queue_start'
    assert pipeline.read(root/'gpu_handoff_released.json')['queue_can_resume'] is True


def test_failed_systemd_launch_does_not_claim_full_started(tmp_path,monkeypatch):
    root,full,events=setup_flow(tmp_path,monkeypatch,'launch')
    with pytest.raises(RuntimeError,match='launch failed'):
        asyncio.run(pipeline.run(root))
    assert events[-1]=='queue_start'
    assert pipeline.read(root/'supervisor_status.json').get('started_full') is not True

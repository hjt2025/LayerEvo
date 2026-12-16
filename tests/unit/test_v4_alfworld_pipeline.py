import asyncio
from pathlib import Path

import pytest

from recipe.agent_benchmarks import v4_alfworld_pipeline as pipeline


def test_live_rl_is_never_preempted(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'idle_ray',lambda:False)
    monkeypatch.setattr(pipeline,'ctl',lambda *a:pytest.fail('must not stop an active training queue'))
    with pytest.raises(RuntimeError,match='cannot preempt'):
        pipeline.queue_pause(tmp_path)


def test_full_run_requires_real_acceptance_and_publication(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'SMOKE',tmp_path/'smoke')
    monkeypatch.setattr(pipeline.probe,'OWNER',tmp_path/'office')
    monkeypatch.setattr(pipeline,'ctl',lambda *a:pytest.fail('no ownership acquired'))
    with pytest.raises(FileNotFoundError):
        asyncio.run(pipeline.run(tmp_path/'full',full=True))


def test_acceptance_rejects_claimed_smoke_without_actual_update(tmp_path):
    pipeline.write(tmp_path/'rl/summary.json',{'state':'complete','official_result':False,
                   'test_used_for_selection':False,'actual_weight_update':False})
    with pytest.raises(ValueError,match='real nonzero'):
        pipeline.acceptance(tmp_path,tmp_path/'search')


def test_publication_is_never_reached_when_smoke_fails(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(pipeline,'publish',lambda *a:calls.append('publish'))
    pipeline.write(tmp_path/'rl/summary.json',{'state':'failed'})
    with pytest.raises(ValueError):pipeline.acceptance(tmp_path,tmp_path/'search')
    assert not calls


def test_stopping_already_exited_transient_probe_is_success(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(pipeline.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=5,args=a))
    pipeline.stop_exited_probe()


def test_real_stop_failure_is_not_hidden(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(pipeline.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,args=a))
    with pytest.raises(pipeline.subprocess.CalledProcessError):pipeline.stop_exited_probe()


def test_training_compiler_is_explicit_for_triton_on_both_nodes(tmp_path,monkeypatch):
    compiler=tmp_path/'.toolchain/bin/x86_64-conda-linux-gnu-gcc'
    compiler.parent.mkdir(parents=True)
    compiler.write_text('#!/bin/sh\nexit 0\n')
    compiler.chmod(0o755)
    monkeypatch.setattr(pipeline,'REPO',tmp_path)
    env=pipeline.training_environment()
    assert Path(env['CC']).is_file()
    assert env['CC'].endswith('x86_64-conda-linux-gnu-gcc')
    assert env['PYTORCH_ALLOC_CONF']=='expandable_segments:True'


@pytest.mark.parametrize('code',[0,5])
def test_remote_worker_already_exited_is_successful_cleanup(monkeypatch,code):
    from types import SimpleNamespace
    monkeypatch.setattr(pipeline.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=code,args=a))
    pipeline.stop_remote_worker('layerevo-v4-e2e-worker.service')


@pytest.mark.parametrize('code',[1,255])
def test_remote_service_or_ssh_failure_still_blocks_handoff(monkeypatch,code):
    from types import SimpleNamespace
    monkeypatch.setattr(pipeline.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=code,args=a))
    with pytest.raises(pipeline.subprocess.CalledProcessError):
        pipeline.stop_remote_worker('layerevo-v4-e2e-worker.service')


@pytest.mark.parametrize('stop_fails',[False,True])
def test_distributed_collects_rollouts_even_when_worker_cleanup_fails(tmp_path,monkeypatch,stop_fails):
    from types import SimpleNamespace
    events=[]
    environment={name:'test' for name in ['MASTER_ADDR','MASTER_PORT','WORLD_SIZE','LOCAL_RANK',
                  'GLOO_SOCKET_IFNAME','OMP_NUM_THREADS','TOKENIZERS_PARALLELISM','CC','PYTORCH_ALLOC_CONF']}
    monkeypatch.setattr(pipeline,'training_environment',lambda:environment)
    monkeypatch.setattr(pipeline,'command',lambda args,**k:events.append(args[0]))
    process=SimpleNamespace(poll=lambda:0,returncode=0)
    monkeypatch.setattr(pipeline.subprocess,'Popen',lambda *a,**k:process)
    def stop(unit):
        events.append('stop')
        if stop_fails:raise pipeline.subprocess.CalledProcessError(1,['stop'])
    monkeypatch.setattr(pipeline,'stop_remote_worker',stop)
    if stop_fails:
        with pytest.raises(pipeline.subprocess.CalledProcessError):pipeline.distributed(tmp_path)
    else:pipeline.distributed(tmp_path)
    assert events[-2:]==['stop','rsync']

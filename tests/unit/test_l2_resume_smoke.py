from types import SimpleNamespace
from recipe.alfworld import l2_resume_smoke as runner
from recipe.agent_benchmarks.run_suite import read, write


def test_resume_uses_pending_episode_and_unchanged_phase_descriptor(tmp_path, monkeypatch):
    task = SimpleNamespace(task_id='train:task', split='train')
    monkeypatch.setattr(runner,'load_benchmark_tasks',lambda split: [task] if split=='train' else [])
    phase = tmp_path/'epoch02/train'
    descriptor = {'candidate': {'code':'original'},'task_ids':[task.task_id], 'samples':8,
        'skill':'', 'seed':6000,'endpoint':'http://127.0.0.1:18093/v1','mode':'interface_alignment'}
    write(tmp_path/'status.json',{'phase':'epoch02/train'})
    write(phase/'input.json',descriptor)
    write(phase/'episodes/train_task_00.json',{'success':True})
    _, actual, _, sample, path, spec = runner.pending_episode(tmp_path)
    assert actual==descriptor and sample==1
    assert path.name=='train_task_01.json' and spec['seed']==6001
    assert spec['mode']=='interface_alignment' and spec['policy']['base_url']==descriptor['endpoint']
    assert read(phase/'input.json')==descriptor

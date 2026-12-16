"""Default to VERL/vLLM v4; retain the historical HF workflow as an explicit diagnostic."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import traceback

from recipe.agent_benchmarks import v4, v4_alfworld_probe as probe
from recipe.agent_benchmarks.case_retrieval import prepare_lookup
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend

REPO=Path(__file__).resolve().parents[2]
REMOTE='tsinghua@219.223.185.205'
PYTHON='/home/tsinghua/.venvs/layerevo-verl/bin/python'
WORKTREE=Path('/home/tsinghua/.codex/worktrees/bowen-handoff-20261210/LayerEvo')
SMOKE=REPO/'runs/v4_alfworld_e2e_20261214'
FULL=REPO/'runs/v4_alfworld_full_20261214'
QUEUE='layerevo-grpo-after-v3.service'


def command(args,**kwargs):
    return subprocess.run(list(map(str,args)),check=True,**kwargs)


def ctl(action,unit):
    return command(['systemctl','--user',action,unit])


def idle_ray():
    local=subprocess.run(['systemctl','--user','is-active','--quiet','layerevo-mathrl-ray-head.service'])
    remote=subprocess.run(['ssh','-o','ConnectTimeout=10',REMOTE,
                 'systemctl --user is-active --quiet layerevo-mathrl-ray-worker.service'])
    return local.returncode!=0 and remote.returncode!=0


def queue_pause(root):
    if (root/'queue_handoff.json').exists():
        prior=read(root/'queue_handoff.json')
        active=subprocess.run(['systemctl','--user','is-active','--quiet',QUEUE])
        if prior.get('unit')==QUEUE and prior.get('officeqa_interrupted') is False and active.returncode!=0 and idle_ray():return
    if not idle_ray():raise RuntimeError('An existing RL job is active; cannot preempt training')
    if not (probe.OWNER/'gpu_released.json').exists():
        waiting=subprocess.check_output(['ps','-eo','args'],text=True)
        if '-m recipe.alfworld.priority_gate --job' not in waiting:
            raise RuntimeError('Existing GRPO queue is not at a waiting boundary')
    ctl('stop',QUEUE)
    write(root/'queue_handoff.json',{'state':'paused_at_waiting_boundary','unit':QUEUE,
          'reason':'User requested end-to-end v4 acceptance, publish if passed, then full ALFWorld v4',
          'officeqa_interrupted':False,'resume_after_full_or_failure':True,'time':time.time()})


def stop_exited_probe():
    result=subprocess.run(['systemctl','--user','stop','layerevo-v4-alfworld-smoke.service'])
    if result.returncode not in {0,5}:
        raise subprocess.CalledProcessError(result.returncode,result.args)
    # An already-exited transient service is successful cleanup, not an algorithm failure.


async def wait_training_boundary(root):
    old=REPO/'runs/alfworld_l1_v17_l2_v28_grpo3_20261209'
    while True:
        ready=False
        entry=root/'intermission_entered.json'
        if entry.exists():
            value=read(entry)
            ready=(value.get('job')==str(old/'train') and time.time()-value.get('time',0)<30)
        summary=old/'summary.json'
        complete=summary.exists() and read(summary).get('state')=='complete'
        queue_active=subprocess.run(['systemctl','--user','is-active','--quiet',QUEUE]).returncode==0
        if idle_ray() and (ready or complete or not queue_active):return
        write(root/'supervisor_status.json',{'state':'queued','stage':'waiting_existing_grpo_epoch_boundary',
              'after_epoch':1,'checkpoint_will_be_preserved':True,'time':time.time()})
        await asyncio.sleep(15)


def pinned_test_subset():
    catalog=probe.adapter.items()
    result=[];kinds=set()
    for task in v4.specification('alfworld')['splits']['test']:
        kind=catalog[task]['task_type']
        if kind not in kinds:result.append(task);kinds.add(kind)
        if len(result)==2:break
    return result


async def prepare_rl(root,search,full):
    selected=read(search/'selected_l1_l2.json')
    spec=read(search/'specification.json')
    state=selected['state']
    splits=spec['splits']
    tests=splits['test'] if full else pinned_test_subset()
    ids=splits['train']+splits['val']+tests
    catalog=probe.adapter.items()
    augmented=await prepare_lookup(root/'rl/cases',ids,state,search/'empty_seed.json',splits['train'],
          lambda task:catalog[task]['question'],search/'embedding_cache',dynamic=True,
          compact_contrastive=True,min_semantic=.48)
    config={'output':str(root/'rl'),'base_model':str(REPO/'.models/Qwen3.5-4B'),
            'state':augmented,'train_ids':splits['train'],'val_ids':splits['val'],'test_ids':tests,
            'canonical_train_ids':v4.specification('alfworld')['splits']['train'],
            'full':full,'max_context':32768 if full else 8192,
            'max_action_tokens':4096 if full else 256,'test_used_for_selection':False,
            'selected_l1_l2_node':selected['id'],
            'frozen_bank_sha256':probe.digest(Path(state['skill_memory_path'])),
            'frozen_skill_sha256':hashlib.sha256(state['skills'].encode()).hexdigest()}
    if (root/'rl/config.json').exists() and read(root/'rl/config.json')!=config:
        raise ValueError('Cannot change an existing RL experiment configuration')
    write(root/'rl/config.json',config)
    return config


def sync(root,search):
    for folder in [root,search]:
        command(['ssh',REMOTE,'mkdir','-p',str(folder)])
        command(['rsync','-az','--exclude=*.tmp',str(folder)+'/',f'{REMOTE}:{folder}/'])
    for relative in ['recipe/alfworld/v4_segmented_grpo.py','recipe/alfworld/v21_adapter.py',
                     'recipe/agent_benchmarks/case_retrieval.py','layerevo/evolution/case_memory.py',
                     'recipe/verl/cpu_activation.py']:
        command(['rsync','-az',str(REPO/relative),f'{REMOTE}:{REPO/relative}'])


def training_environment():
    compiler=REPO/'.toolchain/bin/x86_64-conda-linux-gnu-gcc'
    if not compiler.is_file() or not os.access(compiler,os.X_OK):
        raise RuntimeError('Training C compiler is unavailable: '+str(compiler))
    return {**os.environ,'MASTER_ADDR':'219.223.187.24','MASTER_PORT':'29543',
         'WORLD_SIZE':'2','RANK':'0','LOCAL_RANK':'0','GLOO_SOCKET_IFNAME':'enp3s0',
         'CC':str(compiler),
         'PYTORCH_ALLOC_CONF':'expandable_segments:True',
         'OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false',
         'LAYEREVO_EMBEDDING_ENDPOINT':'http://127.0.0.1:28197/v1/embeddings'}


def stop_remote_worker(unit):
    result=subprocess.run(['ssh',REMOTE,'systemctl --user stop '+unit])
    if result.returncode not in {0,5}:
        raise subprocess.CalledProcessError(result.returncode,result.args)


def distributed(root):
    env=training_environment()
    unit='layerevo-v4-e2e-worker.service'
    args=['systemd-run','--user','--unit=layerevo-v4-e2e-worker',
          '--property=WorkingDirectory='+str(REPO),
          '--property=StandardOutput=append:'+str(root/'worker.log'),
          '--property=StandardError=append:'+str(root/'worker.log')]
    for name in ['MASTER_ADDR','MASTER_PORT','WORLD_SIZE','LOCAL_RANK','GLOO_SOCKET_IFNAME','OMP_NUM_THREADS','TOKENIZERS_PARALLELISM','CC','PYTORCH_ALLOC_CONF']:
        args.append('--setenv='+name+'='+env[name])
    args+=['--setenv=RANK=1','--setenv=LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28196/v1/embeddings',
           PYTHON,'-u','-m','recipe.alfworld.v4_segmented_grpo','--config',str(root/'rl/config.json')]
    command(['ssh',REMOTE,'systemctl --user reset-failed '+unit+' 2>/dev/null || true'])
    command(['ssh',REMOTE,shlex.join(args)])
    process=None
    try:
        with (root/'trainer.log').open('a') as log:
            process=subprocess.Popen([PYTHON,'-u','-m','recipe.alfworld.v4_segmented_grpo',
                  '--config',str(root/'rl/config.json')],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            while process.poll() is None:
                remote=subprocess.run(['ssh','-o','ConnectTimeout=10',REMOTE,
                        'systemctl --user is-failed --quiet '+unit])
                if remote.returncode==0:raise RuntimeError('Remote v4 trainer failed; inspect worker.log')
                time.sleep(15)
            if process.returncode:raise RuntimeError('Local v4 trainer failed; inspect trainer.log')
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        try:
            stop_remote_worker(unit)
        finally:
            command(['rsync','-az',f'{REMOTE}:{root}/rl/',str(root/'rl')+'/'])


def acceptance(root,search):
    summary=read(root/'rl/summary.json')
    if (summary.get('state')!='complete' or summary.get('official_result') is not False
            or summary.get('test_used_for_selection') is not False or not summary.get('actual_weight_update')):
        raise ValueError('Acceptance requires completed smoke and a real nonzero weight update')
    rounds=summary['rl_rounds']
    if [r['round'] for r in rounds]!=[1,2,3] or [r['global_step'] for r in rounds]!=[1,2,3]:
        raise ValueError('All three continuous RL updates must complete')
    for r in rounds:
        if r['val']['errors'] or r['val']['total']!=2 or r.get('optimizer_steps')!=[r['global_step']] or not r['context_alignment'].startswith('each action'):
            raise ValueError('Missing full validation or segmented context alignment')
    for key in ['exploratory_test','final_test']:
        if summary[key]['errors'] or summary[key]['total']!=2:raise ValueError('Two selected test subsets required')
    export=read(root/'rl/export_reload_verified.json')
    if not export.get('all_tensors_match_checkpoint'):raise ValueError('Export reload was not verified')
    config=read(root/'rl/config.json')
    if not set(config['train_ids'])<=set(v4.specification('alfworld')['splits']['train']):
        raise ValueError('Held-out data in training')
    records=read(Path(config['state']['skill_memory_path']))
    if any(r['source_task_id'] not in config['train_ids'] for r in records):raise ValueError('Held-out cases')
    trajectories=list((root/'rl/steps').glob('*/rank*/sample*/trajectory.json'))
    if len(trajectories)!=24:raise ValueError('Need all 24 real eight-group rollout records')
    for path in trajectories:
        row=read(path)
        if row['task_id'] not in config['train_ids'] or row['l2_timing']!='dynamic':raise ValueError('Invalid rollout partition')
        for segment in row['segments']:
            n=len(segment['response_ids'])
            if not n or n!=len(segment['old_logprobs']) or n!=len(segment['reference_logprobs']):
                raise ValueError('Action token/logprob alignment failed')
            audit=read(Path(segment['retrieval_audit']))
            if audit['turn']!=segment['turn'] or audit['task_id']!=row['task_id']:
                raise ValueError('Missing real per-turn retrieval')
    result={'state':'passed','real_train_rollouts':24,'continuous_optimizer_steps':3,
            'export_reload_verified':True,'dynamic_context_alignment_verified':True,
            'test_evaluations':2,'smoke_only':True,'time':time.time()}
    write(root/'acceptance.json',result)
    return result


def verify_candidate(root,create=False):
    names=['recipe/agent_benchmarks/v4_alfworld_probe.py','recipe/agent_benchmarks/v4_alfworld_full.py',
           'recipe/agent_benchmarks/v4_alfworld_pipeline.py','recipe/alfworld/v4_segmented_grpo.py',
           'recipe/agent_benchmarks/v3.py','recipe/agent_benchmarks/isolated_l1.py',
           'recipe/agent_benchmarks/case_retrieval.py','recipe/alfworld/v21_adapter.py',
           'layerevo/evolution/case_memory.py','tests/unit/test_v4_alfworld_probe.py',
           'tests/unit/test_v4_segmented_grpo.py','tests/unit/test_v4_alfworld_pipeline.py']
    actual={name:hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in names}
    path=root/'candidate_code_sha256.json'
    if path.exists() and read(path)!=actual:
        raise ValueError('Candidate code changed during acceptance; revalidate instead of publishing untested code')
    if not path.exists():
        if not create:raise ValueError('No pinned acceptance candidate')
        write(path,actual)
        write(root/'candidate_worktree_sha256.json',{name:hashlib.sha256((WORKTREE/name).read_bytes()).hexdigest() for name in names if (WORKTREE/name).exists()})
    return actual


def publish(root):
    verify_candidate(root)
    for name,expected in read(root/'candidate_worktree_sha256.json').items():
        if hashlib.sha256((WORKTREE/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('BoWen worktree changed during acceptance; preserve those edits: '+name)
    files=['recipe/agent_benchmarks/v4_alfworld_probe.py','recipe/agent_benchmarks/v4_alfworld_full.py',
           'recipe/agent_benchmarks/v4_alfworld_pipeline.py','recipe/alfworld/v4_segmented_grpo.py',
           'tests/unit/test_v4_alfworld_probe.py','tests/unit/test_v4_segmented_grpo.py',
           'tests/unit/test_v4_alfworld_pipeline.py','tests/unit/test_v4_auto_handoff.py','recipe/agent_benchmarks/v3.py',
           'recipe/agent_benchmarks/isolated_l1.py','recipe/agent_benchmarks/case_retrieval.py',
           'recipe/alfworld/v21_adapter.py']
    for relative in files:
        destination=WORKTREE/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes((REPO/relative).read_bytes())
    doc=WORKTREE/'docs/BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md'
    text=doc.read_text()
    section='''\n\n## 本地端到端验收后的执行代码补充\n\n本补充仅由完整真实烟测验收通过后发布。新增 `v4_alfworld_pipeline.py`、`v4_alfworld_full.py` 和 `v4_segmented_grpo.py`：ALFWorld 的 rollout 每个动作前动态检索，分别保存真实 prompt IDs、采样动作 token、旧策略及参考策略 logprob；对全部动作段计算 GRPO 损失，不训练环境／案例文字、不只训练末轮。RL 在本地和 lab 两台机器同步 LoRA 梯度。\n\n烟测为 4 train／2 val／2 test，三个 RL 更新各一个 train prompt、8 条完整轨迹；不是三个完整 train-set epoch，也不计论文成绩。正式 `--full` 使用 39／18／134、最多三层联合演化与三个完整 RL epoch（117 个 prompt 更新）。测试两次的用途与前文一致；RL 下降不回滚，最后按 val 选择并重载导出的 adapter。\n\n实际执行器是 HF／PEFT 的逐动作段 GRPO，不是原单一前缀 VERL runner。动态上下文不改写旧采样前缀：每段使用自身的真实上下文，全部段共享该 episode 的组优势，梯度覆盖全部动作。默认 LoRA r16／alpha32、lr1e-6、KL0.02，按动作 token 平均损失。BoWen 应按自身机器适配设备与调度；pipeline 内的本机 SSH、路径及服务名是本地调度设置，不可原样用于 BoWen。通用算法控制器 `v4.py` 及上述语义仍为协议依据。\n\n本地完整入口：`.venv/bin/python -m recipe.agent_benchmarks.v4_alfworld_pipeline --full`。该命令会管理本地与 lab 的 GPU 服务；BoWen 请接入自己的 backend 与设备入口，不调用我方 SSH 地址。禁止 Static fallback 的要求不变。\n'''
    if '## 本地端到端验收后的执行代码补充' not in text:doc.write_text(text+section)
    destination=WORKTREE/'configs/v4/local_smoke_acceptance_20261214.json'
    destination.write_bytes((root/'acceptance.json').read_bytes())
    protocol=WORKTREE/'configs/v4/protocol_20261214.json'
    manifest=read(protocol)
    manifest['status']='Local ALFWorld end-to-end acceptance passed; full ALFWorld launch authorized. Other benchmark backends still need integration.'
    for name in files+['docs/BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md']:
        manifest['sha256'][name]=hashlib.sha256((WORKTREE/name).read_bytes()).hexdigest()
    write(protocol,manifest)
    files+=['docs/BOWEN_V4_FINAL_ALGORITHM_TASK_20261214.md','configs/v4/local_smoke_acceptance_20261214.json','configs/v4/protocol_20261214.json']
    command(['git','add','--',*files],cwd=WORKTREE)
    command(['git','diff','--cached','--check'],cwd=WORKTREE)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=WORKTREE,text=True).splitlines()
    if set(staged)-set(files):raise ValueError('Unrelated staged files; refusing automatic publication')
    command(['git','commit','-m','feat(bowen): verify end-to-end dynamic ALFWorld v4 training and update taskbook'],cwd=WORKTREE)
    command(['git','push','origin','HEAD:BoWen'],cwd=WORKTREE)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip()
    write(root/'published.json',{'commit':sha,'branch':'BoWen','time':time.time()})


async def run(root,full=False):
    root.mkdir(parents=True,exist_ok=True)
    search=REPO/'runs/v4_alfworld_full_search_20261214' if full else probe.OUTPUT
    backend=DualBackend(root,tool_calling=True)
    queue_claimed=False
    owns_gpus=False
    started_full=False
    try:
        if full:
            evidence=read(SMOKE/'acceptance.json')
            publication=read(SMOKE/'published.json')
            if evidence['state']!='passed' or not publication['commit']:raise ValueError('Full v4 requires passed smoke and publication')
            await wait_training_boundary(root)
            queue_pause(root)
            queue_claimed=True
        else:
            verify_candidate(root,create=True)
            await wait_training_boundary(root)
            queue_pause(root)
            queue_claimed=True
        while not (probe.OWNER/'gpu_released.json').exists():
            write(root/'supervisor_status.json',{'state':'queued','stage':'waiting_for_officeqa_gpu_release',
                  'search':read(search/'status.json') if (search/'status.json').exists() else None,'time':time.time()})
            await asyncio.sleep(15)
        if not idle_ray():raise RuntimeError('GPU training ownership conflict; never preempt active RL')
        owns_gpus=True
        # Search can finish on shared inference; if it has not, continue it on our owned replicas.
        if not (search/'summary.json').exists():
            stop_exited_probe()
            await backend.ensure(None)
            def owned():
                state=read(root/'backend_state.json')
                if state.get('adapter') or state.get('gpus')!=2:raise RuntimeError('Lost owned base-model replicas')
            probe.check_owner=owned
            if full:
                from recipe.agent_benchmarks.v4_alfworld_full import prepare
                probe.prepare=prepare
            else:
                write(search/'backend_migration.json',{'from':str(probe.OWNER),'to':str(root),
                      'reason':'OfficeQA completed; resume same base model on owned dual inference','time':time.time()})
            await probe.run(search)
        search_summary=read(search/'summary.json')
        if search_summary.get('state')!='complete':raise ValueError('L1/L2 search has not completed')
        if not full:verify_candidate(root)
        config=await prepare_rl(root,search,full)
        await backend.stop()
        sync(root,search)
        write(root/'supervisor_status.json',{'state':'running','stage':'distributed_segmented_grpo',
              'full':full,'train_tasks':len(config['train_ids']),'time':time.time()})
        await asyncio.to_thread(distributed,root)
        if full:
            write(root/'summary.json',read(root/'rl/summary.json'))
        else:
            acceptance(root,search)
            publish(root)
            write(FULL/'concurrency.json',{'reflection':8,'alfworld':16,'long_reflection':4})
            command(['systemd-run','--user','--unit=layerevo-v4-alfworld-full',
                '--property=WorkingDirectory='+str(REPO),
                '--property=StandardOutput=append:'+str(FULL/'service.log'),
                '--property=StandardError=append:'+str(FULL/'service.log'),
                '--setenv=LAYEREVO_EMBEDDING_ENDPOINT=http://127.0.0.1:28197/v1/embeddings',
                '--setenv=LAYEREVO_CONCURRENCY_CONFIG='+str(FULL/'concurrency.json'),
                str(REPO/'.venv/bin/python'),'-u','-m','recipe.agent_benchmarks.v4_alfworld_pipeline','--full'])
            started_full=True
        write(root/'supervisor_status.json',{'state':'complete','full':full,'started_full':started_full,'time':time.time()})
    finally:
        # Never interrupt OfficeQA when this supervisor fails before claiming the GPUs.
        if owns_gpus and not started_full:await backend.stop()
        if queue_claimed and not started_full:
            write(SMOKE/'gpu_handoff_released.json',{'time':time.time(),'full':full,'queue_can_resume':True})
            ctl('start',QUEUE)


def main():
    import sys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--legacy-hf',action='store_true',help='Historical HF diagnostic only')
    args=parser.parse_args()
    if not args.legacy_hf:
        arguments=['--full'] if args.full else ['--smoke','--smoke-name','smoke_mixed','--auto-full']
        os.execv(sys.executable,[sys.executable,'-u','-m','recipe.agent_benchmarks.v4_alfworld_verl',*arguments])
        return
    root=FULL if args.full else SMOKE
    root.mkdir(parents=True,exist_ok=True)
    FULL.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT','http://127.0.0.1:28197/v1/embeddings')
    os.environ['LAYEREVO_INFERENCE_BASE_URL']=probe.BASE
    os.environ['LAYEREVO_EXTERNAL_BACKEND']='1'
    import fcntl
    lock=(root/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:asyncio.run(run(root,args.full))
    except BaseException as error:
        write(root/'supervisor_status.json',{'state':'failed','error':f'{type(error).__name__}: {error}', 'time':time.time()})
        traceback.print_exc()
        raise


if __name__=='__main__':main()

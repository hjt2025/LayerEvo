"""Continue frozen v4 ALFWorld with the original distributed VERL/vLLM backend."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from recipe.agent_benchmarks.run_suite import read,write
from recipe.math_evolution.dual_backend import DualBackend

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'runs/v4_alfworld_verl_20261215'
PRIOR=REPO/'runs/v4_alfworld_full_20261214'
REMOTE='tsinghua@219.223.185.205'


def prepare(root,smoke=False):
    from recipe.alfworld.grpo_adapter import runtime_prompt
    from recipe.alfworld.official_session import OfficialSession
    from recipe.alfworld.text_baseline import public_observation,system_prompt
    from recipe.alfworld.v21_adapter import items
    prior=read(PRIOR/'rl/config.json')
    if (root/'train/config.json').exists():
        existing=read(root/'train/config.json')
        if (set(existing['training_task_ids'])!=set(prior['train_ids'])
                or existing['environment_config']['dynamic_case_state']!=prior['state']
                or existing['base_model']!=prior['base_model']):
            raise ValueError('Frozen migration source changed')
        return existing
    ids=list(prior['train_ids'])
    if smoke:
        first=os.environ.get('LAYEREVO_V4_SMOKE_TASK','alfworld:train:pick_and_place_simple:6a552d15388b51df')
        ids.remove(first);ids.insert(0,first)
    job=root/'train';job.mkdir(parents=True,exist_ok=True)
    env={'catalog_path':str(job/'catalog.json'),'training_splits':['train'],
         'fixed_skills':prior['state']['skills'],'omit_initial_skill':True,
         'runtime_system_prompt':system_prompt(False)+'\nEvolved reusable rules:\n'+prior['state']['skills'],
         'dynamic_case_state':prior['state'],
         'sampling':{'temperature':1.,'top_p':1.,'top_k':40,'presence_penalty':2.}}
    catalog=[];rows=[];all_items=items()
    for task in ids:
        session=OfficialSession(all_items[task]['game_file'])
        try:observation=public_observation(session,session.reset())
        finally:session.close()
        catalog.append({'task_id':task,'game_file':all_items[task]['game_file'],
                        'observation':observation,'native_observation':observation,'retrieved_cases':''})
        rows.append({'task_id':task,'prompt':[{'role':'system','content':runtime_prompt(env)},
                                             {'role':'user','content':observation}]})
    write(job/'catalog.json',catalog)
    (job/'train.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    config={'adapter_module':'recipe.alfworld.v4_verl_adapter','base_model':prior['base_model'],
            'initial_adapter':None,'train':str(job/'train.jsonl'),'training_task_ids':ids,
            'test_task_ids':prior['test_ids'],'environment_config':env,
            'world_size':2,'offload':True,'train_batch_size':1,
            'max_context':32768,'max_action_tokens':4096,'max_rounds':50,
            'max_prompt_length':28608,'max_response_length':4096,
            'total_epochs':3,'total_training_steps':117,'save_freq':1 if smoke else 39,
            'stop_after_step':1 if smoke else 39,'max_actor_ckpt_to_keep':3,
            'enable_activation_offload':True,'activation_offload_backend':'torch',
            'segmented_action_training':True,'shuffle_train':False,
            'learning_rate':1e-6,'beta':.02,'lora_target_modules':'all-linear','seed':42,
            'lr_warmup_steps_ratio':0.,
            'ray_address':'219.223.187.24:6392','project_name':'layerevo_v4_alfworld_verl',
            'reward_mode':'native_success'}
    if (job/'config.json').exists():
        existing=read(job/'config.json')
        if {k:v for k,v in existing.items() if k!='stop_after_step'}!={k:v for k,v in config.items() if k!='stop_after_step'}:
            raise ValueError('Frozen VERL configuration changed')
        return existing
    write(job/'config.json',config)
    write(root/'migration.json',{'from':str(PRIOR),'executor':'VERL FSDP2 + vLLM',
          'prior_checkpoint':str(PRIOR/'rl/steps/step0001/checkpoint.pt'),
          'prior_completed_steps':1,'prior_effective_weight_updates':0,
          'optimizer_compatible_resume':False,'new_native_verl_lineage':True,
          'selected_l1_l2_node':prior['selected_l1_l2_node'],
          'frozen_skill_sha256':prior['frozen_skill_sha256'],
          'frozen_bank_sha256':prior['frozen_bank_sha256'],
          'preserved_exploratory_test':str(PRIOR/'rl/exploratory_test/summary.json'),
          'train_only':len(ids),'validation':len(prior['val_ids']),'test':len(prior['test_ids'])})
    return config


def sync(root):
    for folder in ['recipe/verl','recipe/alfworld']:
        subprocess.run(['rsync','-az','--exclude=__pycache__',str(REPO/folder)+'/',f'{REMOTE}:{REPO/folder}/'],check=True)
    subprocess.run(['ssh',REMOTE,'mkdir','-p',str(root)],check=True)
    subprocess.run(['rsync','-az',str(root)+'/',f'{REMOTE}:{root}/'],check=True)


def boundary_ready(job,step):
    checkpoint=job/f'checkpoints/global_step_{step}'
    files=[checkpoint/'data.pt']+[checkpoint/'actor'/f'{kind}_world_size_2_rank_{rank}.pt'
          for rank in range(2) for kind in ['model','optim','extra_state']]
    exported=job/f'boundary_export_{step}/export.json'
    no_update=job/'no_update.json'
    return (all(p.is_file() and p.stat().st_size for p in files)
            and (job/f'segment_updates/step{step:04d}.json').exists()
            and (exported.exists() or (no_update.exists() and read(no_update).get('step')==step)))


class EvaluationEnvironment:
    from recipe.alfworld.grpo_adapter import TextEnvironment
    step=TextEnvironment.step
    score=TextEnvironment.score
    observe_generation=TextEnvironment.observe_generation
    mark_truncated=TextEnvironment.mark_truncated
    close=TextEnvironment.close

    def __init__(self,task,state):
        from recipe.alfworld.official_session import OfficialSession
        from recipe.alfworld.text_baseline import public_observation,system_prompt
        from recipe.alfworld.v21_adapter import items
        self.task_id=task;self.dynamic_case_state=state
        self.session=OfficialSession(items()[task]['game_file'])
        self.done=self.truncated=False;self.truncation_reason=None
        try:observation=public_observation(self.session,self.session.reset())
        except BaseException:self.session.close();raise
        self.conversation=[{'role':'system','content':system_prompt(False)+'\nEvolved reusable rules:\n'+state['skills']},
                           {'role':'user','content':observation}]


async def evaluate(root,ids,state):
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from recipe.verl.dynamic_episode import run_dynamic_episode
    if (root/'summary.json').exists():return read(root/'summary.json')
    root.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(REPO/'.models/Qwen3.5-4B',local_files_only=True)
    clients=[AsyncOpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=1200,max_retries=2)
             for port in [18090,18091]]
    semaphore=asyncio.Semaphore(8)
    async def one(index,task):
        path=root/f'task{index:03d}/result.json'
        if path.exists():return read(path)
        async with semaphore:
            env=EvaluationEnvironment(task,state)
            async def generate(prompt,budget,request_id):
                response=await clients[index%2].completions.create(model='qwen3.5-4b',prompt=prompt,
                    max_tokens=budget,temperature=1.,top_p=1.,presence_penalty=2.,seed=9000+index,
                    logprobs=1,extra_body={'top_k':40,'return_token_ids':True,'add_special_tokens':False})
                choice=response.choices[0]
                return SimpleNamespace(token_ids=choice.token_ids,log_probs=choice.logprobs.token_logprobs,
                                       stop_reason=choice.finish_reason,extra_fields={})
            result=await run_dynamic_episode(env.conversation,tokenizer,generate,env,path.parent,
                                             32768,4096,50)
            row={'task_id':task,'passed':bool(result['reward_score'])};write(path,row)
            return row
    try:rows=await asyncio.gather(*(one(i,t) for i,t in enumerate(ids)))
    finally:
        for client in clients:await client.close()
    summary={'state':'complete','total':len(ids),'passed':sum(row['passed'] for row in rows),
             'accuracy':sum(row['passed'] for row in rows)/len(ids),'errors':0,'rows':rows}
    write(root/'summary.json',summary);return summary


async def run(root,smoke=False):
    root.mkdir(parents=True,exist_ok=True)
    backend=DualBackend(root,tool_calling=True)
    config=prepare(root,smoke)
    prior=read(PRIOR/'rl/config.json');results=[]
    await backend.stop();await asyncio.to_thread(sync,root)
    for epoch in range(1,(1 if smoke else 3)+1):
        boundary=1 if smoke else 39*epoch
        receipt=root/f'epoch{epoch:02d}/result.json'
        if receipt.exists():results.append(read(receipt));continue
        config['stop_after_step']=boundary;write(root/'train/config.json',config)
        write(root/'status.json',{'state':'running','stage':'verl_train','epoch':epoch,
                                 'target_step':boundary,'time':time.time()})
        await backend.stop()
        if not boundary_ready(root/'train',boundary):
            process=await asyncio.create_subprocess_exec('bash',str(REPO/'recipe/verl/run_dual_job.sh'),str(root/'train'))
            if await process.wait():raise RuntimeError('VERL training failed; inspect service.log and train logs')
        audit=read(root/f'train/segment_updates/step{boundary:04d}.json')
        if audit['episodes']!=8 or audit['trained_action_tokens']!=audit['episode_generated_tokens']:
            raise ValueError('Native VERL action alignment acceptance failed')
        adapter=root/f'train/boundary_export_{boundary}/lora_adapter'
        export_receipt=root/f'train/boundary_export_{boundary}/export.json'
        if not export_receipt.exists():
            no_update=root/'train/no_update.json'
            if not no_update.exists() or read(no_update).get('step')!=boundary:
                raise ValueError('Missing validated exported adapter')
            adapter=None
        elif read(export_receipt)['lora_b_absolute_sum']<=0:
            raise ValueError('Exported adapter has no effective update')
        elif hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()!=read(export_receipt)['weights_sha256']:
            raise ValueError('Exported adapter differs from its validated receipt')
        if smoke and adapter is None:raise ValueError('Flat-reward smoke has no weight update; retain it and use another train task')
        state={**prior['state'],'adapter':str(adapter) if adapter else None}
        await backend.ensure(state['adapter'])
        validation=await evaluate(root/f'epoch{epoch:02d}/val',prior['val_ids'][:2] if smoke else prior['val_ids'],state)
        result={'epoch':epoch,'step':boundary,'adapter':state['adapter'],'val':validation,'alignment':audit}
        write(receipt,result);results.append(result)
    await backend.stop()
    if smoke:
        if not results[0]['adapter']:raise ValueError('Smoke requires a real optimizer weight update')
        write(root/'acceptance.json',{'state':'passed','executor':'VERL/vLLM',
              'actual_update':True,'result':results[0],'time':time.time()})
        write(root/'status.json',{'state':'complete','scope':'one-update VERL acceptance, not a benchmark score'})
        return
    winner=min(results,key=lambda row:(-row['val']['accuracy'],row['epoch']))
    write(root/'selected_rl.json',winner)
    await backend.ensure(winner['adapter'])
    final=await evaluate(root/'final_test',prior['test_ids'],{**prior['state'],'adapter':winner['adapter']})
    write(root/'summary.json',{'state':'complete','scope':'full v4 ALFWorld with VERL/vLLM',
          'exploratory_test':read(PRIOR/'rl/exploratory_test/summary.json'),
          'exploratory_executor':'preserved HF evaluation before migration',
          'rl_rounds':results,'selected_rl':winner,'final_test':final,'test_used_for_selection':False})
    write(root/'status.json',{'state':'complete','time':time.time()})
    await backend.stop()
    subprocess.run(['systemctl','--user','start','layerevo-grpo-after-v3.service'],check=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--auto-full',action='store_true')
    parser.add_argument('--smoke-name',choices=['smoke','smoke_mixed'],default='smoke')
    args=parser.parse_args()
    if args.smoke and args.full:parser.error('--smoke and --full are mutually exclusive')
    os.environ.setdefault('LAYEREVO_EMBEDDING_ENDPOINT','http://127.0.0.1:28197/v1/embeddings')
    root=ROOT/args.smoke_name if args.smoke else ROOT
    if not args.smoke:
        accepted=[p for p in ROOT.glob('smoke*/acceptance.json') if read(p).get('state')=='passed']
        if not accepted:raise ValueError('Full VERL training requires passed native update/export/reload acceptance')
    root.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(ROOT/'executor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        asyncio.run(run(root,args.smoke))
        if args.smoke and args.auto_full:asyncio.run(run(ROOT,False))
    except BaseException as error:
        write(root/'status.json',{'state':'failed','error':f'{type(error).__name__}: {error}','time':time.time()})
        raise


if __name__=='__main__':main()

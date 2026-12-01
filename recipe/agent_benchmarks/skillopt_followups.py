import argparse
import asyncio
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import shutil
import time

from recipe.agent_benchmarks.provider import MODEL
from recipe.agent_benchmarks.run_suite import read, write
from recipe.math_evolution.dual_backend import DualBackend, REPO, REMOTE, health
from recipe.officeqa import v17 as office
from recipe.officeqa.vendor.skillopt import offline, tool_runtime
from recipe.spreadsheet_evolution import v17 as sheet

RUNS = REPO/'runs'
BATCH = os.environ.get('LAYEREVO_RUN_BATCH', '20261118')
FOLLOWUPS_ROOT = Path(os.environ.get('FOLLOWUPS_RUN_ROOT', str(RUNS/'skillopt_followups_20261118')))
SOURCES = {'spreadsheetbench': Path(os.environ.get('SPREADSHEET_RUN_ROOT', str(RUNS/'spreadsheetbench_v17_skillopt400_20261118'))),
           'officeqa': office.ROOT}
ENV = Path('/home/tsinghua/.venvs/layerevo-verl')


async def command(args, log=None):
    handle = log.open('a') if log else None
    try:
        proc = await asyncio.create_subprocess_exec(*map(str,args), cwd=REPO, stdout=handle, stderr=handle)
        if await proc.wait():
            raise RuntimeError(f'Follow-up command failed: {args[0]}')
    finally:
        if handle:
            handle.close()


async def wait_for(root, path):
    while not path.exists() or read(path).get('state') != 'complete':
        write(root/'status.json', {'state':'queued','after':str(path),'time':time.time()})
        await asyncio.sleep(30)


def continuation_root(name):
    return RUNS/f'{name}_v17_l1_epochs456_{BATCH}'


async def continue_l1(name):
    parent = SOURCES[name]; root = continuation_root(name); root.mkdir(parents=True,exist_ok=True)
    await wait_for(root,parent/'summary.json')
    ready = read(parent/'backend_state.json')
    if ready.get('adapter') or not ready.get('tool_calling') or not health(18090) or not health(18091):
        raise RuntimeError('Concurrent L1 requires healthy shared raw-model replicas')
    write(root/'backend_state.json',ready)
    for file in ['splits.json','split_manifest.json','train_items.json','val_items.json','test_items.json']:
        if not (root/file).exists():
            shutil.copyfile(parent/file,root/file)
    write(root/'manifest.json', {**read(parent/'manifest.json'), 'parent':str(parent),
        'epochs':[4,5,6], 'continuation':'accepted skill plus complete accumulated training memory',
        'reuse_baseline':True})
    module = office if name == 'officeqa' else sheet
    options = {'phase_runner':office.phase,'split_validator':office.validate_splits,
               'base_protocol':office.PROTOCOL} if name == 'officeqa' else {}
    await sheet.run(root,parent/'summary.json',tag=root.name,continuation=parent,**options)


def select_l1(name):
    source = SOURCES[name]; continued = continuation_root(name)
    original = read(source/'summary.json'); later = read(continued/'summary.json')
    # Continuation already retains the earlier best when later epochs regress.
    if later['selected_test_score'] < original['selected_test_score']:
        raise ValueError('L1 continuation lost the original selection threshold')
    return deepcopy(later['selected_state']), later['selected_test_score']


def prepare_rl(root,name,state):
    splits=read(SOURCES[name]/'splits.json'); ids=splits['train']+splits['val']
    catalog={}
    if name=='officeqa':
        for task,item in office.items().items():
            if task not in ids:
                continue
            docs=[str(office.DEFAULT_DOCS.resolve())]
            candidates=tool_runtime.resolve_candidate_files(item['source_files'],docs)
            oracle=tool_runtime.build_oracle_parsed_pages_context(item['source_files'],item['source_docs'],docs,
                evidence_note='Treat it as primary document evidence and combine it with local document tool evidence when useful.')
            prompt=[{'role':'system','content':offline._build_system(state['skills'],search_mode='offline',use_local_tools=True,max_tool_turns=24)},
                    {'role':'user','content':offline._build_user(item,candidates,search_mode='offline',max_tool_turns=24,oracle_context=oracle)}]
            catalog[task]={'prompt':prompt,'answer':item['answer'],'source_files':item['source_files']}
    else:
        data={str(r['id']):r for r in read(sheet.BENCH/'data/spreadsheetbench_verified_400/dataset.json')}
        evidence=read(SOURCES[name]/'epoch01/train/sample01.json')
        by_id={r['task_id']:r for r in evidence}
        for task in ids:
            prompt=by_id[task]['initial_observation'].split('\n\n### Frozen execution strategy for this experiment\n')[0]
            if state['skills']:
                prompt+='\n\n### Frozen execution strategy for this experiment\n'+state['skills']
            catalog[task]={'prompt':[{'role':'user','content':prompt}],'task':data[task]}
    job=root/'train';job.mkdir(parents=True,exist_ok=True)
    write(job/'catalog.json',catalog)
    rows=[{'task_id':task,'prompt':catalog[task]['prompt']} for task in ids]
    import json
    (job/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    config={'adapter_module':'recipe.agent_benchmarks.skillopt_rl_adapter','base_model':MODEL,
        'initial_adapter':None,'world_size':2,'train_batch_size':1,'train':str(job/'train.jsonl'),
        'training_task_ids':ids,'test_task_ids':splits['test'],
        'environment_config':{'benchmark':name,'catalog_path':str(job/'catalog.json'),
            'docs_dir':str(office.DEFAULT_DOCS.resolve()),
            'sampling':{'temperature':1.,'top_p':1.,'top_k':40,'presence_penalty':2.}},
        'max_context':49152,'max_action_tokens':16384 if name=='officeqa' else 4096,
        'max_rounds':24 if name=='officeqa' else 30,'max_prompt_length':16384,'max_response_length':32768,
        'total_epochs':3,'total_training_steps':3*len(ids),'save_freq':len(ids),
        'max_actor_ckpt_to_keep':2,'enable_activation_offload':True,'activation_offload_backend':'torch',
        'learning_rate':1e-6,'beta':.02,'lora_target_modules':'all-linear','seed':42,
        'ray_address':'219.223.187.24:6392','project_name':f'layerevo_{name}_v17_grpo',
        'reward_mode':'native_success'}
    from recipe.agent_benchmarks.skillopt_rl_adapter import load_training_rows
    load_training_rows(config)
    return config


async def sync_training(name):
    folders=['recipe/agent_benchmarks','recipe/officeqa','recipe/spreadsheet_evolution','recipe/alfworld',
             'benchmarks/officeqa','data/officeqa']
    if name=='spreadsheetbench':
        folders+=['benchmarks/spreadsheetbench','.external/SpreadsheetBench/inference',
                  '.external/SpreadsheetBench/evaluation',
                  '.external/SpreadsheetBench/data/spreadsheetbench_verified_400',
                  '.external/SpreadsheetBench/data/spreadsheetbench_verified_400_gt']
    for folder in folders:
        await command(['rsync','-az','--mkpath','--exclude=__pycache__','--exclude=outputs/',
                       str(REPO/folder)+'/',f'{REMOTE}:{REPO/folder}/'])


async def rl(name):
    source=continuation_root(name);root=RUNS/f'{name}_v17_grpo3_{BATCH}';root.mkdir(parents=True,exist_ok=True)
    await wait_for(root,source/'summary.json')
    if (root/'summary.json').exists():
        return
    state,before=select_l1(name)
    write(root/'fixed_state.json',state)
    (root/'fixed_skill.md').write_text(state['skills'])
    config=prepare_rl(root,name,state);job=root/'train'
    write(job/'preserve_checkpoints.json',{'reason':'pending epoch evaluation and exact training resume'})
    write(root/'manifest.json',{'benchmark':name,'epochs':3,'fixed_l1_source':str(source),
        'before_rl':before,'base_model':MODEL,'evolved_layers':['L3 RL'],'reward':'terminal native correctness 0/1',
        'selection':'test every epoch; best of three trained checkpoints; earliest wins ties',
        'test_selected_exploratory':True,'training_tasks':len(config['training_task_ids']),
        'rollouts_per_prompt':8,'lora_rank':16,'lora_alpha':32,'lora_target_modules':'all-linear',
        'learning_rate':1e-6,'save':'once per epoch','gpus':2,
        'max_context':config['max_context'],'max_response_tokens_including_feedback':config['max_response_length']})
    await sync_training(name)
    backend=DualBackend(root,tool_calling=True);records=[]
    for epoch in range(1,4):
        folder=root/f'epoch{epoch:02d}';folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():
            records.append(read(folder/'result.json'));continue
        step=epoch*len(config['training_task_ids'])
        checkpoint=job/f'checkpoints/global_step_{step}'
        if not checkpoint.exists():
            write(job/'config.json',{**config,'stop_after_step':step})
            await backend.stop()
            write(root/'status.json',{'state':'running','stage':'rl_train','epoch':epoch,'target_step':step,'time':time.time()})
            await command(['bash',REPO/'recipe/verl/run_dual_job.sh',job],job/'train.log')
        exported=job/f'boundary_export_{step}/export.json'
        if not exported.exists() and not (job/'no_update.json').exists():
            await command([ENV/'bin/python','-m','recipe.verl.export_adapter','--checkpoint',checkpoint/'actor',
                '--output',job/f'boundary_export_{step}','--base-model',MODEL,'--exclude-modules','.*visual.*'],folder/'export.log')
        adapter=read(exported)['adapter'] if exported.exists() else None
        await backend.ensure(adapter)
        write(root/'status.json',{'state':'running','stage':'rl_test','epoch':epoch,'time':time.time()})
        test=await (office.phase if name=='officeqa' else sheet.phase)(folder/'test',
            config['test_task_ids'],{**state,'adapter':adapter},1,f'{root.name}-e{epoch}')
        row={'epoch':epoch,'step':step,'test':test,'adapter':adapter}
        write(folder/'result.json',row);records.append(row);write(root/'epoch_results.json',records)
    selected=max(records,key=lambda r:(r['test']['passed'],-r['epoch']))
    write(root/'summary.json',{'state':'complete','epochs':records,'selected_epoch':selected['epoch'],
        'adapter':selected['adapter'],'test':selected['test'],'before_rl':before,'test_selected_exploratory':True})
    write(root/'status.json',{'state':'complete','time':time.time()})


async def run(root):
    write(root/'status.json',{'state':'running','stage':'independent L1 continuations wait for their own parents',
                             'parallel_benchmarks':True,'time':time.time()})
    await asyncio.gather(*(continue_l1(name) for name in ['spreadsheetbench','officeqa']))
    write(root/'l1_complete.json', {'state':'complete','time':time.time()})
    priority = root/'priority_after_l1.json'
    if priority.exists():
        await wait_for(root, Path(read(priority)['summary']))
    for name in ['spreadsheetbench','officeqa']:
        write(root/'status.json',{'state':'running','experiment':name,'stage':'RL three epochs','time':time.time()})
        await rl(name)
    write(root/'summary.json',{'state':'complete','time':time.time()})
    write(root/'status.json',{'state':'complete','time':time.time()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    root=parser.parse_args().output.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    asyncio.run(run(root))


if __name__=='__main__':
    main()

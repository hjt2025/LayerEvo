import asyncio
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

from recipe.math_evolution import run_experiment as base
from recipe.math_evolution.model_service import ModelService
from recipe.math_evolution.run_l3_tuning import train
from recipe.math_evolution.tasks import load_tasks
from recipe.math_evolution.workflow import workflow_steps


def make_trials(plan):
    trials=[]
    for samples in plan['samples']:
        for lr in plan['learning_rates']:
            previous=None
            for epochs in plan['epochs']:
                name=f'n{samples}_lr{lr:.0e}_ep{epochs}'.replace('e-0','e-')
                trials.append({'name':name,'samples':samples,'learning_rate':lr,'epochs':epochs,
                    'preserve_data_order':True,'parent':previous})
                previous=name
    return trials


def copy_records(source, destination, allowed):
    destination.mkdir(parents=True,exist_ok=True)
    for f in (source/'records').glob('*.json'):
        row=base.read(f)
        if row['task_id'] not in allowed:continue
        target=destination/f'{row["task_id"].replace(":","_")}_{row["sample_index"]:02d}.json'
        if not target.exists():shutil.copy2(f,target)


def initialize_checkpoint(args,trial,plan):
    output=args.output/trial['name']/'training'
    checkpoint=output/'training_checkpoint.pt'
    if checkpoint.exists() or (output/'result.json').exists():return
    previous=None
    if trial['parent']:
        previous=args.output/trial['parent']/'training'
    elif trial['samples']==1024 and trial['learning_rate']==2e-5:
        previous=Path(plan['carry_training_checkpoint'])
    if previous is None or not (previous/'training_checkpoint.pt').exists():return
    metadata=base.read(previous/'manifest.json')
    expected=plan['training_pool_ids'][:trial['samples']]
    if (metadata['training_ids']!=expected or metadata['rank']!=16 or
        metadata['learning_rate']!=trial['learning_rate'] or metadata['batch_size']!=4 or
        metadata['gradient_accumulation']!=2):
        raise ValueError('Parent checkpoint does not match training data order and hyperparameters')
    output.mkdir(parents=True,exist_ok=True)
    shutil.copy2(previous/'training_checkpoint.pt',checkpoint)
    base.write(output/'inherited_checkpoint.json',{'source':str(previous),
        'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'reason':'Continue identical optimizer and sample schedule into the next epoch, or resume migrated partial training',
        'time':time.time()})


def release_merge(args,result):
    path=Path(result['merged_model']).resolve()
    if not path.is_relative_to(args.output.resolve()) or path.name!='merged_model':return
    if path.exists():shutil.rmtree(path)
    base.write(path.parent/'merged_model_release.json',{'retained':False,'adapter':result['adapter'],
        'base_model':str(args.tokenizer.resolve()),
        'reason':'Validation complete; preserve adapter and optimizer checkpoint; rebuild merged weights from base plus adapter if needed',
        'time':time.time()})


async def ensure_merge(args,service,result):
    path=Path(result['merged_model'])
    if (path/'config.json').exists() and list(path.glob('*.safetensors')):return
    await service.stop()
    base.status(args,phase='rebuild_candidate_merge',state='running',adapter=result['adapter'])
    command=[str(base.REPO/'.venv-math-l3/bin/python'),'-u','-m','recipe.math_evolution.merge_lora',
        '--model',str(args.tokenizer.resolve()),'--adapter',result['adapter'],'--output',str(path)]
    with (path.parent/'merge_rebuild.log').open('a') as log:
        child=await asyncio.create_subprocess_exec(*command,cwd=base.REPO,stdout=log,
            stderr=asyncio.subprocess.STDOUT,env=dict(os.environ,PYTORCH_ALLOC_CONF='expandable_segments:True'))
        try:
            code=await asyncio.wait_for(child.wait(),timeout=600)
            if code:raise RuntimeError(f'Adapter merge reconstruction failed: {path}')
        finally:
            if child.returncode is None:child.kill();await child.wait()
    base.write(path.parent/'merge_rebuild.json',{'adapter':result['adapter'],'command':command,'time':time.time()})


async def pipeline(args):
    from transformers import AutoTokenizer
    plan=base.read(args.output/'split_plan.json')
    source=Path(plan['source']);legacy=Path(plan['legacy_tuning'])
    original=base.read(source/'manifest.json')
    for key in ['temperature','top_p','top_k','presence_penalty','seed']:setattr(args,key,original[key])
    args.disable_thinking=not original['thinking'];args.max_tokens=original['requested_max_tokens']
    data=args.output/'verified_sft_ordered.jsonl'
    if hashlib.sha256(data.read_bytes()).hexdigest()!=plan['data_sha256']:
        raise ValueError('Expanded training data changed')
    ids=plan['validation_ids'];allowed=set(ids)
    if len(allowed)!=256 or allowed&set(plan['training_pool_ids']):
        raise ValueError('Expected 256 validation tasks disjoint from every grid training subset')
    known={task.metadata['task_id']:task for task in load_tasks('dapo',args.data_dir)}
    tasks=[replace(known[key],metadata={**known[key].metadata,'split':'validation'}) for key in ids]
    baseline_prompt=args.output/'baseline_prompt.j2'
    baseline_prompt.write_text((source/'baseline_prompt.j2').read_text())
    prompt=args.output/'validation_prompt.j2'
    prompt.write_text((source/'evolution/epoch1_batch2/candidate_prompt.j2').read_text())
    workflow=workflow_steps(base.read(source/'evolution/epoch1_batch2/outcome.json')['incumbent']['rules'])
    trials=make_trials(plan)
    manifest={**plan,'trials':trials,'grid_trials':len(trials),'workflow':workflow,
        'generation':{key:original[key] for key in ['model','temperature','top_p','top_k','presence_penalty','thinking','requested_max_tokens','seed']},
        'selection':'Evaluate all 36 grid configurations; select highest DAPO validation correct count; ties retain the earlier candidate',
        'epoch_reuse':'Same data, seed and optimizer schedule: epoch 2 resumes epoch 1; epoch 3 resumes epoch 2. All epoch snapshots are separately evaluated.',
        'storage':'Retain every adapter and optimizer checkpoint, plus the best full merged model. Release other newly generated merges after validation.',
        'test_scope':'AIME remains untouched by this grid search'}
    path=args.output/'manifest.json'
    if path.exists() and base.read(path)!=manifest:raise ValueError('Grid configuration changed on resume')
    base.write(path,manifest)
    if not (args.output/'worker_control.json').exists():
        base.write(args.output/'worker_control.json',{'workers':args.workers,'max_workers':32,'time':time.time()})
    with (args.output/'capacity_guard.log').open('a') as log:
        subprocess.Popen([str(base.REPO/'.venv/bin/python'),'-u','-m','recipe.math_evolution.watch_capacity',
            '--output',str(args.output),'--max-workers','32'],cwd=base.REPO,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    copy_records(source/'validation_baseline',args.output/'baseline_raw/records',allowed)
    copy_records(source/'gate_epoch1_batch2',args.output/'baseline_l2/records',allowed)
    copy_records(legacy/'existing_1024_lr5e5_ep1/validation',args.output/'legacy_candidate/validation/records',allowed)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    service=ModelService(args.output,args.tokenizer)
    outcomes=[]
    best=base.read(args.output/'best.json') if (args.output/'best.json').exists() else None
    best_raw=base.read(args.output/'best_standalone.json') if (args.output/'best_standalone.json').exists() else None
    base.write(args.output/'comparison_policy.json',{'standalone':'L3 alone versus raw baseline',
        'combined':'L2 plus L3 versus L2 baseline','accepted':'Improves either corresponding baseline',
        'backfill':'Previously completed combined evaluations remain; add standalone evaluations for the same adapters',
        'storage_override':'Keep both standalone and combined leaders as full models; all adapters retained'})
    try:
        # Finish the already-running configuration before starting the new baselines.
        initialize_checkpoint(args,trials[0],plan)
        await train(args,service,trials[0],data)
        await service.ensure(args.tokenizer)
        raw=await base.run_phase(args,tokenizer,'baseline_raw',tasks,baseline_prompt,per_record=True)
        incumbent=await base.run_phase(args,tokenizer,'baseline_l2',tasks,prompt,workflow=workflow,per_record=True)
        legacy_result=base.read(Path(plan['legacy_candidate'])/'training/result.json')
        await service.ensure(legacy_result['merged_model'])
        legacy_summary=await base.run_phase(args,tokenizer,'legacy_candidate/validation',tasks,prompt,workflow=workflow,per_record=True)
        legacy_standalone=await base.run_phase(args,tokenizer,'legacy_candidate/standalone_validation',tasks,
            baseline_prompt,per_record=True)
        base.write(args.output/'legacy_candidate/outcome.json',{'training':legacy_result,
            'validation':legacy_summary,'delta_vs_l2_correct':legacy_summary['correct']-incumbent['correct'],
            'standalone_validation':legacy_standalone,'delta_vs_raw_correct':legacy_standalone['correct']-raw['correct'],
            'scope':'Previous candidate used mixed batch 6 then 4; evaluated separately from the 36 fixed-batch configurations'})
        for index,trial in enumerate(trials,1):
            folder=args.output/trial['name'];done=folder/'outcome.json'
            if done.exists():outcome=base.read(done)
            else:
                if shutil.disk_usage(args.output).free<18*2**30:
                    raise RuntimeError('Insufficient disk for a candidate merge; all completed adapters and checkpoints retained')
                initialize_checkpoint(args,trial,plan)
                result=await train(args,service,trial,data)
                await service.ensure(result['merged_model'])
                measured=await base.run_phase(args,tokenizer,trial['name']+'/validation',tasks,prompt,workflow=workflow,per_record=True)
                outcome={'candidate':trial,'training':result,'validation':measured,
                    'delta_vs_l2_correct':measured['correct']-incumbent['correct'],
                    'accepted':measured['correct']>incumbent['correct'],'trial_index':index}
                base.write(done,outcome)
            if 'standalone_validation' not in outcome:
                await ensure_merge(args,service,outcome['training'])
                await service.ensure(outcome['training']['merged_model'])
                standalone=await base.run_phase(args,tokenizer,trial['name']+'/standalone_validation',tasks,
                    baseline_prompt,per_record=True)
                outcome.update(standalone_validation=standalone,
                    delta_vs_raw_correct=standalone['correct']-raw['correct'],
                    improves_raw_baseline=standalone['correct']>raw['correct'],
                    improves_l2_baseline=outcome['validation']['correct']>incumbent['correct'])
                outcome['accepted']=outcome['improves_raw_baseline'] or outcome['improves_l2_baseline']
                base.write(done,outcome)
            outcomes.append(outcome)
            previous_best=best;previous_raw=best_raw
            if best is None or outcome['validation']['correct']>best['validation']['correct'] or outcome['candidate']['name']==best['candidate']['name']:best=outcome
            if best_raw is None or outcome['standalone_validation']['correct']>best_raw['standalone_validation']['correct']:best_raw=outcome
            base.write(args.output/'outcomes.json',outcomes)
            base.write(args.output/'best.json',best)
            base.write(args.output/'best_standalone.json',best_raw)
            cached=[base.read(f) for f in args.output.glob('n*/outcome.json')]
            base.write(args.output/'grid_progress.json',{'completed':len(outcomes),'total':len(trials),
                'combined_completed':len(cached),'standalone_completed':sum('standalone_validation' in row for row in cached),
                'best_candidate':best['candidate']['name'],'best_correct':best['validation']['correct'],
                'best_standalone_candidate':best_raw['candidate']['name'],
                'best_standalone_correct':best_raw['standalone_validation']['correct'],'raw_baseline_correct':raw['correct'],
                'incumbent_correct':incumbent['correct'],'validation_total':256,'time':time.time()})
            # Stop serving a merge before releasing it; adapters and optimizer states persist.
            await service.ensure(args.tokenizer)
            retained={best['candidate']['name'],best_raw['candidate']['name']}
            for row in [outcome,previous_best,previous_raw]:
                if row is not None and row['candidate']['name'] not in retained:release_merge(args,row['training'])
            print(f'GRID_PROGRESS {len(outcomes)}/{len(trials)} {trial["name"]} correct={outcome["validation"]["correct"]}/256',flush=True)
        base.write(args.output/'comparison.json',{'validation_total':256,'raw_baseline':raw,
            'l2_baseline':incumbent,'legacy_candidate':legacy_summary,'legacy_standalone':legacy_standalone,
            'outcomes':outcomes,'best':best,
            'best_standalone':best_raw,
            'improves_raw_baseline':best_raw['standalone_validation']['correct']>raw['correct'],
            'improves_l2_baseline':best['validation']['correct']>incumbent['correct'],
            'accepted':best['validation']['correct']>incumbent['correct'] or best_raw['standalone_validation']['correct']>raw['correct'],
            'scope':'Complete 36-configuration tuning grid; AIME not evaluated; original free evolution remains paused'})
        base.status(args,phase='complete',state='complete',completed=len(outcomes),total=len(trials))
    except BaseException:
        await service.ensure(args.tokenizer)
        raise


if __name__=='__main__':
    args=base.parse_args()
    args.output=args.output.resolve()
    if args.supervise:base.supervise(args,module='recipe.math_evolution.run_l3_grid')
    else:asyncio.run(pipeline(args))

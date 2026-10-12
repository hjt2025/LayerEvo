import asyncio
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from recipe.math_evolution import run_experiment as base
from recipe.math_evolution.model_service import ModelService
from recipe.math_evolution.tasks import load_tasks
from recipe.math_evolution.workflow import workflow_steps


async def train(args, service, candidate, data):
    output=args.output/candidate['name']/'training'
    done=output/'result.json'
    if done.exists():return base.read(done)
    output.mkdir(parents=True,exist_ok=True)
    base.status(args,phase='prepare_l3_training',state='running',candidate=candidate['name'],
        unique_examples=candidate['samples'],epochs=candidate['epochs'],
        learning_rate=candidate['learning_rate'],batch_size=4,gradient_accumulation=2)
    await service.stop()
    command=[str(base.REPO/'.venv-math-l3/bin/python'),'-u','-m','recipe.math_evolution.train_lora',
        '--model',str(args.tokenizer.resolve()),'--data',str(data),'--output',str(output),
        '--rank','16','--learning-rate',str(candidate['learning_rate']),
        '--max-samples',str(candidate['samples']),'--epochs',str(candidate['epochs']),
        '--max-steps',str((candidate['samples']*candidate['epochs']+7)//8),
        '--batch-size','4','--gradient-accumulation','2','--seed','6000','--merge']
    if candidate.get('preserve_data_order'):command+=['--preserve-data-order']
    base.write(output/'command.json',{'command':command,'env':{'PYTORCH_ALLOC_CONF':'expandable_segments:True'}})
    with (output/'train.log').open('a') as log:
        child=await asyncio.create_subprocess_exec(*command,cwd=base.REPO,
            env=dict(os.environ,PYTORCH_ALLOC_CONF='expandable_segments:True'),
            stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
        base.write(args.output/'child.json',{'pid':child.pid,'candidate':candidate['name'],'time':time.time()})
        try:
            while line:=await child.stdout.readline():
                text=line.decode(errors='replace');log.write(text);log.flush()
                try:
                    row=json.loads(text)
                    if row.get('stage')=='l3_training':
                        base.status(args,phase='l3_training',state='running',candidate=candidate['name'],**row)
                        print(text,end='',flush=True)
                except ValueError:pass
            code=await child.wait()
            if code:raise RuntimeError(f'Training failed for {candidate["name"]}; inspect {output}/train.log')
        finally:
            if child.returncode is None:child.kill();await child.wait()
    result=base.read(done)
    if result['unique_examples']!=candidate['samples'] or result['sample_presentations']!=candidate['samples']*candidate['epochs']:
        raise RuntimeError('Training did not consume the planned complete examples and epochs')
    return result


async def pipeline(args):
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True,exist_ok=True)
    source=base.read(args.source/'manifest.json')
    for key in ['temperature','top_p','top_k','presence_penalty','seed']:setattr(args,key,source[key])
    args.disable_thinking=not source['thinking'];args.max_tokens=source['requested_max_tokens']
    incumbent=base.read(args.source/'evolution/epoch1_batch2/outcome.json')['incumbent']
    all_tasks={task.metadata['task_id']:task for task in load_tasks('dapo',args.data_dir)}
    validation=[replace(all_tasks[key],metadata={**all_tasks[key].metadata,'split':'validation'})
        for key in source['validation_ids']]
    prompt=args.output/'validation_prompt.j2'
    prompt.write_text((args.source/'evolution/epoch1_batch2/candidate_prompt.j2').read_text())
    workflow=workflow_steps(incumbent['rules'])
    data=args.candidate/'verified_sft.jsonl'
    train_ids={json.loads(line)['task_id'] for line in data.read_text().splitlines() if line.strip()}
    if train_ids&set(source['validation_ids']) or not train_ids<=set(source['training_ids']):
        raise ValueError('SFT pool must contain only source evolution tasks')
    trials=[
        {'name':'existing_1024_lr5e5_ep1','samples':1024,'learning_rate':5e-5,'epochs':1,
            'existing_result':str(args.candidate/'training/result.json')},
        {'name':'n1024_lr2e5_ep1','samples':1024,'learning_rate':2e-5,'epochs':1},
        {'name':'n1024_lr2e5_ep2','samples':1024,'learning_rate':2e-5,'epochs':2},
        {'name':'n4096_lr2e5_ep1','samples':4096,'learning_rate':2e-5,'epochs':1},
        {'name':'n4096_lr1e5_ep2','samples':4096,'learning_rate':1e-5,'epochs':2},
    ]
    manifest={'source':str(args.source),'existing_candidate':str(args.candidate),
        'validation_ids':source['validation_ids'],'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
        'incumbent_correct':incumbent['gate_correct'],'raw_baseline_correct':105,
        'workflow':workflow,'prompt_sha256':hashlib.sha256(prompt.read_bytes()).hexdigest(),
        'generation':{k:source[k] for k in ['model','temperature','top_p','top_k','presence_penalty','thinking','requested_max_tokens','seed']},
        'trials':trials,'rank':16,'training_batch_size':4,'gradient_accumulation':2,
        'selection':'Stop at first candidate strictly exceeding incumbent on the same 128 DAPO validation tasks; retain incumbent if none improves',
        'scope':'Hyperparameter tuning on DAPO validation. AIME is not used for tuning or training.'}
    path=args.output/'manifest.json'
    if path.exists() and base.read(path)!=manifest:raise ValueError('Tuning configuration changed on resume')
    base.write(path,manifest)
    if not (args.output/'worker_control.json').exists():
        base.write(args.output/'worker_control.json',{'workers':args.workers,'max_workers':32,'time':time.time()})
    with (args.output/'capacity_guard.log').open('a') as log:
        subprocess.Popen([str(base.REPO/'.venv/bin/python'),'-u','-m','recipe.math_evolution.watch_capacity',
            '--output',str(args.output),'--max-workers','32'],stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=base.REPO)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    service=ModelService(args.output,args.tokenizer)
    outcomes=[]
    try:
        for candidate in trials:
            folder=args.output/candidate['name'];done=folder/'outcome.json'
            if done.exists():outcomes.append(base.read(done))
            else:
                result=base.read(Path(candidate['existing_result'])) if candidate.get('existing_result') else await train(args,service,candidate,data)
                await service.ensure(result['merged_model'])
                measured=await base.run_phase(args,tokenizer,candidate['name']+'/validation',validation,prompt,
                    workflow=workflow,per_record=True)
                outcome={'candidate':candidate,'training':result,'validation':measured,
                    'delta_vs_incumbent_correct':measured['correct']-incumbent['gate_correct'],
                    'accepted':measured['correct']>incumbent['gate_correct']}
                base.write(done,outcome);outcomes.append(outcome)
                base.write(args.output/'outcomes.json',outcomes)
                print('L3_TUNING_OUTCOME '+json.dumps({'candidate':candidate['name'],
                    'correct':measured['correct'],'accepted':outcome['accepted']}),flush=True)
            if outcomes[-1]['accepted']:break
        best=max(outcomes,key=lambda row:row['validation']['correct'])
        await service.ensure(args.tokenizer)
        base.write(args.output/'comparison.json',{'incumbent_correct':incumbent['gate_correct'],
            'validation_total':len(validation),'outcomes':outcomes,'best':best,
            'accepted':best['accepted'],'original_experiment':'remains paused',
            'scope':'Selected on DAPO validation; final AIME performance is not yet measured'})
        base.status(args,phase='complete',state='complete')
    except BaseException:
        await service.ensure(args.tokenizer)
        raise


def extend(parser):
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)


if __name__=='__main__':
    args=base.parse_args(extend)
    args.source=args.source.resolve();args.candidate=args.candidate.resolve();args.output=args.output.resolve()
    if args.supervise:base.supervise(args,module='recipe.math_evolution.run_l3_tuning')
    else:asyncio.run(pipeline(args))

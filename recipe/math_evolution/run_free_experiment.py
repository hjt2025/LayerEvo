import asyncio
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from openai import OpenAI

from layerevo.evolution.reflection import ModelSelfReflector, ReflectionTrace
from layerevo.evolution.trajectory_analysis import analyze_trajectory, apply_edits, render_l1_rules, sample_insights, summarise_pool, synthesize_rules
from layerevo.evolution.training import TrainingSpec, training_patch
from recipe.math_evolution import run_experiment as base
from recipe.math_evolution.model_service import ModelService, LocalLoRABridge
from recipe.math_evolution.tasks import load_tasks, dataset_manifest
from recipe.math_evolution.workflow import workflow_steps


CAPABILITIES={
    'layers':['L1','L2','L3'],
    'operator_families':{'L1':['skill_library'],'L2':['workflow_graph'],'L3':['lora_sft']},
    'description':'Integer mathematics. L1 changes reusable prompt skills. L2 adds real model calls '
        'to verify, independently solve, or critique and revise. L3 actually trains and deploys LoRA weights.',
    'l1_kinds':['skill'],'max_rules':32,'max_skill_tokens':4096,
    'l2_policy_format':{'add_step':'verify_answer','instruction':'optional general mathematical instructions'},
    'l2_allowed_steps':['verify_answer','independent_solution','critique_and_revise'],
    'max_additional_calls':2,'total_output_budget':32768,
    'l3_backend':'Verified DAPO trajectories only; assistant-token loss; LoRA-SFT, one epoch, '
        'at most 1024 complete examples, at most 4096 tokens each, 128 optimizer steps',
    'l3_max_actions':3,'l3_rank_options':[4,8,16],'l3_learning_rate_range':[1e-5,1e-4],
    'constraints':'No tool/code rules, no gold answers, no AIME evidence. Every candidate is validated '
        'on a disjoint DAPO validation split. Failed candidates are reverted.',
}


class MathReflector(ModelSelfReflector):
    def _ask_json(self,prompt):
        # Adapt the native generic synthesis examples to this executable host.
        prompt=prompt.replace('pre_execution_logic_check','verify_answer').replace(
            ', "only_instruction_types": ["Cell-Level Manipulation"]','')
        return super()._ask_json(prompt)


def choose_layer(reflector, picture, rules, history, remaining_l3):
    allowed=['L1','L2']+(['L3'] if remaining_l3>0 else [])
    prompt=('Choose the next evolution action for an integer-mathematics agent. Return JSON only: '
        f'{{"layer":"{" or ".join(allowed)}","rationale":"evidence-based reason",'
        '"training_plan":{"rank":8,"learning_rate":0.00005,"max_samples":512}}. '
        'training_plan is needed only for L3. Do not assume any layer must precede another. '
        'L1 is prompt skill content; L2 is an executed sequence of additional solve/check/revise calls; '
        'L3 is actual gradient-based LoRA-SFT on verified DAPO answers. Prefer the smallest useful action. '
        f'Available layers: {allowed}. Remaining L3 jobs: {remaining_l3}.\n'
        f'Capabilities: {json.dumps(CAPABILITIES)}\nFailure picture: {picture}\n'
        f'Active rules: {json.dumps(rules)}\nPrevious validation outcomes: {json.dumps(history)}')
    retries=[]
    for attempt in range(3):
        payload,raw,response=reflector._ask_json(prompt)
        if payload.get('layer') in allowed:
            break
        retries.append({'raw_response':raw,'usage':response.usage.model_dump() if response.usage else {}})
        prompt+=f'\nYour previous selection {payload.get("layer")!r} is unavailable. Choose only from {allowed}. The L3 training budget cannot be exceeded.'
    else:
        raise ValueError('Router chose an unavailable layer after three corrective attempts')
    return payload,{'prompt':prompt,'raw_response':raw,
        'invalid_attempts':retries,
        'usage':response.usage.model_dump() if response.usage else {}}


def validate_rules(rules,tokenizer):
    if len(rules)>32:raise ValueError('The host supports at most 32 active rules')
    if any(r.get('kind','skill')!='skill' for r in rules if r['layer']=='L1'):
        raise ValueError('This host has no executable tool modules')
    if len(tokenizer.encode(render_l1_rules(rules)))>4096:
        raise ValueError('Skill prompt exceeds the 4096-token host limit')
    return workflow_steps(rules)


async def analyze_pool(args,train):
    folder=args.output/'evolution';folder.mkdir(parents=True,exist_ok=True)
    rows=base.read_phase_records(args.output/'train_baseline')
    reflector=MathReflector(base_url=args.api_base,model=args.model,max_tokens=4096,
        temperature=0.2,timeout=300,
        client=OpenAI(base_url=args.api_base,api_key='EMPTY',timeout=300,max_retries=1))
    insights={};semaphore=asyncio.Semaphore(args.workers);errors={}
    async def one(task):
        key=task.metadata['task_id'];path=folder/'analysis'/f'{key.replace(":","_")}.json'
        if path.exists():insights[key]=base.read(path)['insight'];return
        async with semaphore:
            row=rows[base.sample_key(key,0)]
            trace=ReflectionTrace(task_id=key,score=float(row['evaluation']['passed']),
                passed=row['evaluation']['passed'],task_type='integer_math',
                trajectory={'question':row['question'],'reasoning':row['thinking'],
                    'final_output':row['final_output'],'exit_reason':row['exit_reason']})
            for attempt in range(3):
                try:
                    insight,call=await asyncio.to_thread(analyze_trajectory,reflector,trace)
                    insights[key]=insight.to_record();base.write(path,{'insight':insights[key],'call':call})
                    base.status(args,phase='trajectory_analysis',completed=len(insights),total=len(train),state='running')
                    print(f'ANALYSIS {len(insights)}/{len(train)} {key}',flush=True);return
                except Exception as exc:
                    if attempt==2:errors[key]=repr(exc)
    await asyncio.gather(*(one(t) for t in train))
    if errors:
        base.write(folder/'analysis_errors.json',errors)
        raise RuntimeError(f'{len(errors)} DAPO analyses pending; checkpoints retained')
    pool=[insights[t.metadata['task_id']] for t in train]
    base.write(folder/'insights.json',pool)
    return reflector,pool,rows


async def free_evolve(args,tokenizer,train,validation,service):
    folder=args.output/'evolution';frozen=folder/'frozen.json'
    if frozen.exists():return base.read(frozen)
    reflector,pool,rows=await analyze_pool(args,train)
    picture_path=folder/'global_picture.json'
    if picture_path.exists():picture=base.read(picture_path)['text']
    else:
        picture,call=await asyncio.to_thread(summarise_pool,reflector,pool)
        base.write(picture_path,{'text':picture,'call':call})
    incumbent={'rules':[],'model_path':str(args.tokenizer.resolve()),
        'gate_correct':base.read(args.output/'validation_baseline'/'summary.json')['correct']}
    history=[];l3_count=0
    bridge=LocalLoRABridge(service,args.output)
    for epoch in range(1,args.epochs+1):
        used=set()
        for batch in range(1,args.batches+1):
            round_dir=folder/f'epoch{epoch}_batch{batch}';done=round_dir/'outcome.json'
            if done.exists():
                outcome=base.read(done);incumbent=outcome['incumbent'];history.append(outcome['summary'])
                l3_count+=outcome['summary']['layer']=='L3';used.update(outcome['sampled_ids']);continue
            round_dir.mkdir(parents=True,exist_ok=True)
            await service.ensure(incumbent['model_path'])
            base.status(args,phase='free_layer_selection',epoch=epoch,batch=batch,state='running')
            proposal=round_dir/'routing.json'
            if proposal.exists():choice=base.read(proposal)['choice']
            else:
                choice,call=await asyncio.to_thread(choose_layer,reflector,picture,incumbent['rules'],history,3-l3_count)
                base.write(proposal,{'choice':choice,'call':call})
            layer=choice['layer'];candidate={**incumbent,'rules':list(incumbent['rules'])}
            sampled=sample_insights(pool,batch_size=16,seed=args.seed+epoch*100+batch,exclude=used)
            sampled_ids=[i['task_id'] for i in sampled];used.update(sampled_ids)
            rejected=[]
            if layer in ('L1','L2'):
                edit_path=round_dir/'edits.json'
                if edit_path.exists():edit_record=base.read(edit_path)
                else:
                    payload,call=await asyncio.to_thread(synthesize_rules,reflector,sampled,incumbent['rules'],
                        host_capabilities=CAPABILITIES,previous_batches=history,locked_layer=layer)
                    rules,rejected=apply_edits(incumbent['rules'],payload['edits'],allowed_layers=['L1','L2'],
                        operator_families=CAPABILITIES['operator_families'],batch_layer=layer)
                    try:validate_rules(rules,tokenizer)
                    except ValueError as exc:
                        rejected.append({'reason':str(exc)});rules=incumbent['rules']
                    edit_record={'rules':rules,'payload':payload,'call':call,'rejected':rejected}
                    base.write(edit_path,edit_record)
                candidate['rules']=edit_record['rules'];rejected=edit_record['rejected']
            else:
                l3_count+=1
                plan=choice.get('training_plan',{})
                try:
                    requested_rank=int(plan.get('rank',8));requested_lr=float(plan.get('learning_rate',5e-5))
                    requested_count=int(plan.get('max_samples',512))
                except (ValueError,TypeError):
                    requested_rank,requested_lr,requested_count=8,5e-5,512
                rank=min((4,8,16),key=lambda r:abs(r-requested_rank))
                lr=max(1e-5,min(1e-4,requested_lr));count=max(1,min(1024,requested_count))
                base.write(round_dir/'executed_training_plan.json',{'requested':plan,
                    'executed':{'rank':rank,'learning_rate':lr,'max_samples':count},
                    'constraints':'Mapped to the advertised hardware and training budget'})
                data_path=round_dir/'verified_sft.jsonl'
                if not data_path.exists():
                    with data_path.open('w') as handle:
                        for task in train:
                            row=rows[base.sample_key(task.metadata['task_id'],0)]
                            if not row['evaluation']['passed']:continue
                            handle.write(json.dumps({'task_id':row['task_id'],'messages':[
                                {'role':'system','content':(args.output/'baseline_prompt.j2').read_text()},
                                {'role':'user','content':row['question']},
                                {'role':'assistant','content':row['final_output']} ]},ensure_ascii=False)+'\n')
                spec=TrainingSpec(base_model=incumbent['model_path'],output_dir=str(round_dir/'l3'),
                    lora_rank=rank,epochs=1,learning_rate=lr,
                    extras={'data_path':str(data_path),'max_samples':count,'seed':args.seed+epoch*100+batch})
                result=await bridge.fit(spec)
                patch=training_patch(result,hypothesis=choice.get('rationale','LoRA-SFT'))
                base.write(round_dir/'l3_patch.json',{'layer':patch.layer.value,'operator':patch.operator_family,
                    'artifact_path':patch.artifact_path,'diff':patch.diff,'backend_result':result.log})
                candidate['model_path']=result.log['merged_model']
            workflow=validate_rules(candidate['rules'],tokenizer)
            prompt=round_dir/'candidate_prompt.j2'
            prompt.write_text((args.output/'baseline_prompt.j2').read_text()+'\n\n'+render_l1_rules(candidate['rules'])+'\n')
            await service.ensure(candidate['model_path'])
            no_change=(candidate['rules']==incumbent['rules'] and candidate['model_path']==incumbent['model_path'])
            measured=({'correct':incumbent['gate_correct']} if no_change else
                await base.run_phase(args,tokenizer,f'gate_epoch{epoch}_batch{batch}',validation,
                    prompt,workflow=workflow,per_record=True))
            accepted=measured['correct']>incumbent['gate_correct']
            previous_correct=incumbent['gate_correct']
            if accepted:incumbent={**candidate,'gate_correct':measured['correct']}
            await service.ensure(incumbent['model_path'])
            summary={'epoch':epoch,'batch':batch,'layer':layer,'accepted':accepted,
                'verdict':'accepted' if accepted else 'rejected','incumbent_correct':previous_correct,
                'candidate_correct':measured['correct'],'validation_total':len(validation),
                'reason':choice.get('rationale',''),'mechanical_rejections':rejected,
                'validation_reused_for_identical_configuration':no_change}
            base.write(done,{'summary':summary,'incumbent':incumbent,'sampled_ids':sampled_ids})
            history.append(summary);print('FREE_EVOLUTION',json.dumps(summary),flush=True)
    prompt=folder/'frozen_prompt.j2'
    prompt.write_text((args.output/'baseline_prompt.j2').read_text()+'\n\n'+render_l1_rules(incumbent['rules'])+'\n')
    result={**incumbent,'prompt_path':str(prompt),'workflow':validate_rules(incumbent['rules'],tokenizer),
        'history':history,'l3_actions':l3_count,'selection':'DAPO validation only; AIME never used for selection'}
    base.write(frozen,result);return result


def import_baselines(args):
    source=base.read(args.baseline_source/'manifest.json')
    expected={'model':args.model,'temperature':args.temperature,'top_p':args.top_p,'top_k':args.top_k,
        'presence_penalty':args.presence_penalty,'thinking':not args.disable_thinking,
        'requested_max_tokens':args.max_tokens,'seed':args.seed,'eval_samples_per_task':args.samples}
    if any(source.get(k)!=v for k,v in expected.items()):
        raise ValueError('Baseline generation settings do not match the new experiment')
    for year in ('aime2024','aime2025'):
        for name in ('summary.json','checkpoint.json'):
            src=args.baseline_source/f'baseline_{year}'/name
            dst=args.output/f'baseline_{year}'/name
            if not src.exists():raise ValueError('Both AIME baselines must finish before free evolution')
            if not dst.exists():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    return expected


async def pipeline(args):
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True,exist_ok=True)
    expected=import_baselines(args)
    base.status(args,phase='prepare_full_dapo',state='running')
    tests={year:load_tasks(year,args.data_dir) for year in ('aime2024','aime2025')}
    clean,excluded=base.select_training(load_tasks('dapo',args.data_dir),
        tests['aime2024']+tests['aime2025'],None,args.seed)
    validation=[replace(t,metadata={**t.metadata,'split':'validation'}) for t in clean[:128]]
    train=clean[128:]
    manifest={**expected,'datasets':dataset_manifest(args.data_dir),'baseline_source':str(args.baseline_source),
        'training_ids':[t.metadata['task_id'] for t in train],
        'validation_ids':[t.metadata['task_id'] for t in validation],'overlap_exclusions':excluded,
        'capabilities':CAPABILITIES,'epochs':args.epochs,'batches_per_epoch':args.batches,
        'batch_size':16,'all_training_trajectories_analyzed':True,'selection_gate':'strictly improve DAPO validation correct count',
        'description':'Full cleaned DAPO pool; 128 disjoint validation tasks; free L1/L2/L3 choice per batch. '
            'Synthesis samples 16 analyses per batch, not an exhaustive full-pool sweep each epoch.',
        'per_record_checkpoints':True,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=args.output/'manifest.json'
    if path.exists() and base.read(path)!=manifest:
        previous=base.read(path)
        changed={k for k in set(previous)|set(manifest) if previous.get(k)!=manifest.get(k)}
        if changed!={'code_sha256'}:raise ValueError('Free experiment manifest changed')
        with (args.output/'code_amendments.jsonl').open('a') as handle:
            handle.write(json.dumps({'time':time.time(),'before':previous['code_sha256'],
                'after':manifest['code_sha256'],'preserved':'Data splits, generation settings and completed checkpoints'})+'\n')
    base.write(path,manifest)
    (args.output/'baseline_prompt.j2').write_text((args.baseline_source/'baseline_prompt.j2').read_text())
    reused=base.read_phase_records(args.baseline_source/'train_baseline')
    train_ids={t.metadata['task_id'] for t in train}
    validation_ids={t.metadata['task_id'] for t in validation}
    for key,row in reused.items():
        phase='train_baseline' if row['task_id'] in train_ids else 'validation_baseline'
        if row['task_id'] not in train_ids|validation_ids:continue
        p=args.output/phase/'records'/f'{row["task_id"].replace(":","_")}_{row["sample_index"]:02d}.json'
        if not p.exists():base.write(p,row)
    service=ModelService(args.output,args.tokenizer)
    await service.ensure(args.tokenizer)
    with (args.output/'capacity_guard.log').open('a') as log:
        subprocess.Popen([str(base.REPO/'.venv/bin/python'),'-u','-m','recipe.math_evolution.watch_capacity',
            '--output',str(args.output),'--max-workers','32'],cwd=base.REPO,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    prompt=args.output/'baseline_prompt.j2'
    print(f'FULL DAPO: {len(train)} evolution, {len(validation)} validation, {len(excluded)} AIME overlaps excluded',flush=True)
    await base.run_phase(args,tokenizer,'validation_baseline',validation,prompt,per_record=True)
    await base.run_phase(args,tokenizer,'train_baseline',train,prompt,per_record=True)
    frozen=await free_evolve(args,tokenizer,train,validation,service)
    await service.ensure(frozen['model_path'])
    comparison=[]
    for year,tasks in tests.items():
        evolved=await base.run_phase(args,tokenizer,'layerevo_'+year,tasks,Path(frozen['prompt_path']),
            args.samples,workflow=frozen['workflow'],per_record=True)
        baseline=base.read(args.output/f'baseline_{year}'/'summary.json')
        comparison.append({'dataset':year,'baseline_average_at_12':baseline['average_at_12'],
            'baseline_pass_at_12':baseline['pass_at_12'],'layerevo_average_at_12':evolved['average_at_12'],
            'layerevo_pass_at_12':evolved['pass_at_12'],'baseline':baseline,'evolved':evolved})
    await service.ensure(args.tokenizer)
    base.write(args.output/'comparison.json',{'results':comparison,'frozen':frozen,
        'scope':'One free L1/L2/L3 run; DAPO validation selection; AIME Average@12 and Pass@12'})
    base.status(args,phase='complete',state='complete')


def extend(parser):
    parser.add_argument('--baseline-source',type=Path,required=True)


if __name__=='__main__':
    args=base.parse_args(extend)
    args.baseline_source=args.baseline_source.resolve()
    if args.supervise:base.supervise(args,module='recipe.math_evolution.run_free_experiment')
    else:asyncio.run(pipeline(args))

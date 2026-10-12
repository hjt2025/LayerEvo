import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from dataclasses import asdict
from dataclasses import replace
from collections import defaultdict

from layerevo.core.builder import RuntimeBuilder
from layerevo.core.model_config import ModelConfig
from layerevo.evolution.reflection import ModelSelfReflector, ReflectionTrace
from layerevo.evolution.trajectory_analysis import (
    analyze_trajectory, apply_edits, render_l1_rules, sample_insights, synthesize_rules,
)
from layerevo.processors.context.strategies.system_prompt.template import TemplateSystemPromptBuilder
from layerevo.processors.context.system_prompt import SystemPromptProcessor
from layerevo.processors.evaluation.evaluation import EvaluationProcessor
from layerevo.providers.litellm_provider import LiteLLMProvider
from layerevo.tracing.journal import RunJournal
from recipe.math_evolution.tasks import IntegerMathEvaluator, dataset_manifest, load_tasks, output_token_budget

REPO = Path(__file__).resolve().parents[2]
CAPABILITIES = {
    'layers': ['L1'], 'operator_families': {'L1': ['skill_library']},
    'description': 'Single model response solving integer mathematics; no tools, no code execution.',
    'l1_kinds': ['skill'],
    'constraints': 'Only reusable mathematical reasoning advice. No answers or problem-specific examples. '
                   'No tool rules or workflow gates. Preserve FINAL ANSWER: <integer>.',
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def canonical_question(text):
    text = text.replace('\\n', '\n')
    if text.startswith('Solve the following math problem'):
        text = text.split('\n\n', 1)[-1]
    text = text.split('Remember to put your answer')[0]
    return re.sub(r'[^a-z0-9]', '', text.lower())


def select_training(tasks, tests, count, seed):
    heldout = [canonical_question(t.description) for t in tests]
    heldout_shingles = [{q[i:i+16] for i in range(max(0, len(q)-15))} for q in heldout]
    ordered = sorted(tasks, key=lambda t: hashlib.sha256(
        f'{seed}:{t.metadata["task_id"]}'.encode()).hexdigest())
    selected, excluded, seen = [], [], set()
    for task in ordered:
        question = canonical_question(task.description)
        if question in seen:
            continue
        seen.add(question)
        shingles = {question[i:i+16] for i in range(max(0, len(question)-15))}
        overlap = any(question == q or (min(len(shingles),len(s)) > 0 and
            len(shingles & s)/min(len(shingles),len(s)) >= 0.8)
            for q,s in zip(heldout,heldout_shingles))
        if overlap:
            excluded.append(task.metadata['task_id'])
            continue
        selected.append(task)
        if len(selected)==count:
            return selected, excluded
    if count is None:
        return selected,excluded
    raise ValueError('Not enough disjoint training tasks')


def status(args, **fields):
    write(args.output/'status.json', {'time': time.time(), **fields})


def sample_key(task_id, index):
    return f'{task_id}/sample_{index:02d}'


def sample_seed(base_seed, task_id, index):
    return int(hashlib.sha256(f'{base_seed}:{task_id}:{index}'.encode()).hexdigest()[:8],16) % (2**31)


def summarize_samples(records, task_ids, samples):
    if samples<1 or not task_ids or len(set(task_ids))!=len(task_ids):
        raise ValueError('Expected unique task IDs and a positive sample count')
    successes={}
    grouped=defaultdict(list)
    for record in records:
        grouped[record['task_id']].append(record)
    for task_id in task_ids:
        group=grouped[task_id]
        if len(group)!=samples or {r['sample_index'] for r in group}!=set(range(samples)):
            raise ValueError(f'{task_id}: expected exactly {samples} distinct samples')
        successes[task_id]=sum(bool(r['evaluation']['passed']) for r in group)
    if len(records)!=len(task_ids)*samples:
        raise ValueError('Unexpected records outside the requested task set')
    correct=sum(successes.values())
    solved=sum(n>0 for n in successes.values())
    return {'total':len(task_ids),'samples_per_task':samples,'total_samples':len(records),
        'correct':correct,'accuracy':correct/len(records),
        f'average_at_{samples}':correct/len(records),f'pass_at_{samples}':solved/len(task_ids),
        'solved_at_least_once':solved,'task_success_counts':successes,
        'answer_coverage':sum(bool(r['prediction']) for r in records),
        'truncated':sum(r['exit_reason']=='budget_exceeded' for r in records),
        'input_tokens':sum(r['input_tokens'] for r in records),
        'output_tokens':sum(r['output_tokens'] for r in records)}


class AdjustableLimiter:
    def __init__(self, limit):
        self.limit=limit
        self.active=0
        self.condition=asyncio.Condition()

    async def set_limit(self, limit):
        async with self.condition:
            self.limit=limit
            self.condition.notify_all()

    async def __aenter__(self):
        async with self.condition:
            await self.condition.wait_for(lambda:self.active<self.limit)
            self.active+=1

    async def __aexit__(self, *exc):
        async with self.condition:
            self.active-=1
            self.condition.notify_all()


def read_phase_records(folder):
    checkpoint=folder/'checkpoint.json'
    records=read(checkpoint) if checkpoint.exists() else {}
    for path in (folder/'records').glob('*.json'):
        row=read(path)
        records[sample_key(row['task_id'],row['sample_index'])]=row
    return records


async def run_phase(args, tokenizer, phase, tasks, prompt_path, samples=1, workflow=None, per_record=False):
    from recipe.math_evolution.workflow import LiteralMathPromptBuilder, MathWorkflowProcessor, BudgetedMathProvider
    workflow=workflow or []
    folder = args.output/phase
    folder.mkdir(parents=True, exist_ok=True)
    done = folder/'summary.json'
    if done.exists():
        return read(done)
    checkpoint = folder/'checkpoint.json'
    saved = read_phase_records(folder)
    semaphore = AdjustableLimiter(args.workers)
    worker_limit = args.workers
    errors = {}
    system = await LiteralMathPromptBuilder(prompt_path).build()
    total_samples=len(tasks)*samples
    status(args, phase=phase, completed=len(saved), total=total_samples,
           tasks=len(tasks),samples_per_task=samples,state='running')
    print(f'START {phase}: {len(saved)}/{total_samples} samples; workers={args.workers}', flush=True)

    async def adjust_workers():
        nonlocal worker_limit
        while True:
            control=args.output/'worker_control.json'
            try:
                target=int(read(control).get('workers',worker_limit)) if control.exists() else worker_limit
                if not 1<=target<=32:
                    raise ValueError('Worker limit must be between 1 and 32')
                await semaphore.set_limit(target)
                worker_limit=target
            except (ValueError,OSError):
                pass
            await asyncio.sleep(5)

    async def one(task, sample_index):
        task_id = task.metadata['task_id']
        key=sample_key(task_id,sample_index)
        seed=sample_seed(args.seed,task_id,sample_index)
        if key in saved:
            return
        async with semaphore:
            messages = [{'role':'system','content':system}, {'role':'user','content':task.description}]
            prompt_tokens = len(tokenizer.apply_chat_template(messages, tokenize=True,
                return_dict=False, add_generation_prompt=True, enable_thinking=not args.disable_thinking))
            limit = output_token_budget(args.max_tokens,32768,prompt_tokens)
            for attempt in range(3):
                runtime = None
                started = time.time()
                try:
                    provider_kwargs=dict(model=f'openai/{args.model}',api_base=args.api_base,
                        api_key='EMPTY', temperature=args.temperature, top_p=args.top_p,
                        seed=seed, max_tokens=limit, num_retries=0, timeout=args.timeout,
                        presence_penalty=args.presence_penalty,
                        extra_body={'top_k':args.top_k,'min_p':0.0,'repetition_penalty':1.0,
                            'chat_template_kwargs':{'enable_thinking':not args.disable_thinking}})
                    provider=(BudgetedMathProvider(tokenizer=tokenizer,output_budget=limit,
                        stages=1+len(workflow),**provider_kwargs) if workflow else LiteLLMProvider(**provider_kwargs))
                    builder = (RuntimeBuilder()
                        .slot(tracer=RunJournal(base_dir=str(folder/'traces'),export_jsonl=True,silent=True))
                        .add(SystemPromptProcessor(LiteralMathPromptBuilder(prompt_path)))
                        .add(EvaluationProcessor(IntegerMathEvaluator(task.label))))
                    if workflow:
                        builder=builder.add(MathWorkflowProcessor(workflow))
                    config=builder.build()
                    runtime = ModelConfig(main=provider).agentic(config)
                    run_task=replace(task,max_steps=1+len(workflow))
                    result = await asyncio.wait_for(runtime.run(run_task),timeout=args.timeout+30)
                    if result.exit_reason=='error':
                        raise RuntimeError(result.task_end.error or 'Runtime error')
                    thinking = '\n'.join(s.action.thinking
                        for s in result.trajectory.steps if s.action)
                    record = {'task_id':task_id,'sample_index':sample_index,'seed':seed,
                        'split':task.metadata['split'],
                        'question':task.description,'exit_reason':result.exit_reason,
                        'evaluation':asdict(result.eval_result),'answer':task.label,
                        'prediction':IntegerMathEvaluator.extract_answer(result.final_output or '')
                            if result.exit_reason=='done' else '',
                        'final_output':result.final_output,'thinking':thinking,
                        'input_tokens':result.task_end.total_input_tokens,
                        'output_tokens':result.task_end.total_output_tokens,
                        'max_tokens':limit,'prompt_tokens':prompt_tokens,
                        'run_id':result.task_end.run_id,'elapsed_seconds':time.time()-started}
                    if workflow:
                        record['workflow']=workflow
                        record['model_calls']=provider.calls
                        record['workflow_trace']=[{'step':s.step_id,'content':s.action.content,
                            'thinking':s.action.thinking,'usage':asdict(s.action.usage)}
                            for s in result.trajectory.steps if s.action]
                    saved[key]=record
                    if per_record:
                        write(folder/'records'/f'{task_id.replace(":","_")}_{sample_index:02d}.json',record)
                    else:
                        write(checkpoint,saved)
                    status(args,phase=phase,completed=len(saved),total=total_samples,
                           tasks=len(tasks),samples_per_task=samples,workers=worker_limit,state='running')
                    print(f'{phase} {len(saved)}/{total_samples} {key} '
                          f'passed={record["evaluation"]["passed"]} exit={result.exit_reason}',flush=True)
                    return
                except Exception as exc:
                    print(f'RETRY {phase} {key} {attempt+1} {exc!r}',flush=True)
                    if attempt==2:
                        errors[key]=repr(exc)
                        write(folder/'pending_errors.json',errors)
                    else:
                        await asyncio.sleep(5)
                finally:
                    if runtime is not None:
                        await runtime.cleanup()

    controller=asyncio.create_task(adjust_workers())
    try:
        await asyncio.gather(*(one(task,index) for index in range(samples) for task in tasks))
    finally:
        controller.cancel()
        try:
            await controller
        except asyncio.CancelledError:
            pass
    if errors:
        raise RuntimeError(f'{phase}: {len(errors)} infrastructure failures remain pending')
    rows = [saved[sample_key(t.metadata['task_id'],index)] for t in tasks for index in range(samples)]
    summary = {'phase':phase,**summarize_samples(rows,[t.metadata['task_id'] for t in tasks],samples)}
    write(done,summary)
    print('DONE',json.dumps(summary),flush=True)
    return summary


async def evolve(args, train):
    from openai import OpenAI
    folder=args.output/'evolution'
    frozen=folder/'frozen.json'
    if frozen.exists():
        return folder/'frozen_prompt.j2'
    folder.mkdir(parents=True,exist_ok=True)
    reflector=ModelSelfReflector(base_url=args.api_base,model=args.model,
        max_tokens=8192,temperature=0.2,timeout=300,
        client=OpenAI(base_url=args.api_base,api_key='EMPTY',timeout=300,max_retries=1))
    rows=read(args.output/'train_baseline'/'checkpoint.json')
    semaphore=asyncio.Semaphore(args.workers)
    insights={}

    async def analyze(task):
        key=task.metadata['task_id']
        path=folder/'analysis'/f'{key.replace(":","_")}.json'
        if path.exists():
            insights[key]=read(path)['insight']
            return
        async with semaphore:
            row=rows[sample_key(key,0)]
            trace=ReflectionTrace(task_id=key,score=float(row['evaluation']['passed']),
                passed=row['evaluation']['passed'],task_type='integer_math',
                trajectory={'question':row['question'],'reasoning':row['thinking'],
                    'final_output':row['final_output'],'exit_reason':row['exit_reason']})
            insight,step=await asyncio.to_thread(analyze_trajectory,reflector,trace)
            insights[key]=insight.to_record()
            write(path,{'insight':insights[key],'call':step})
            status(args,phase='trajectory_analysis',completed=len(insights),total=len(train),state='running')
            print(f'ANALYSIS {len(insights)}/{len(train)} {key}',flush=True)

    status(args,phase='trajectory_analysis',completed=0,total=len(train),state='running')
    await asyncio.gather(*(analyze(task) for task in train))
    pool=[insights[t.metadata['task_id']] for t in train]
    write(folder/'insights.json',pool)
    rules=[]
    history=[]
    for epoch in range(1,args.epochs+1):
        used=set()
        for batch in range(1,args.batches+1):
            path=folder/f'epoch{epoch}_batch{batch}.json'
            if path.exists():
                record=read(path)
            else:
                sampled=sample_insights(pool,batch_size=16,seed=args.seed+epoch*100+batch,exclude=used)
                status(args,phase='rule_synthesis',epoch=epoch,batch=batch,state='running')
                payload,call=await asyncio.to_thread(synthesize_rules,reflector,sampled,rules,
                    host_capabilities=CAPABILITIES,previous_batches=history,locked_layer='L1')
                proposed=payload['edits']
                eligible=[edit for edit in proposed if edit.get('kind','skill')=='skill']
                updated,rejected=apply_edits(rules,eligible,allowed_layers=['L1'],
                    operator_families=CAPABILITIES['operator_families'],batch_layer='L1')
                rejected.extend({'edit':e,'reason':'This host has no executable tools'}
                    for e in proposed if e not in eligible)
                record={'epoch':epoch,'batch':batch,'sampled_ids':[i['task_id'] for i in sampled],
                    'payload':payload,'call':call,'rules':updated,'rejected':rejected,
                    'selection':'Schema-valid edits applied; no score-based candidate selection'}
                write(path,record)
            rules=record['rules']
            used.update(record['sampled_ids'])
            history.append({'epoch':epoch,'batch':batch,'notes':record['payload'].get('notes',''),
                'verdict':'not_evaluated','rule_count':len(rules)})
            print(f'SYNTHESIS epoch={epoch} batch={batch} rules={len(rules)}',flush=True)
    prompt=(args.output/'baseline_prompt.j2').read_text()+'\n\n'+render_l1_rules(rules)+'\n'
    (folder/'frozen_prompt.j2').write_text(prompt)
    write(frozen,{'rules':rules,'rule_count':len(rules),'training_ids':[t.metadata['task_id'] for t in train],
        'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
        'selection':'Final cumulative L1 rules; no AIME results used for synthesis or selection'})
    return folder/'frozen_prompt.j2'


async def pipeline(args):
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True,exist_ok=True)
    tests={year:load_tasks(year,args.data_dir) for year in ('aime2024','aime2025')}
    train,excluded=select_training(load_tasks('dapo',args.data_dir),
        tests['aime2024']+tests['aime2025'],args.train_tasks,args.seed)
    manifest={'model':args.model,'api_base':args.api_base,'datasets':dataset_manifest(args.data_dir),
        'temperature':args.temperature,'top_p':args.top_p,'thinking':not args.disable_thinking,
        'top_k':args.top_k,'presence_penalty':args.presence_penalty,'min_p':0.0,'repetition_penalty':1.0,
        'eval_samples_per_task':args.samples,'train_samples_per_task':1,
        'metrics':{'Average@k':'Mean of the k binary sample scores per task, then mean across tasks',
                   'Pass@k':'Fraction of tasks with at least one correct sample among k'},
        'sample_seed_policy':'SHA256(base_seed:task_id:sample_index) mod 2^31; same seeds across configurations',
        'requested_max_tokens':args.max_tokens,'context_limit':32768,'seed':args.seed,
        'workers':args.workers,'timeout':args.timeout,'max_steps':1,
        'epochs':args.epochs,'batches_per_epoch':args.batches,'batch_size':16,
        'training_ids':[t.metadata['task_id'] for t in train],'overlap_exclusions':excluded,
        'analysis_ground_truth':False,'synthesis_temperature':0.2,
        'protocol':'Native LayerEvo runtime; direct single-response baseline; frozen baseline evidence; '
                   'L1 skills only; no weight updates; AIME test data excluded from evolution',
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'base_prompt_sha256':hashlib.sha256(Path(__file__).with_name('math_agent.j2').read_bytes()).hexdigest()}
    path=args.output/'manifest.json'
    if path.exists() and read(path)!=manifest:
        previous=read(path)
        changed={k for k in set(previous)|set(manifest) if previous.get(k)!=manifest.get(k)}
        if not changed<={'workers','timeout','code_sha256'}:
            raise ValueError('Experiment configuration changed; use a new output directory')
        with (args.output/'operational_amendments.jsonl').open('a') as handle:
            handle.write(json.dumps({'time':time.time(),'reason':'User requested concurrency tuning; '
                'completed samples preserved; generation settings unchanged',
                'changes':{k:{'before':previous.get(k),'after':manifest.get(k)} for k in changed}})+'\n')
    write(path,manifest)
    prompt=args.output/'baseline_prompt.j2'
    prompt.write_text(Path(__file__).with_name('math_agent.j2').read_text())
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    baselines={}
    for year,tasks in tests.items():
        baselines[year]=await run_phase(args,tokenizer,'baseline_'+year,tasks,prompt,args.samples)
    await run_phase(args,tokenizer,'train_baseline',train,prompt)
    frozen=await evolve(args,train)
    candidates={}
    for year,tasks in tests.items():
        candidates[year]=await run_phase(args,tokenizer,'layerevo_'+year,tasks,frozen,args.samples)
    validation=await run_phase(args,tokenizer,'train_evolved_validation',train,frozen)
    rows=[]
    for year in tests:
        b=baselines[year]['task_success_counts']
        c=candidates[year]['task_success_counts']
        gains=sum(b[k]==0 and c[k]>0 for k in b)
        losses=sum(b[k]>0 and c[k]==0 for k in b)
        rows.append({'dataset':year,'total':len(b),'samples_per_task':args.samples,
            'baseline_correct_samples':baselines[year]['correct'],
            'layerevo_correct_samples':candidates[year]['correct'],
            f'baseline_average_at_{args.samples}':baselines[year]['accuracy'],
            f'layerevo_average_at_{args.samples}':candidates[year]['accuracy'],
            f'baseline_pass_at_{args.samples}':baselines[year][f'pass_at_{args.samples}'],
            f'layerevo_pass_at_{args.samples}':candidates[year][f'pass_at_{args.samples}'],
            'gained_solved_tasks':gains,'lost_solved_tasks':losses})
    write(args.output/'comparison.json',{'results':rows,'train_validation':validation,
        'scope':'One frozen L1-only experiment; no test-based selection; not a multi-seed claim'})
    with (args.output/'comparison.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    status(args,phase='complete',state='complete',results=rows)
    print('EXPERIMENT COMPLETE',json.dumps(rows),flush=True)


def supervise(args, module='recipe.math_evolution.run_experiment'):
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'supervisor.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for attempt in range(1,4):
        if (args.output/'comparison.json').exists():
            write(args.output/'supervisor_state.json',{'state':'complete','time':time.time()})
            return
        command=[sys.executable,'-u','-m',module,
                 *[a for a in sys.argv[1:] if a!='--supervise']]
        with (args.output/'run.log').open('a') as log:
            child=subprocess.Popen(command,cwd=REPO,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        started=time.time()
        write(args.output/'supervisor_state.json',{'state':'running','pid':child.pid,'attempt':attempt,'time':started})
        while child.poll() is None:
            latest=max((p.stat().st_mtime for p in (args.output/'status.json',args.output/'run.log')
                        if p.exists()),default=started)
            if time.time()-max(started,latest)>max(2100,args.timeout+300):
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                break
            time.sleep(30)
        if child.returncode==0:
            write(args.output/'supervisor_state.json',{'state':'complete','time':time.time()})
            return
        print(f'Supervisor retry {attempt}: checkpoint retained, exit={child.returncode}',flush=True)
    write(args.output/'supervisor_state.json',{'state':'needs_attention','time':time.time()})


def parse_args(extend=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('runs/aime2024_2025_qwen35_4b_l1_at12'))
    parser.add_argument('--data-dir',type=Path,default=Path('data/slime/retool'))
    parser.add_argument('--tokenizer',type=Path,default=Path('.models/Qwen3.5-4B'))
    parser.add_argument('--model',default='qwen3.5-4b')
    parser.add_argument('--api-base',default='http://127.0.0.1:8000/v1')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--train-tasks',type=int,default=200)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--batches',type=int,default=3)
    parser.add_argument('--seed',type=int,default=6000)
    parser.add_argument('--max-tokens',type=int,default=32768)
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--temperature',type=float,default=1)
    parser.add_argument('--top-p',type=float,default=0.95)
    parser.add_argument('--top-k',type=int,default=20)
    parser.add_argument('--presence-penalty',type=float,default=1.5)
    parser.add_argument('--timeout',type=float,default=1500)
    parser.add_argument('--disable-thinking',action='store_true')
    parser.add_argument('--supervise',action='store_true')
    if extend:
        extend(parser)
    args=parser.parse_args()
    if args.samples<1 or (args.samples>1 and args.temperature<=0):
        parser.error('Multiple samples require a positive temperature and sample count')
    args.output=args.output.resolve()
    return args


if __name__=='__main__':
    args=parse_args()
    if args.supervise:
        supervise(args)
    else:
        asyncio.run(pipeline(args))

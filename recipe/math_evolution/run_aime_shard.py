import asyncio
import hashlib
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from recipe.math_evolution import run_experiment as base
from recipe.math_evolution.model_service import ModelService
from recipe.math_evolution.run_l3_grid import ensure_merge
from recipe.math_evolution.run_aime_top8 import comparison_row
from recipe.math_evolution.tasks import load_tasks


async def restore(args, service, saved):
    await service.stop()
    original=ModelService(args.output,args.tokenizer)
    if original.running()[0] is None:
        with (args.output/'restored_service.log').open('a') as log:
            child=subprocess.Popen(saved['argv'],env={**os.environ,**saved['env']},cwd=saved['cwd'],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(150):
            try:
                models=await asyncio.to_thread(lambda: __import__('json').loads(urllib.request.urlopen(
                    'http://127.0.0.1:8000/v1/models',timeout=3).read()))
                if {r['id'] for r in models['data']}==set(saved['model_ids']):
                    base.write(args.output/'restoration.json',{'state':'complete','pid':child.pid,'time':time.time()});return
            except (OSError,ValueError):pass
            if child.poll() is not None:raise RuntimeError('Previous remote model service failed to restore')
            await asyncio.sleep(2)
        raise RuntimeError('Previous remote model service restoration timeout')


async def pipeline(args):
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True,exist_ok=True)
    packet=args.plan.parent;plan=base.read(args.plan);generation=plan['generation']
    for key in ['temperature','top_p','top_k','presence_penalty','seed']:setattr(args,key,generation[key])
    args.disable_thinking=not generation['thinking'];args.max_tokens=generation['requested_max_tokens'];args.samples=12
    for year,filename in [('aime2024','aime-2024.jsonl'),('aime2025','aime-2025.jsonl')]:
        if hashlib.sha256((args.data_dir/filename).read_bytes()).hexdigest()!=plan['datasets'][year]['sha256']:
            raise ValueError('Shard dataset differs from frozen protocol')
    original=ModelService(args.output,args.tokenizer);service=ModelService(args.output,args.tokenizer,port=8001)
    backup=args.output/'prior_service.json'
    if not backup.exists():
        pid,_=original.running()
        if not pid:raise RuntimeError('Expected previous service for restoration')
        metrics=urllib.request.urlopen('http://127.0.0.1:8000/metrics',timeout=5).read().decode()
        for line in metrics.splitlines():
            if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{')) and float(line.rsplit(' ',1)[1])!=0:
                raise RuntimeError('Remote GPU service has active requests')
        proc=Path('/proc')/str(pid)
        argv=[s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
        env=dict(s.decode().split('=',1) for s in (proc/'environ').read_bytes().split(b'\0') if s)
        env={k:v for k,v in env.items() if k in ['PATH','LD_LIBRARY_PATH','CUDA_HOME','CC','CXX','CUDA_VISIBLE_DEVICES']}
        models=__import__('json').loads(urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=5).read())
        base.write(backup,{'argv':argv,'env':env,'cwd':str((proc/'cwd').resolve()),'model_ids':[r['id'] for r in models['data']]})
    saved=base.read(backup)
    await original.stop()
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    base.write(args.output/'worker_control.json',{'workers':args.workers,'max_workers':32,'time':time.time()})
    guard=None
    try:
        with (args.output/'capacity_guard.log').open('a') as log:
            guard=subprocess.Popen([str(base.REPO/'.venv/bin/python'),'-u','-m','recipe.math_evolution.watch_capacity',
                '--output',str(args.output),'--max-workers','32','--api-base','http://127.0.0.1:8001'],
                cwd=base.REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rows=[]
        for candidate in plan['selected']:
            done=args.output/candidate['name']/'outcome.json'
            if done.exists():rows.extend(base.read(done)['results']);continue
            runtime=packet/'models'/candidate['candidate']['name']
            training={**candidate['training'],'adapter':str(runtime/'adapter'),'merged_model':str(runtime/'merged_model')}
            await ensure_merge(args,service,training)
            await service.ensure(training['merged_model'])
            measured=[]
            for year in ['aime2024','aime2025']:
                summary=await base.run_phase(args,tokenizer,candidate['name']+'/'+year,load_tasks(year,args.data_dir),
                    packet/('validation_prompt.j2' if candidate['mode']=='combined' else 'baseline_prompt.j2'),
                    12,workflow=plan['workflow'] if candidate['mode']=='combined' else [],per_record=True)
                row=comparison_row(candidate,year,summary,plan['l2'][year] if candidate['mode']=='combined' else plan['raw'][year],plan['raw'][year])
                measured.append(row);rows.append(row);base.write(args.output/'results_partial.json',rows)
            base.write(done,{'candidate':candidate,'results':measured,'execution_host':os.uname().nodename,
                'runtime_training':training})
    finally:
        if guard is not None:guard.terminate()
        await restore(args,service,saved)
    base.write(args.output/'comparison.json',{'results':rows,'selected':plan['selected'],'generation':generation})
    base.status(args,phase='complete',state='complete',completed=len(rows),total=4)


def extend(parser):parser.add_argument('--plan',type=Path,required=True)


if __name__=='__main__':
    args=base.parse_args(extend)
    args.plan=args.plan.resolve()
    if args.supervise:base.supervise(args,module='recipe.math_evolution.run_aime_shard')
    else:asyncio.run(pipeline(args))

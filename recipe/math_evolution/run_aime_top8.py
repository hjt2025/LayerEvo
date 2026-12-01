import hashlib
from pathlib import Path
import shutil
import subprocess
import time
import asyncio

from recipe.math_evolution import run_experiment as base
from recipe.math_evolution.model_service import ModelService
from recipe.math_evolution.run_l3_grid import ensure_merge
from recipe.math_evolution.tasks import dataset_manifest,load_tasks


def select_candidates(outcomes,selection):
    modes=[('standalone','standalone_validation',4),('combined','validation',4)] if selection=='mixed' else [
        (selection,'standalone_validation' if selection=='standalone' else 'validation',8)]
    selected=[]
    for mode,field,count in modes:
        ranked=sorted(outcomes,key=lambda row:(-row[field]['correct'],row['candidate']['samples'],
            row['candidate']['epochs'],row['candidate']['learning_rate'],row['candidate']['name']))
        for index,row in enumerate(ranked[:count],1):
            selected.append({'name':row['candidate']['name']+'_'+mode,'mode':mode,
                'rank_within_mode':index,'validation_correct':row[field]['correct'],
                'validation_total':256,'candidate':row['candidate'],'training':row['training']})
    if len(selected)!=8 or len({row['name'] for row in selected})!=8:
        raise ValueError('Expected eight distinct checkpoint/workflow configurations')
    return selected


def import_raw_baseline(source,output,year,tasks):
    folder=source/('baseline_'+year)
    records=base.read_phase_records(folder)
    ids=[task.metadata['task_id'] for task in tasks]
    expected={base.sample_key(key,index) for key in ids for index in range(12)}
    if set(records)!=expected:raise ValueError(f'Incomplete original AIME baseline: {year}')
    computed=base.summarize_samples(list(records.values()),ids,12)
    recorded=base.read(folder/'summary.json')
    for key in ['correct','average_at_12','pass_at_12']:
        if computed[key]!=recorded[key]:raise ValueError(f'Original baseline mismatch: {year}/{key}')
    destination=output/('baseline_raw_'+year)
    destination.mkdir(parents=True,exist_ok=True)
    if not (destination/'summary.json').exists():
        base.write(destination/'summary.json',recorded)
        base.write(destination/'source.json',{'source':str(folder),'verified_answer_count':360,
            'metrics_recomputed_from_all_records':True})
    return recorded


def comparison_row(candidate,year,measured,reference,raw):
    return {'name':candidate['name'],'mode':candidate['mode'],'dataset':year,
        'validation_correct':candidate['validation_correct'],'candidate':candidate['candidate'],
        'average_at_12':measured['average_at_12'],'pass_at_12':measured['pass_at_12'],
        'correct_samples':measured['correct'],'reference':'raw' if candidate['mode']=='standalone' else 'L2',
        'reference_average_at_12':reference['average_at_12'],'reference_pass_at_12':reference['pass_at_12'],
        'delta_average_at_12':measured['average_at_12']-reference['average_at_12'],
        'delta_pass_at_12':measured['pass_at_12']-reference['pass_at_12'],
        'delta_vs_raw_average_at_12':measured['average_at_12']-raw['average_at_12'],
        'delta_vs_raw_pass_at_12':measured['pass_at_12']-raw['pass_at_12'],
        'summary':measured}


async def pipeline(args):
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True,exist_ok=True)
    grid=base.read(args.grid/'comparison.json')
    protocol=base.read(args.grid/'manifest.json')
    generation=protocol['generation']
    for key in ['temperature','top_p','top_k','presence_penalty','seed']:setattr(args,key,generation[key])
    args.disable_thinking=not generation['thinking'];args.max_tokens=generation['requested_max_tokens']
    args.samples=12
    original=base.read(Path(protocol['source'])/'manifest.json')
    baseline_source=Path(original['baseline_source'])
    baseline_protocol=base.read(baseline_source/'manifest.json')
    for key in ['model','temperature','top_p','top_k','presence_penalty','thinking','seed']:
        if baseline_protocol[key]!=generation[key]:raise ValueError(f'Baseline generation mismatch: {key}')
    if baseline_protocol['requested_max_tokens']!=args.max_tokens:raise ValueError('Baseline output budget mismatch')
    datasets=dataset_manifest(args.data_dir)
    for year in ['aime2024','aime2025']:
        if datasets[year]['sha256']!=original['datasets'][year]['sha256']:
            raise ValueError(f'AIME dataset changed: {year}')
    selected=select_candidates(grid['outcomes'],args.selection)
    manifest={'grid_source':str(args.grid),'selection':args.selection,'selected':selected,
        'selection_rule':'DAPO validation correct count descending; ties prefer fewer data, fewer epochs, lower learning rate, then name',
        'generation':generation,'datasets':{year:datasets[year] for year in ['aime2024','aime2025']},
        'samples_per_task':12,'candidate_answers':8*2*30*12,
        'workflow':protocol['workflow'],'baseline_source':str(baseline_source),
        'scope':'Eight frozen checkpoint/workflow configurations selected on DAPO only. Run every selected configuration on both AIME years; no AIME-based reselection or early stopping.'}
    path=args.output/'manifest.json'
    if path.exists() and base.read(path)!=manifest:raise ValueError('Frozen AIME top-eight selection changed')
    base.write(path,manifest)
    if not (args.output/'worker_control.json').exists():
        base.write(args.output/'worker_control.json',{'workers':args.workers,'max_workers':32,'time':time.time()})
    with (args.output/'capacity_guard.log').open('a') as log:
        subprocess.Popen([str(base.REPO/'.venv/bin/python'),'-u','-m','recipe.math_evolution.watch_capacity',
            '--output',str(args.output),'--max-workers','32'],cwd=base.REPO,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    prompts={}
    for kind,name in [('standalone','baseline_prompt.j2'),('combined','validation_prompt.j2')]:
        path=args.output/name
        source=args.grid/name
        path.write_text(source.read_text());prompts[kind]=path
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    tasks={year:load_tasks(year,args.data_dir) for year in ['aime2024','aime2025']}
    raw={year:import_raw_baseline(baseline_source,args.output,year,items) for year,items in tasks.items()}
    service=ModelService(args.output,args.tokenizer)
    l2={};rows=[]
    try:
        if any(row['mode']=='combined' for row in selected):
            if not all((args.output/('baseline_l2_'+year)/'summary.json').exists() for year in tasks):
                await service.ensure(args.tokenizer)
            for year,items in tasks.items():
                l2[year]=await base.run_phase(args,tokenizer,'baseline_l2_'+year,items,prompts['combined'],
                    12,workflow=protocol['workflow'],per_record=True)
        for index,candidate in enumerate(selected,1):
            done=args.output/candidate['name']/'outcome.json'
            distributed=args.output/'distributed_plan.json'
            assignments=base.read(distributed).get('remote_candidates',[]) if distributed.exists() else []
            while candidate['name'] in assignments and not done.exists():
                base.status(args,phase='waiting_remote_candidate',state='running',candidate=candidate['name'],
                    candidate_index=index,total_candidates=8)
                await asyncio.sleep(30)
            if done.exists():rows.extend(base.read(done)['results'])
            else:
                base.status(args,phase='prepare_aime_candidate',state='running',candidate=candidate['name'],
                    candidate_index=index,total_candidates=8)
                await ensure_merge(args,service,candidate['training'])
                await service.ensure(candidate['training']['merged_model'])
                measured_rows=[]
                mode=candidate['mode'];workflow=protocol['workflow'] if mode=='combined' else []
                for year,items in tasks.items():
                    measured=await base.run_phase(args,tokenizer,candidate['name']+'/'+year,items,prompts[mode],
                        12,workflow=workflow,per_record=True)
                    row=comparison_row(candidate,year,measured,raw[year] if mode=='standalone' else l2[year],raw[year])
                    measured_rows.append(row);rows.append(row)
                    base.write(args.output/'results_partial.json',rows)
                base.write(done,{'candidate':candidate,'results':measured_rows})
            base.write(args.output/'progress.json',{'completed_candidates':index,'total_candidates':8,
                'completed_candidate_years':len(rows),'total_candidate_years':16,'time':time.time()})
            print(f'AIME_TOP8 {index}/8 completed: {candidate["name"]}',flush=True)
        await service.ensure(args.tokenizer)
        base.write(args.output/'comparison.json',{'raw_baselines':raw,'l2_baselines':l2,'results':rows,
            'selected':selected,'scope':manifest['scope']})
        lines=['# DAPO 验证集前八配置：AIME 2024 / 2025','',
            '指标为 Average@12、Pass@12；独立 L3 与原始基线比较，L2＋L3 与 L2 基线比较。','',
            '| 配置 | 数据集 | Average@12 | Pass@12 | ΔAverage（百分点） | ΔPass（百分点） |',
            '|---|---|---|---|---|---|']
        for row in rows:
            lines.append(f'| {row["name"]} | {row["dataset"]} | {100*row["average_at_12"]:.2f}% | {100*row["pass_at_12"]:.2f}% | {100*row["delta_average_at_12"]:+.2f} | {100*row["delta_pass_at_12"]:+.2f} |')
        (args.output/'comparison.md').write_text('\n'.join(lines)+'\n')
        base.status(args,phase='complete',state='complete',completed=8,total=8)
    except BaseException:
        await service.ensure(args.tokenizer)
        raise


def extend(parser):
    parser.add_argument('--grid',type=Path,required=True)
    parser.add_argument('--selection',choices=['mixed','standalone','combined'],default='mixed')


if __name__=='__main__':
    args=base.parse_args(extend)
    args.grid=args.grid.resolve()
    if args.supervise:base.supervise(args,module='recipe.math_evolution.run_aime_top8')
    else:asyncio.run(pipeline(args))

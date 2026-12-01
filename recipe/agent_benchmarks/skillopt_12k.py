import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path
import shutil
import time

from recipe.agent_benchmarks.run_suite import read, write
from recipe.agent_benchmarks.skillopt_followups import SOURCES, RUNS, BATCH, FOLLOWUPS_ROOT, wait_for
from recipe.math_evolution.dual_backend import DualBackend
from recipe.officeqa import v17 as office
from recipe.spreadsheet_evolution import v17 as sheet


def experiment_root(name, repeat):
    suffix = BATCH if BATCH != '20261118' else '20261120'
    return RUNS/f'{name}_v17_12k_repeat{repeat}_{suffix}'


def prepare(name, repeat):
    source=SOURCES[name];root=experiment_root(name,repeat);root.mkdir(parents=True,exist_ok=True)
    for file in ['splits.json','split_manifest.json','train_items.json','val_items.json','test_items.json']:
        if not (root/file).exists():
            shutil.copyfile(source/file,root/file)
    manifest={**read(source/'manifest.json'),'max_skill_characters':12000,'repeat':repeat,
        'epochs':3,'initial_skill':None,'initial_memory':None,'initial_weights':'original Qwen3.5-4B Instruct',
        'method':'v1.7; full epoch roll -> reflection -> serial memory and skill updates',
        'independent_repeat':True,'first_epoch_trajectories':'fresh; not reused from other experiments',
        'baseline':'reuse completed same-protocol raw-model no-skill baseline',
        'baseline_reference':str(source/'baseline/summary.json'),
        'after':'all existing six-epoch L1 and three-epoch RL experiments complete',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),Path(sheet.__file__),Path(office.__file__)]}}
    write(root/'manifest.json',manifest)
    return root


async def one(name, repeat, backend_state):
    root=prepare(name,repeat)
    if (root/'summary.json').exists():
        return read(root/'summary.json')
    write(root/'backend_state.json',backend_state)
    options={'phase_runner':office.phase,'split_validator':office.validate_splits,
             'base_protocol':office.PROTOCOL} if name=='officeqa' else {}
    await sheet.run(root,FOLLOWUPS_ROOT/'summary.json',
        tag=root.name,max_skill_characters=12000,
        baseline_reference=SOURCES[name]/'baseline/summary.json',**options)
    return read(root/'summary.json')


async def run(root):
    after=FOLLOWUPS_ROOT/'summary.json'
    await wait_for(root,after)
    if (root/'summary.json').exists():
        return
    await DualBackend(root,tool_calling=True).ensure(None)
    backend_state=read(root/'backend_state.json');results=[]
    for repeat in range(1,4):
        write(root/'status.json',{'state':'running','repeat':repeat,'total_repeats':3,
                                 'parallel_benchmarks':['spreadsheetbench','officeqa'],'time':time.time()})
        rows=await asyncio.gather(*(one(name,repeat,backend_state) for name in ['spreadsheetbench','officeqa']))
        results.append({'repeat':repeat,'results':{name:{'root':str(experiment_root(name,repeat)),
            'selected_test_score':result['selected_test_score']} for name,result in zip(['spreadsheetbench','officeqa'],rows)}})
        write(root/'results.json',results)
    write(root/'summary.json',{'state':'complete','experiments':6,'max_skill_characters':12000,'results':results})
    write(root/'status.json',{'state':'complete','time':time.time()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    root=parser.parse_args().output.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    asyncio.run(run(root))


if __name__=='__main__':
    main()

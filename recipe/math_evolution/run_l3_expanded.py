import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import time

from recipe.math_evolution.model_service import ModelService
from recipe.math_evolution.run_experiment import write


async def main(args):
    repo=Path(__file__).resolve().parents[2]
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    source=args.source.resolve()
    data=root/'verified_sft.jsonl'
    if not data.exists():shutil.copy2(source/'evolution/epoch1_batch3/verified_sft.jsonl',data)
    model=repo/'.models/Qwen3.5-4B'
    service=ModelService(root,model)
    _,original=service.running()
    original=original or model
    write(root/'experiment.json',{'source':str(source),'model':str(model),'rank':16,
        'max_samples':1024,'seed':6000,'learning_rate':5e-5,'max_length':4096,
        'epochs':1,'batch_selection':'Forward/backward/update on longest selected examples; reserve 5% device memory',
        'original_service_model':str(original),'time':time.time()})

    async def job(output,batch,probe=False):
        output.mkdir(parents=True,exist_ok=True)
        command=[str(repo/'.venv-math-l3/bin/python'),'-u','-m','recipe.math_evolution.train_lora',
            '--model',str(model),'--data',str(data),'--output',str(output),'--rank','16',
            '--max-samples','1024','--seed','6000','--batch-size',str(batch),
            '--gradient-accumulation',str(args.gradient_accumulation if args.batch_size else max(1,8//batch)),
            '--max-steps','1024']
        if not probe:command+=['--allow-batch-resize']
        command+=['--probe-batch'] if probe else ['--merge']
        write(output/'command.json',{'command':command})
        with (output/'train.log').open('a') as log:
            child=await asyncio.create_subprocess_exec(*command,cwd=repo,
                env=dict(os.environ,PYTORCH_ALLOC_CONF='expandable_segments:True'),
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
            write(root/'child.json',{'pid':child.pid,'probe':probe,'batch':batch,'time':time.time()})
            try:
                while line:=await child.stdout.readline():
                    text=line.decode(errors='replace');log.write(text);log.flush()
                    try:
                        row=json.loads(text)
                        if row.get('stage')=='l3_training':
                            write(root/'status.json',{'phase':'training','state':'running',**row})
                            print(text,end='',flush=True)
                    except ValueError:pass
                return await child.wait()
            finally:
                if child.returncode is None:
                    child.kill();await child.wait()

    try:
        await service.stop()
        import torch
        total=torch.cuda.get_device_properties(0).total_memory
        async def probe(batch):
            output=root/'probes'/f'batch_{batch}'
            write(root/'status.json',{'phase':'batch_probe','state':'running','batch_size':batch,'time':time.time()})
            if not (output/'probe_result.json').exists():
                code=await job(output,batch,True)
                if code:
                    text=(output/'train.log').read_text()
                    if 'out of memory' not in text.lower():
                        raise RuntimeError(f'Batch {batch} probe failed for a reason other than OOM; inspect {output}/train.log')
                    write(output/'failure.json',{'oom':True,'exit_code':code})
                    print(f'BATCH_PROBE batch={batch} OOM',flush=True)
                    return False
            result=json.loads((output/'probe_result.json').read_text())
            fits=result['peak_memory_bytes']<=total*.95
            print(f'BATCH_PROBE batch={batch} fits={fits} peak_GiB={result["peak_memory_bytes"]/2**30:.2f}',flush=True)
            return fits
        if args.batch_size:
            low=args.batch_size
            write(root/'fixed_batch_override.json',{'batch_size':low,'gradient_accumulation':args.gradient_accumulation,
                'reason':'User requested fixed batch 4 and gradient accumulation 2 for subsequent training',
                'time':time.time()})
        else:
            low=0;high=1
            while await probe(high):
                low=high
                high*=2
                if high>1024:break
            if low==0:raise RuntimeError('Batch 1 cannot fit safely')
            while high-low>1:
                middle=(high+low)//2
                if await probe(middle):low=middle
                else:high=middle
            write(root/'batch_selection.json',{'selected_batch_size':low,'first_unusable_batch_size':high,
                'device_total_memory_bytes':total,'memory_margin_fraction':.05,
                'gradient_accumulation':max(1,8//low),'time':time.time()})
        if await job(root/'training',low):raise RuntimeError('Expanded LoRA training failed; inspect training/train.log')
        result=json.loads((root/'training/result.json').read_text())
        if result['examples']!=1024 or not result['trained'] or result['changed_parameter_count']<=0:
            raise RuntimeError('Training did not satisfy the 1024-example requirement')
        write(root/'result.json',result)
        write(root/'status.json',{'phase':'restore_service','state':'running','time':time.time()})
        await service.ensure(original)
        write(root/'status.json',{'phase':'complete','state':'complete','time':time.time(),'result':result})
    except BaseException as exc:
        write(root/'status.json',{'phase':'failed','state':'needs_attention','error':str(exc),'time':time.time()})
        await service.ensure(original)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=0)
    parser.add_argument('--gradient-accumulation',type=int,default=2)
    asyncio.run(main(parser.parse_args()))

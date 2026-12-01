import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request


class ModelService:
    def __init__(self, root, model, port=8000):
        self.root=root
        self.base=model.resolve()
        self.state=root/'model_service_state.json'
        self.port=port

    def running(self):
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:
                argv=[part.decode() for part in (proc/'cmdline').read_bytes().split(b'\0') if part]
                if ('serve' in argv and '--served-model-name' in argv and
                    argv[argv.index('--served-model-name')+1]=='qwen3.5-4b' and
                    '--port' in argv and argv[argv.index('--port')+1]==str(self.port)):
                    return int(proc.name),Path(argv[argv.index('serve')+1]).resolve()
            except (OSError,ValueError,IndexError):pass
        return None,None

    async def stop(self):
        pid,model=self.running()
        if pid is None:return
        parents={}
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:parents[int(proc.name)]=int((proc/'stat').read_text().rsplit(')',1)[1].split()[1])
            except OSError:pass
        owned={pid}
        while True:
            new={p for p,parent in parents.items() if parent in owned}
            if new<=owned:break
            owned|=new
        fingerprints={}
        for child in owned:
            try:fingerprints[child]=(Path(f'/proc/{child}/stat').read_text().rsplit(')',1)[1].split()[19])
            except OSError:pass
        for child in sorted(owned,reverse=True):
            try:os.kill(child,signal.SIGTERM)
            except ProcessLookupError:pass
        await asyncio.sleep(10)
        for child in owned:
            if Path(f'/proc/{child}/cmdline').exists():
                try:
                    fingerprint=Path(f'/proc/{child}/stat').read_text().rsplit(')',1)[1].split()[19]
                    if fingerprint==fingerprints.get(child) and Path(f'/proc/{child}/cmdline').read_bytes():
                        os.kill(child,signal.SIGKILL)
                except (OSError,IndexError):pass
        await asyncio.sleep(3)
        self.state.write_text(json.dumps({'state':'stopped_for_training','previous_model':str(model),'time':time.time()}))

    async def ensure(self, model):
        model=Path(model).resolve()
        pid,current=self.running()
        if pid is not None and current==model:
            deadline=time.time()+300
            while time.time()<deadline:
                try:
                    def health():
                        return json.loads(urllib.request.urlopen(f'http://127.0.0.1:{self.port}/v1/models',timeout=3).read())
                    result=await asyncio.to_thread(health)
                    if any(Path(row['root']).resolve()==model for row in result['data']):return
                except (OSError,ValueError,KeyError):pass
                await asyncio.sleep(3)
            raise RuntimeError('Existing model service failed its readiness check')
        await self.stop()
        repo=Path(__file__).resolve().parents[2]
        command=[str(repo/'.venv/bin/vllm'),'serve',str(model),'--served-model-name','qwen3.5-4b',
            '--host','127.0.0.1','--port',str(self.port),'--dtype','bfloat16','--max-model-len','32768',
            '--enforce-eager','--reasoning-parser','qwen3','--enable-auto-tool-choice',
            '--tool-call-parser','qwen3_xml','--gpu-memory-utilization','0.85','--max-num-seqs','64']
        # Match the working local service environment in scripts/start_vllm_qwen.sh.
        toolkit=repo/'.cuda-toolkit'
        env=dict(os.environ,CUDA_HOME=str(toolkit),CC=str(toolkit/'bin/x86_64-conda-linux-gnu-gcc'),
            CXX=str(toolkit/'bin/x86_64-conda-linux-gnu-g++'))
        env['LD_LIBRARY_PATH']=str(toolkit/'lib')+':'+env.get('LD_LIBRARY_PATH','')
        env['PATH']=':'.join(map(str,[repo/'.venv/bin',toolkit/'bin',repo/'runs/toolchain']))+':'+env.get('PATH','')
        with (self.root/'model_service.log').open('a') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,cwd=repo,env=env)
        deadline=time.time()+300
        while time.time()<deadline:
            if child.poll() is not None:
                raise RuntimeError(f'Model service exited {child.returncode}; inspect model_service.log')
            try:
                def health():
                    return json.loads(urllib.request.urlopen(f'http://127.0.0.1:{self.port}/v1/models',timeout=3).read())
                result=await asyncio.to_thread(health)
                if any(Path(row['root']).resolve()==model for row in result['data']):
                    self.state.write_text(json.dumps({'state':'serving','model':str(model),'pid':child.pid,
                        'command':command,'time':time.time()}));return
            except (OSError,ValueError,KeyError):pass
            await asyncio.sleep(3)
        raise RuntimeError('Model service did not become healthy within five minutes')


class LocalLoRABridge:
    def __init__(self, service, root):
        self.service=service
        self.root=root

    async def fit(self, spec, bundle=None, ledger=None):
        from layerevo.evolution.training import TrainingResult
        output=Path(spec.output_dir)
        done=output/'result.json'
        if done.exists():
            data=json.loads(done.read_text())
        else:
            output.mkdir(parents=True,exist_ok=True)
            incumbent=Path(spec.base_model)
            await self.service.stop()
            repo=Path(__file__).resolve().parents[2]
            command=[str(repo/'.venv-math-l3/bin/python'),'-u','-m','recipe.math_evolution.train_lora',
                '--model',str(incumbent),'--data',spec.extras['data_path'],'--output',str(output),
                '--rank',str(spec.lora_rank),'--learning-rate',str(spec.learning_rate),
                '--max-samples',str(spec.extras.get('max_samples',1024)),
                '--epochs',str(spec.epochs),
                '--batch-size',str(spec.extras.get('batch_size',4)),
                '--gradient-accumulation',str(spec.extras.get('gradient_accumulation',2)),
                '--seed',str(spec.extras.get('seed',6000)),'--merge']
            try:
                process=await asyncio.create_subprocess_exec(*command,cwd=repo,
                    env=dict(os.environ,PYTORCH_ALLOC_CONF='expandable_segments:True'),
                    stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
                async def read_output():
                    with (output/'train.log').open('a') as log:
                        while line:=await process.stdout.readline():
                            text=line.decode(errors='replace');log.write(text);log.flush()
                            print(text,end='',flush=True)
                            try:
                                row=json.loads(text)
                                if row.get('stage')=='l3_training':
                                    from recipe.math_evolution.run_experiment import write
                                    write(self.root/'status.json',{'phase':'l3_training','state':'running',
                                        'completed':row['step'],'total':row['total_steps'],'time':time.time()})
                            except ValueError:pass
                        return await process.wait()
                code=await asyncio.wait_for(read_output(),timeout=14400)
                if code:raise RuntimeError(f'L3 training failed with exit {code}; see {output}/train.log')
            except BaseException:
                if 'process' in locals() and process.returncode is None:
                    process.kill();await process.wait()
                await self.service.ensure(incumbent)
                raise
            data=json.loads(done.read_text())
        if not data.get('trained') or not data.get('merged_model') or data['changed_parameter_count']<=0:
            raise RuntimeError('L3 backend did not produce a model with verified parameter updates')
        return TrainingResult(artifact_path=data['adapter'],train_steps=data['train_steps'],
            train_tokens=data['train_tokens'],log=data)

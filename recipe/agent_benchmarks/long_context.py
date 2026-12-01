import asyncio
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import urllib.error
import urllib.request

from recipe.agent_benchmarks.run_suite import write

REPO = Path('/home/tsinghua/LayerEvo')
WINDOW = 131072


def thaw(root, only_if_owner_dead=False):
    marker = root/'paused_for_context_upgrade.json'
    if marker.exists():
        state = json.loads(marker.read_text())
        if only_if_owner_dead and state.get('owner_pid'):
            try:
                os.kill(state['owner_pid'], 0)
            except ProcessLookupError:
                pass
            else:
                return
        for unit in state['units']:
            subprocess.run(['systemctl', '--user', 'thaw', unit], check=False)
        marker.unlink()


async def upgrade(root, units):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'context_upgrade.lock').open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(1)
        await upgrade_locked(root, units)


async def upgrade_locked(root, units):
    if ready():
        await ensure(root)
        return
    paused = []
    marker = root/'paused_for_context_upgrade.json'
    if marker.exists():
        paused = json.loads(marker.read_text())['units']
    try:
        for unit in units:
            active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit]).returncode == 0
            frozen = subprocess.check_output(['systemctl', '--user', 'show', unit,
                                              '-p', 'FreezerState', '--value'], text=True).strip()
            if active and frozen != 'frozen' and unit not in paused:
                paused.append(unit)
                write(marker, {'units': paused, 'owner_pid': os.getpid()})
                command(['systemctl', '--user', 'freeze', unit])
        await ensure(root)
    finally:
        thaw(root)


def request(port, path='/v1/models', body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300 if body else 10) as response:
        return json.load(response)


def ready():
    try:
        from recipe.agent_benchmarks.gpu_autoscale import monitored_hosts
        return (all(request(port)['data'][0]['max_model_len'] >= WINDOW for _, _, port in monitored_hosts())
                and request(18092, '/layerevo/context')['max_context_tokens'] == 32768
                and request(28094, '/layerevo/context')['max_context_tokens'] == WINDOW)
    except (OSError, ValueError, KeyError):
        return False


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


UPDATE_PRIMARY = '''import pathlib, subprocess, sys
root, unit, port = sys.argv[1:]
root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
for file in [pathlib.Path.home()/'.config/layerevo/serve_qwen_v029.sh', pathlib.Path('/home/tsinghua/LayerEvo/recipe/math_evolution/serve_dual.sh')]:
    if file.exists():
        text=file.read_text()
        text=text.replace('--max-model-len 32768', '--max-model-len ${LAYEREVO_MAX_MODEL_LEN:-32768}')
        file.write_text(text)
folder=pathlib.Path.home()/'.config/systemd/user'/f'{unit}.service.d';folder.mkdir(parents=True,exist_ok=True)
(folder/'zzzz-long-context.conf').write_text(f'[Service]\\nEnvironment=LAYEREVO_MAX_MODEL_LEN=131072\\nStandardOutput=append:{root}/model_{port}.log\\nStandardError=append:{root}/model_{port}.log\\n')
subprocess.run(['systemctl','--user','daemon-reload'],check=True)
subprocess.run(['systemctl','--user','reset-failed',unit],check=True)
subprocess.run(['systemctl','--user','restart',unit],check=True)
'''

UPDATE_CLOUD = '''import re, subprocess
text=subprocess.check_output(['systemctl','cat','vllm-qwen'],text=True)
start=[s.removeprefix('ExecStart=') for s in text.splitlines() if s.startswith('ExecStart=') and s!='ExecStart='][-1]
if '--tool-call-parser qwen3_coder' not in start: raise RuntimeError('Cloud parser is not aligned')
start,count=re.subn(r'--max-model-len\\s+\\d+','--max-model-len 131072',start)
if count!=1: raise RuntimeError('Cannot identify cloud context argument')
content='[Service]\\nExecStart=\\nExecStart='+start+'\\n'
subprocess.run(['sudo','-n','mkdir','-p','/etc/systemd/system/vllm-qwen.service.d'],check=True)
subprocess.run(['sudo','-n','tee','/etc/systemd/system/vllm-qwen.service.d/zzzz-layerevo-context.conf'],input=content,text=True,stdout=subprocess.DEVNULL,check=True)
subprocess.run(['sudo','-n','systemctl','daemon-reload'],check=True)
subprocess.run(['sudo','-n','systemctl','reset-failed','vllm-qwen'],check=True)
subprocess.run(['sudo','-n','systemctl','restart','vllm-qwen'],check=True)
'''


def update(host, script, *args):
    argv = ['python3', '-', *map(str, args)]
    if host:
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, shlex.join(argv)]
    command(argv, input=script)


def proxies(root):
    folder = Path.home()/'.config/systemd/user/layerevo-math256-proxy.service.d'
    folder.mkdir(parents=True, exist_ok=True)
    executable = f'{REPO}/.venv/bin/python -m recipe.math_evolution.dual_proxy'
    endpoints = ' --endpoints http://127.0.0.1:18090 http://127.0.0.1:18091'
    (folder/'zzzz-context-cap.conf').write_text('[Service]\nExecStart=\nExecStart='+executable+endpoints+
                                               ' --max-context-tokens 32768 --optional-gpu-timeout 1200\n')
    command(['systemctl', '--user', 'daemon-reload'])
    command(['systemctl', '--user', 'restart', 'layerevo-math256-proxy.service'])
    # The reflection proxy has a separate 128K limit; actors retain the original 32K limit.
    active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', 'layerevo-long-context-proxy.service']).returncode == 0
    if not active:
        write(root/'long_admission.json', {'limit': 3})
        loaded = subprocess.check_output(['systemctl', '--user', 'show',
            'layerevo-long-context-proxy.service', '-p', 'LoadState', '--value'], text=True).strip()
        if loaded != 'not-found':
            command(['systemctl', '--user', 'reset-failed', 'layerevo-long-context-proxy.service'])
            command(['systemctl', '--user', 'start', 'layerevo-long-context-proxy.service'])
            return
        command(['systemd-run', '--user', '--unit=layerevo-long-context-proxy', '--property=Restart=always',
            '--property=RestartSec=10', '--property=WorkingDirectory='+str(REPO),
            '--setenv=TOKENIZERS_PARALLELISM=false',
            '--property=StandardOutput=append:'+str(root/'long_proxy.log'),
            '--property=StandardError=append:'+str(root/'long_proxy.log'),
            str(REPO/'.venv/bin/python'), '-m', 'recipe.math_evolution.dual_proxy', '--port', '28094',
            '--endpoints', 'http://127.0.0.1:18090', 'http://127.0.0.1:18091',
            '--max-context-tokens', str(WINDOW), '--optional-gpu-timeout', '1200',
            '--admission-config', str(root/'long_admission.json')])


async def ensure(root):
    if not ready():
        for _ in range(600):
            if request(18092, '/layerevo/admission')['active'] == 0:
                break
            await asyncio.sleep(2)
        else:
            raise RuntimeError('Previous inference requests did not drain before context upgrade')
        write(root/'status.json', {'state': 'configuring', 'stage': '128K reflection replicas', 'time': time.time()})
        # Called only after the previous experiment's complete marker exists.
        await asyncio.to_thread(proxies, root)
        from recipe.agent_benchmarks.gpu_autoscale import monitored_hosts
        updates = [
            asyncio.to_thread(update, None, UPDATE_PRIMARY, root, 'layerevo-math256-model-local', '18090'),
            asyncio.to_thread(update, 'tsinghua@219.223.185.205', UPDATE_PRIMARY, root, 'layerevo-math256-model-remote', '18091')]
        if any(name == 'cloud' for name, _, _ in monitored_hosts()):
            updates.append(asyncio.to_thread(update, 'layerevo-cloud', UPDATE_CLOUD))
        await asyncio.gather(*updates)
        for _ in range(180):
            if ready():
                break
            await asyncio.sleep(5)
        else:
            raise RuntimeError('Configured 128K model replicas and both proxies must become healthy')
    if not (root/'long_context_ready.json').exists():
        payload = {'model': 'qwen35-raw', 'messages': [{'role': 'user', 'content': 'data '*35000+'Reply OK.'}],
                   'max_tokens': 8, 'chat_template_kwargs': {'enable_thinking': False}}
        result = await asyncio.to_thread(request, 28094, '/v1/chat/completions', payload)
        if result['usage']['prompt_tokens'] <= 32768:
            raise RuntimeError('Long-context preflight did not exceed the original 32K limit')
        try:
            await asyncio.to_thread(request, 18092, '/v1/chat/completions', payload)
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
            error.close()
        else:
            raise RuntimeError('Actor gateway did not preserve its 32K limit')
        write(root/'long_context_ready.json', {'state': 'complete', 'replicas': 3, 'actor_context': 32768,
            'reflection_context': WINDOW, 'preflight_prompt_tokens': result['usage']['prompt_tokens'],
            'time': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--thaw', type=Path)
    action.add_argument('--upgrade-root', type=Path)
    parser.add_argument('--pause-unit', action='append', default=[])
    args = parser.parse_args()
    if args.thaw:
        thaw(args.thaw, only_if_owner_dead=True)
    else:
        asyncio.run(upgrade(args.upgrade_root, args.pause_unit))

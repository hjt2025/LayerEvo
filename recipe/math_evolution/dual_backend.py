"""Own two inference replicas and distributed LoRA jobs for the math suite."""

import asyncio
import hashlib
import json
import os
import shlex
from pathlib import Path
import subprocess
import time
import urllib.request

from recipe.math_evolution.run_experiment import read, write

REPO = Path(os.environ.get('LAYEREVO_REPO', str(Path(__file__).resolve().parents[2])))
REMOTE = 'tsinghua@219.223.185.205'
ENV = Path(os.environ.get('LAYEREVO_VERL_ENV', str(Path.home() / '.venvs/layerevo-verl')))


def command(argv, **kwargs):
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def ssh(script, *args):
    return command(['ssh', '-o', 'ConnectTimeout=15', REMOTE,
                    shlex.join(['bash', '-s', '--', *map(str, args)])],
                   input=script, text=True)


def health(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f'http://127.0.0.1:{port}/v1/models', timeout=5) as response:
            return any(row['id'] == 'qwen3.5-4b' for row in json.load(response)['data'])
    except Exception:
        return False


def restart_existing_replica(unit, root, port, adapter, tools, max_model_len=None):
    script = '''set -e
unit=$1
root=$2
port=$3
adapter=$4
tools=$5
max_model_len=$6
if ! systemctl --user cat "$unit.service" >/dev/null 2>&1; then exit 3; fi
launcher=/home/tsinghua/LayerEvo/recipe/math_evolution/serve_dual.sh
if [[ "$tools" == tools && -f "$HOME/.config/layerevo/serve_qwen_v029.sh" ]]; then
 launcher="$HOME/.config/layerevo/serve_qwen_v029.sh"
fi
folder="$XDG_RUNTIME_DIR/systemd/user/$unit.service.d"
mkdir -p "$folder" "$root"
max_context_env=""
if [[ -n "$max_model_len" ]]; then
 max_context_env="Environment=LAYEREVO_MAX_MODEL_LEN=$max_model_len"
fi
cat > "$folder/zz-layerevo-backend.conf" <<UNIT
[Service]
ExecStart=
ExecStart=/bin/bash "$launcher" "$port" "$adapter" "$tools"
$max_context_env
StandardOutput=append:$root/model_$port.log
StandardError=append:$root/model_$port.log
UNIT
systemctl --user daemon-reload
systemctl --user reset-failed "$unit.service" 2>/dev/null || true
systemctl --user start "$unit.service"
'''
    args = [unit, str(root), str(port), adapter, tools, str(max_model_len or '')]
    result = subprocess.run(['bash', '-s', '--', *args], input=script, text=True) if port == 18090 else subprocess.run(
        ['ssh', '-o', 'ConnectTimeout=15', REMOTE, shlex.join(['bash', '-s', '--', *args])], input=script, text=True)
    if result.returncode == 3:
        return False
    result.check_returncode()
    return True


class DualBackend:
    def __init__(self, root, tool_calling=False, sft_max_length=4096, keep_sft_checkpoints=0,
                 max_model_len=None):
        self.root = Path(root)
        self.tool_calling = tool_calling
        self.sft_max_length = sft_max_length
        self.keep_sft_checkpoints = keep_sft_checkpoints
        self.max_model_len = max_model_len

    def ensure_helpers(self):
        for unit, argv in [
            ('layerevo-math256-tunnel', ['ssh', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=30',
              '-o', 'ServerAliveCountMax=3', '-N', '-L', '127.0.0.1:18091:127.0.0.1:18091', REMOTE]),
            ('layerevo-math256-proxy', [str(REPO / '.venv/bin/python'), '-m', 'recipe.math_evolution.dual_proxy',
              '--endpoints', 'http://127.0.0.1:18090', 'http://127.0.0.1:18091'])]:
            active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit + '.service']).returncode == 0
            if not active:
                subprocess.run(['systemctl', '--user', 'reset-failed', unit + '.service'], capture_output=True)
                command(['systemd-run', '--user', '--unit=' + unit, '--property=Restart=always',
                         '--property=RestartSec=5', '--property=WorkingDirectory=' + str(REPO), *argv])

    def stop_sync(self):
        subprocess.run(['systemctl', '--user', 'stop', 'layerevo-math256-model-local.service'], capture_output=True)
        ssh('systemctl --user stop layerevo-math256-model-remote.service 2>/dev/null || true\n')

    async def stop(self):
        await asyncio.to_thread(self.stop_sync)

    def ensure_sync(self, adapter=None):
        adapter = str(Path(adapter).resolve()) if adapter else ''
        state = self.root / 'backend_state.json'
        if os.environ.get('LAYEREVO_EXTERNAL_BACKEND') == '1':
            if not health(18092):
                raise RuntimeError('LAYEREVO_EXTERNAL_BACKEND=1 set, but http://127.0.0.1:18092/v1/models is not healthy')
            write(state, {'adapter': adapter, 'gpus': int(os.environ.get('LAYEREVO_GPU_COUNT', '8')),
                          'tool_calling': self.tool_calling, 'external': True, 'ready_at': time.time()})
            return
        self.ensure_helpers()
        outage_path = REPO / 'runs/inference_device_outage.json'
        if outage_path.exists() and not adapter and self.tool_calling:
            outage = read(outage_path)
            same_boot = outage.get('boot_id') == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            if (outage.get('local_gpu_unavailable') and same_boot
                    and not health(18090) and health(18091)):
                write(state, {'adapter': adapter, 'gpus': 1, 'tool_calling': self.tool_calling,
                    'ready_at': time.time(), 'available_hosts': ['remote'], 'outage_record': str(outage_path)})
                return
        current = read(state) if state.exists() else {}
        if (current.get('adapter') == adapter
                and current.get('tool_calling', False) == self.tool_calling
                and current.get('max_model_len') == self.max_model_len
                and health(18090) and health(18091)):
            return
        self.stop_sync()
        if adapter:
            command(['rsync', '-az', '--mkpath', adapter + '/', f'{REMOTE}:{adapter}/'])
            digest = hashlib.sha256((Path(adapter) / 'adapter_model.safetensors').read_bytes()).hexdigest()
            ssh('set -e\nprintf "%s  %s\\n" "$1" "$2/adapter_model.safetensors" | sha256sum -c\n', digest, adapter)
        subprocess.run(['systemctl', '--user', 'reset-failed', 'layerevo-math256-model-local.service'], capture_output=True)
        model_env = f'LAYEREVO_MAX_MODEL_LEN={self.max_model_len}' if self.max_model_len else ''
        if not restart_existing_replica('layerevo-math256-model-local', self.root, 18090, adapter,
                                       'tools' if self.tool_calling else '', self.max_model_len):
            command(['systemd-run', '--user', '--unit=layerevo-math256-model-local',
                 *(['--setenv=' + model_env] if model_env else []),
                 '--property=WorkingDirectory=' + str(REPO), '--property=TimeoutStopSec=25',
                 '--property=Restart=on-failure', '--property=RestartSec=10',
                 '--property=StandardOutput=append:' + str(self.root / 'model_local.log'),
                 '--property=StandardError=append:' + str(self.root / 'model_local.log'),
                 'bash', str(REPO / 'recipe/math_evolution/serve_dual.sh'), '18090', adapter,
                 'tools' if self.tool_calling else ''])
        if not restart_existing_replica('layerevo-math256-model-remote', self.root, 18091, adapter,
                                       'tools' if self.tool_calling else '', self.max_model_len):
            ssh('''set -e
mkdir -p "$1"
systemctl --user reset-failed layerevo-math256-model-remote.service 2>/dev/null || true
backend_env=()
if [[ -n "$4" ]]; then backend_env=("--setenv=$4"); fi
systemd-run --user --unit=layerevo-math256-model-remote --property=WorkingDirectory=/home/tsinghua/LayerEvo "${backend_env[@]}" \
 --property=TimeoutStopSec=25 --property=Restart=on-failure --property=RestartSec=10 \
 --property="StandardOutput=append:$1/model_remote.log" \
 --property="StandardError=append:$1/model_remote.log" \
 bash /home/tsinghua/LayerEvo/recipe/math_evolution/serve_dual.sh 18091 "$2" "$3"
''', str(self.root), adapter, 'tools' if self.tool_calling else '', model_env)
        for _ in range(180):
            if health(18090) and health(18091):
                write(state, {'adapter': adapter, 'gpus': 2, 'tool_calling': self.tool_calling,
                              'max_model_len': self.max_model_len, 'ready_at': time.time()})
                return
            time.sleep(5)
        raise RuntimeError('Both math inference replicas must become healthy')

    async def ensure(self, adapter=None):
        await asyncio.to_thread(self.ensure_sync, adapter)

    async def fit(self, data, output, adapter=None):
        from recipe.math_evolution.lora import target_modules
        output = Path(output)
        targets = target_modules(output)
        if (output / 'result.json').exists():
            return read(output / 'result.json')['adapter']
        await self.stop()
        output.mkdir(parents=True, exist_ok=True)
        ssh('mkdir -p "$1" "$2"\n', str(output), str(Path(data).parent))
        command(['rsync', '-az', '--mkpath', str(data), f'{REMOTE}:{data}'])
        if adapter:
            command(['rsync', '-az', '--mkpath', str(adapter) + '/', f'{REMOTE}:{adapter}/'])
        script = '''set -e
cd /home/tsinghua/LayerEvo
export PYTHONPATH=/home/tsinghua/LayerEvo
export NCCL_SOCKET_IFNAME=enp3s0 GLOO_SOCKET_IFNAME=enp3s0 NCCL_IB_DISABLE=1 OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=/home/tsinghua/LayerEvo/.cuda-toolkit
export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
export PATH="/home/tsinghua/.venvs/layerevo-verl/bin:$CUDA_HOME/bin:/home/tsinghua/LayerEvo/runs/toolchain:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
exec /home/tsinghua/.venvs/layerevo-verl/bin/torchrun --nnodes=2 --nproc-per-node=1 \
 --node-rank="$1" --master-addr=219.223.187.24 --master-port=29671 \
 -m recipe.math_evolution.train_lora_dual --data "$2" --output "$3" --initial-adapter "$4" --target-modules-json "$5" --max-length "$6" --keep-step-checkpoints "$7"
'''
        launch = output / 'train_launch.sh'
        launch.write_text(script)
        command(['rsync', '-az', '--mkpath', str(launch), f'{REMOTE}:{launch}'])
        remote_command = '''set -e
systemctl --user stop layerevo-math256-training.service 2>/dev/null || true
systemctl --user reset-failed layerevo-math256-training.service 2>/dev/null || true
exec systemd-run --user --wait --pipe --collect --unit=layerevo-math256-training \
 --property=WorkingDirectory=/home/tsinghua/LayerEvo --property=TimeoutStopSec=25 \
 bash "$1/train_launch.sh" 1 "$2" "$1" "$3" "$4" "$5" "$6"
'''
        remote = await asyncio.create_subprocess_exec('ssh', '-o', 'ServerAliveInterval=30', REMOTE,
            shlex.join(['bash', '-s', '--', str(output), str(data), str(adapter or ''), json.dumps(targets),
                        str(self.sft_max_length), str(self.keep_sft_checkpoints)]),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        remote.stdin.write(remote_command.encode())
        await remote.stdin.drain()
        remote.stdin.close()
        subprocess.run(['systemctl', '--user', 'reset-failed', 'layerevo-math256-training-local.service'], capture_output=True)
        local = await asyncio.create_subprocess_exec('systemd-run', '--user', '--wait', '--pipe', '--collect',
            '--unit=layerevo-math256-training-local', '--property=TimeoutStopSec=25',
            '--property=WorkingDirectory=' + str(REPO),
            'bash', str(launch), '0', str(data), str(output), str(adapter or ''), json.dumps(targets),
            str(self.sft_max_length), str(self.keep_sft_checkpoints),
            cwd=REPO, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)

        async def drain(process, name):
            with (output / name).open('a') as log:
                while line := await process.stdout.readline():
                    log.write(line.decode(errors='replace')); log.flush()
                    print(line.decode(errors='replace').rstrip(), flush=True)
            return await process.wait()

        try:
            codes = await asyncio.wait_for(asyncio.gather(drain(local, 'train_local.log'),
                                                        drain(remote, 'train_remote.log')), timeout=10800)
            if any(codes):
                raise RuntimeError(f'Dual GPU LoRA training exited {codes}')
        finally:
            if local.returncode is None:
                subprocess.run(['systemctl', '--user', 'stop', 'layerevo-math256-training-local.service'], capture_output=True)
                await local.wait()
            if remote.returncode is None:
                ssh('systemctl --user stop layerevo-math256-training.service 2>/dev/null || true\n')
                remote.terminate()
                await remote.wait()
        result = read(output / 'result.json')
        if result['world_size'] != 2 or not result['trained']:
            raise RuntimeError('Expected verified dual GPU training')
        return result['adapter']

    async def fit_grpo(self, tasks, prompt, suite_manifest, output, adapter=None):
        from transformers import AutoTokenizer
        from recipe.math_evolution.lora import target_modules
        output = Path(output).resolve()
        if (output / 'result.json').exists():
            return read(output / 'result.json')['adapter']
        output.mkdir(parents=True, exist_ok=True)
        rows = [{'task_id': task.metadata['task_id'], 'prompt': [
            {'role': 'system', 'content': Path(prompt).read_text().rstrip('\n')},
            {'role': 'user', 'content': task.description}]} for task in tasks]
        data = output / 'train.jsonl'
        data.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
        private = [{'task_id': task.metadata['task_id'], 'question': task.description, 'label': task.label} for task in tasks]
        write(output / 'catalog.json', private)
        tokenizer = AutoTokenizer.from_pretrained(REPO / '.models/Qwen3.5-4B', local_files_only=True)
        lengths = [len(tokenizer.apply_chat_template(row['prompt'], tokenize=True, return_dict=False,
                   add_generation_prompt=True, enable_thinking=False)) for row in rows]
        config = {'adapter_module': 'recipe.math_evolution.grpo_adapter',
                  'base_model': str(REPO / '.models/Qwen3.5-4B'), 'initial_adapter': adapter,
                  'train': str(data), 'suite_manifest': str(Path(suite_manifest).resolve()),
                  'environment_config': {'catalog_path': str(output / 'catalog.json')},
                  'world_size': 2, 'max_context': 8192, 'max_action_tokens': 4096, 'max_rounds': 1,
                  'max_response_length': 4096, 'max_prompt_length': max(lengths) + 32,
                  'learning_rate': 1e-6, 'beta': .02, 'lora_target_modules': target_modules(output),
                  'ray_address': '219.223.187.24:6392', 'seed': 6000,
                  'project_name': 'layerevo_math_grpo', 'reward_mode': 'integer_exact',
                  'total_training_steps': len(rows) // 2, 'save_freq': 10}
        if max(lengths) >= 8192 - 256:
            raise ValueError('L1 prompt leaves insufficient GRPO context')
        write(output / 'config.json', config)
        ssh('mkdir -p "$1"\n', str(output))
        command(['rsync', '-az', '--mkpath', str(Path(suite_manifest).resolve()), f'{REMOTE}:{Path(suite_manifest).resolve()}'])
        if adapter:
            command(['rsync', '-az', '--mkpath', str(adapter) + '/', f'{REMOTE}:{adapter}/'])
        await self.stop()
        process = await asyncio.create_subprocess_exec('bash', str(REPO / 'recipe/verl/run_dual_job.sh'), str(output),
            cwd=REPO, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        with (output / 'train.log').open('a') as log:
            while line := await process.stdout.readline():
                text = line.decode(errors='replace')
                log.write(text); log.flush()
                print(text.rstrip(), flush=True)
        code = await process.wait()
        if code:
            raise RuntimeError(f'Dual GPU GRPO failed with exit {code}; native checkpoints retained')
        if (output / 'no_update.json').exists():
            write(output / 'result.json', {'trained': True, 'updated': False, 'algorithm': 'GRPO',
                  'world_size': 2, 'train_steps': len(rows) // 2, 'tasks': len(rows), 'adapter': adapter,
                  'reason': read(output / 'no_update.json')['reason']})
            return adapter
        exported = read(output / 'final_export/export.json')
        result = {'trained': True, 'algorithm': 'GRPO', 'world_size': 2,
                  'train_steps': len(rows) // 2, 'tasks': len(rows), 'generations_per_prompt': 8,
                  'adapter': exported['adapter'], 'weights_sha256': exported['weights_sha256']}
        write(output / 'result.json', result)
        return result['adapter']

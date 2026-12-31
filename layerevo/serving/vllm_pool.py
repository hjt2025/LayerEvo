"""Single-node multi-GPU local vLLM + proxy lifecycle manager."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

from layerevo.io import REPO_ROOT
from layerevo.provider import active_model_path

PROXY_VARS = ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'no_proxy', 'NO_PROXY')


def _resolve_binaries() -> tuple[str, str]:
    venv = os.environ.get('LAYEREVO_VERL_ENV', '').strip()
    if venv:
        py_bin = str(Path(venv) / 'bin' / 'python')
        vllm_bin = str(Path(venv) / 'bin' / 'vllm')
        if Path(vllm_bin).is_file():
            return py_bin, vllm_bin
    py_bin = sys.executable
    vllm_bin = shutil.which('vllm') or str(Path(py_bin).with_name('vllm'))
    return py_bin, vllm_bin


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in PROXY_VARS}
    env['PYTHONPATH'] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get('PYTHONPATH') else str(REPO_ROOT)
    env['OMP_NUM_THREADS'] = '4'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['PYTHONUNBUFFERED'] = '1'
    env['VLLM_USE_V1'] = '1'
    if extra:
        env.update(extra)
    return env


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _probe_models(port: int, required_models: tuple[str, ...], timeout: float = 3.0) -> bool:
    try:
        with _opener().open(f'http://127.0.0.1:{port}/v1/models', timeout=timeout) as resp:
            if resp.status != 200:
                return False
            ids = {row.get('id') for row in json.load(resp).get('data', [])}
            return all(m in ids for m in required_models)
    except Exception:
        return False


def _probe_proxy(port: int, timeout: float = 3.0) -> bool:
    try:
        with _opener().open(f'http://127.0.0.1:{port}/layerevo/scheduler', timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _kill_pid(pid: int) -> None:
    if not pid or pid <= 1:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                return
        deadline = time.monotonic() + (12.0 if sig == signal.SIGTERM else 3.0)
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.25)


def _gpu_memory_used_mb(gpus: list[int]) -> dict[int, int]:
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
            text=True,
            timeout=10,
        )
    except Exception:
        return {}
    result = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            idx = int(parts[0])
            if idx in gpus:
                result[idx] = int(parts[1])
    return result


class LocalVLLMPool:
    """Manages N local vLLM replicas behind vllm_proxy on a single multi-GPU node."""

    def __init__(
        self,
        state_root: Path,
        *,
        tool_calling: bool = False,
        multimodal: bool = False,
        max_model_len: int = 49152,
    ):
        self.state_root = Path(state_root)
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.log_dir = self.state_root / 'vllm_logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_root / 'local_vllm_pool.json'
        self.tool_calling = bool(tool_calling)
        self.multimodal = bool(multimodal)
        self.max_model_len = int(max_model_len)
        gpu_env = os.environ.get('LAYEREVO_LOCAL_VLLM_GPUS', '').strip()
        if gpu_env:
            self.gpus = [int(x.strip()) for x in gpu_env.split(',') if x.strip()]
        else:
            world = int(os.environ.get('LAYEREVO_WORLD_SIZE', '8'))
            self.gpus = list(range(world))
        self.base_port = int(os.environ.get('LAYEREVO_LOCAL_VLLM_BASE_PORT', '28110'))
        self.proxy_port = int(os.environ.get('LAYEREVO_LOCAL_VLLM_PROXY_PORT', '28102'))
        self.gpu_mem_util = float(os.environ.get('LAYEREVO_LOCAL_VLLM_GPU_MEM_UTIL', '0.85'))
        default_seqs = 48 if (self.tool_calling or self.multimodal) else 64
        self.max_num_seqs = int(os.environ.get('LAYEREVO_LOCAL_VLLM_MAX_NUM_SEQS', str(default_seqs)))
        self.enforce_eager = os.environ.get('LAYEREVO_LOCAL_VLLM_ENFORCE_EAGER', '0') == '1'
        self.lora_enforce_eager = os.environ.get('LAYEREVO_LOCAL_VLLM_LORA_ENFORCE_EAGER', '0') == '1'

    @property
    def proxy_base_url(self) -> str:
        return f'http://127.0.0.1:{self.proxy_port}/v1'

    @property
    def replica_ports(self) -> list[int]:
        return [self.base_port + i for i in range(len(self.gpus))]

    def _read_state(self) -> dict:
        if not self.state_file.is_file():
            return {}
        try:
            return json.loads(self.state_file.read_text())
        except Exception:
            return {}

    def _write_state(self, data: dict) -> None:
        tmp = self.state_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n')
        tmp.replace(self.state_file)

    def _is_healthy(self, required_models: tuple[str, ...]) -> bool:
        if not _probe_proxy(self.proxy_port):
            return False
        return all(_probe_models(port, required_models) for port in self.replica_ports)

    def stop_sync(self) -> None:
        state = self._read_state()
        pids = []
        if state.get('proxy_pid'):
            pids.append(int(state['proxy_pid']))
        for pid in state.get('replica_pids', []):
            if pid:
                pids.append(int(pid))
        for pid in pids:
            _kill_pid(pid)
        for port in [self.proxy_port, *self.replica_ports]:
            subprocess.run(
                ['pkill', '-TERM', '-f', '--', f'--port {port}'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        time.sleep(2.0)
        for port in [self.proxy_port, *self.replica_ports]:
            subprocess.run(
                ['pkill', '-KILL', '-f', '--', f'--port {port}'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        def _kill_orphan_vllm_gpu_procs() -> None:
            try:
                out = subprocess.check_output(
                    ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                    text=True,
                    timeout=10,
                )
            except Exception:
                return
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                cpid = int(parts[0])
                if cpid == os.getpid() or cpid <= 1:
                    continue
                try:
                    cmdline = Path(f'/proc/{cpid}/cmdline').read_bytes().decode('utf-8', errors='replace')
                except Exception:
                    continue
                if 'embedding_server' in cmdline:
                    continue
                if 'VLLM' in cmdline or 'vllm' in cmdline:
                    try:
                        os.kill(cpid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            mem = _gpu_memory_used_mb(self.gpus)
            if not mem or all(v < 4000 for v in mem.values()):
                break
            _kill_orphan_vllm_gpu_procs()
            time.sleep(1.0)
        self._write_state({'running': False, 'stopped_at': time.time()})

    async def stop(self) -> None:
        await asyncio.to_thread(self.stop_sync)

    def ensure_sync(self, adapter: str | None = None) -> str:
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                return self._ensure_sync_once(adapter)
            except RuntimeError as exc:
                last_err = exc
                if attempt == 0:
                    self.stop_sync()
                    time.sleep(5.0)
        assert last_err is not None
        raise last_err

    def _ensure_sync_once(self, adapter: str | None = None) -> str:
        adapter_str = str(Path(adapter).resolve()) if adapter else ''
        base_model = active_model_path()
        required_models = ('qwen35-raw', 'qwen3.5-4b')
        desired = {
            'running': True,
            'base_model': base_model,
            'adapter': adapter_str,
            'tool_calling': self.tool_calling,
            'multimodal': self.multimodal,
            'max_model_len': self.max_model_len,
            'gpus': self.gpus,
            'base_port': self.base_port,
            'proxy_port': self.proxy_port,
            'max_num_seqs': self.max_num_seqs,
            'gpu_mem_util': self.gpu_mem_util,
            'enforce_eager': self.enforce_eager,
            'lora_enforce_eager': self.lora_enforce_eager,
        }
        current = self._read_state()
        if (
            current.get('running')
            and all(current.get(k) == v for k, v in desired.items())
            and self._is_healthy(required_models)
        ):
            return self.proxy_base_url

        self.stop_sync()

        replica_procs: list[subprocess.Popen] = []
        replica_pids: list[int] = []
        endpoints: list[str] = []
        py_bin, vllm_bin = _resolve_binaries()

        for gpu, port in zip(self.gpus, self.replica_ports, strict=True):
            cmd = [
                vllm_bin, 'serve', base_model,
                '--host', '127.0.0.1',
                '--port', str(port),
                '--dtype', 'bfloat16',
                '--max-model-len', str(self.max_model_len),
                '--gpu-memory-utilization', str(self.gpu_mem_util),
                '--max-num-seqs', str(self.max_num_seqs),
                '--enable-prefix-caching',
            ]
            is_gemma = 'gemma' in Path(base_model).name.lower()
            reasoning_parser = os.environ.get(
                'LAYEREVO_VLLM_REASONING_PARSER',
                'gemma4' if is_gemma else 'qwen3',
            ).strip()
            if reasoning_parser:
                cmd += ['--reasoning-parser', reasoning_parser]
            if self.enforce_eager or (adapter_str and (self.lora_enforce_eager or self.multimodal)):
                cmd.append('--enforce-eager')
            if self.multimodal:
                mm_limits = '{"image":4,"video":0,"audio":0}' if is_gemma else '{"image":4,"video":0}'
                cmd += ['--limit-mm-per-prompt', mm_limits]
            else:
                mm_limits = '{"image":0,"video":0,"audio":0}' if is_gemma else '{"image":0,"video":0}'
                cmd += ['--limit-mm-per-prompt', mm_limits]
            if adapter_str:
                cmd += [
                    '--served-model-name', 'qwen35-raw',
                    '--enable-lora',
                    '--max-lora-rank', '16',
                    '--max-loras', '1',
                    '--lora-modules', f'qwen3.5-4b={adapter_str}',
                ]
            else:
                cmd += ['--served-model-name', 'qwen3.5-4b', 'qwen35-raw']
            if self.tool_calling:
                tool_parser = os.environ.get(
                    'LAYEREVO_VLLM_TOOL_CALL_PARSER',
                    'gemma4' if is_gemma else 'qwen3_coder',
                ).strip()
                cmd += ['--enable-auto-tool-choice', '--tool-call-parser', tool_parser]

            cache_root = self.state_root / f'vllm_cache_gpu{gpu}'
            cache_root.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f'vllm_gpu{gpu}_port{port}.log'
            log_file = log_path.open('ab')
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=_clean_env({'CUDA_VISIBLE_DEVICES': str(gpu), 'VLLM_CACHE_ROOT': str(cache_root)}),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_file.close()
            replica_procs.append(proc)
            replica_pids.append(proc.pid)
            endpoints.append(f'http://127.0.0.1:{port}')
            time.sleep(1.5)

        proxy_cmd = [
            py_bin, '-u', '-m', 'layerevo.serving.vllm_proxy',
            '--port', str(self.proxy_port),
            '--replica-config', str(self.state_root / 'extra_replicas.json'),
            '--endpoints', *endpoints,
        ]
        proxy_log = (self.log_dir / f'vllm_proxy_{self.proxy_port}.log').open('ab')
        proxy_proc = subprocess.Popen(
            proxy_cmd,
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            stdin=subprocess.DEVNULL,
            stdout=proxy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        proxy_log.close()

        self._write_state({
            **desired,
            'replica_pids': replica_pids,
            'proxy_pid': proxy_proc.pid,
            'endpoints': endpoints,
            'started_at': time.time(),
        })

        deadline = time.monotonic() + float(os.environ.get('LAYEREVO_LOCAL_VLLM_START_TIMEOUT', '900'))
        while time.monotonic() < deadline:
            for proc in replica_procs:
                if proc.poll() is not None:
                    self.stop_sync()
                    raise RuntimeError(
                        f'Spawned vLLM replica (pid={proc.pid}) exited early with rc={proc.returncode} '
                        f'(logs: {self.log_dir})'
                    )
            if proxy_proc.poll() is not None:
                self.stop_sync()
                raise RuntimeError(
                    f'Spawned vllm_proxy (pid={proxy_proc.pid}) exited early with rc={proxy_proc.returncode} '
                    f'(logs: {self.log_dir})'
                )
            if self._is_healthy(required_models):
                self._write_state({
                    **desired,
                    'replica_pids': replica_pids,
                    'proxy_pid': proxy_proc.pid,
                    'endpoints': endpoints,
                    'ready_at': time.time(),
                })
                return self.proxy_base_url
            time.sleep(3.0)
        self.stop_sync()
        raise RuntimeError(f'Local vLLM pool failed to become healthy within timeout (logs: {self.log_dir})')

    async def ensure(self, adapter: str | None = None) -> str:
        return await asyncio.to_thread(self.ensure_sync, adapter)

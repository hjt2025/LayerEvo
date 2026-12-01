"""Continuously probe the cloud RTX 4090 vLLM endpoint (127.0.0.1:28093) and
live-attach it to the shared LayerEvo proxy (18092) as soon as it passes health,
model-ID, and minimal chat-completion verification.

Also detaches cleanly after consecutive failures so gpu_autoscale never throttles
the healthy local/lab replicas while the cloud replica is offline or restarting.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

CONFIG_PATH = Path.home() / '.config/layerevo/inference_extra_replicas.json'
STATUS_PATH = Path('/home/tsinghua/LayerEvo/runs/cloud_auto_attach_status.json')
ENDPOINT = 'http://127.0.0.1:28093'
MODEL_ID = 'qwen3.5-4b'


def atomic_write_json(path: Path, payload: dict, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, mode)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def probe_health(opener, endpoint: str, timeout: float = 5.0) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(endpoint.rstrip('/') + '/health', method='GET')
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f'/health returned HTTP {resp.status}'
        return True, 'ok'
    except Exception as exc:
        return False, f'/health failed: {exc}'


def probe_ready_full(opener, endpoint: str, model: str = MODEL_ID) -> tuple[bool, str]:
    ok, msg = probe_health(opener, endpoint)
    if not ok:
        return False, msg
    try:
        req = urllib.request.Request(endpoint.rstrip('/') + '/v1/models', method='GET')
        with opener.open(req, timeout=8) as resp:
            data = json.load(resp)
        ids = [row.get('id') for row in data.get('data', []) if isinstance(row, dict)]
        if model not in ids:
            return False, f'expected model {model!r} not in {ids}'
    except Exception as exc:
        return False, f'/v1/models failed: {exc}'
    try:
        body = json.dumps({
            'model': model,
            'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
            'max_completion_tokens': 8,
            'temperature': 0.0,
            'chat_template_kwargs': {'enable_thinking': False},
        }).encode()
        req = urllib.request.Request(
            endpoint.rstrip('/') + '/v1/chat/completions',
            data=body,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'},
            method='POST',
        )
        with opener.open(req, timeout=30) as resp:
            out = json.load(resp)
        choices = out.get('choices') or []
        if not choices or not isinstance(choices[0].get('message'), dict):
            return False, 'smoke completion returned empty choices'
        return True, 'health + models + chat smoke passed'
    except Exception as exc:
        return False, f'chat smoke failed: {exc}'


def set_cloud_enabled(config_path: Path, enabled: bool, reason: str, endpoint: str,
                      ssh_alias: str, host_ip: str, weight: int) -> None:
    if config_path.exists():
        cfg = json.loads(config_path.read_text(encoding='utf-8'))
    else:
        cfg = {'replicas': []}
    replicas = cfg.get('replicas') or []
    found = None
    for row in replicas:
        if row.get('endpoint', '').rstrip('/') == endpoint.rstrip('/'):
            found = row
            break
    if found is None:
        found = {
            'endpoint': endpoint.rstrip('/'),
            'models': {'qwen35-raw': MODEL_ID},
            'ssh': ssh_alias,
            'host': host_ip,
            'service': 'vllm-qwen',
            'tunnel_unit': 'layerevo-cloud-tunnel.service',
            'weight': weight,
        }
        replicas.append(found)
    else:
        found['models'] = {'qwen35-raw': MODEL_ID}
        found['ssh'] = ssh_alias
        found['host'] = host_ip
        if not enabled:
            found['weight'] = weight
        else:
            found.setdefault('weight', weight)
    cfg['replicas'] = replicas
    cfg['enabled'] = bool(enabled)
    cfg['updated_at'] = time.time()
    cfg['reason'] = reason
    atomic_write_json(config_path, cfg, mode=0o600)


def run(config_path: Path, status_path: Path, endpoint: str, ssh_alias: str, host_ip: str,
        weight: int, poll_offline: int, poll_online: int, fail_threshold: int) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    attached = bool(config_path.exists() and json.loads(config_path.read_text()).get('enabled'))
    consecutive_failures = 0
    attempts = 0

    while True:
        attempts += 1
        now_str = time.strftime('%Y-%m-%d %H:%M:%S')
        if not attached:
            ok, detail = probe_ready_full(opener, endpoint)
            if ok:
                set_cloud_enabled(
                    config_path, True,
                    'Auto-attached cloud RTX 4090 after passing health + model + chat smoke verification',
                    endpoint, ssh_alias, host_ip, weight,
                )
                attached = True
                consecutive_failures = 0
                print(f'[{now_str}] ATTACHED {endpoint} ({ssh_alias}/{host_ip}, weight={weight}): {detail}', flush=True)
            else:
                if attempts == 1 or attempts % 20 == 0:
                    print(f'[{now_str}] Waiting for {endpoint} (attempt #{attempts}): {detail}', flush=True)
        else:
            ok, detail = probe_health(opener, endpoint)
            if ok:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                print(f'[{now_str}] Cloud health miss {consecutive_failures}/{fail_threshold}: {detail}', flush=True)
                if consecutive_failures >= fail_threshold:
                    set_cloud_enabled(
                        config_path, False,
                        f'Auto-detached cloud RTX 4090 after {consecutive_failures} consecutive health failures: {detail}',
                        endpoint, ssh_alias, host_ip, weight,
                    )
                    attached = False
                    print(f'[{now_str}] DETACHED {endpoint} to avoid throttling local/lab GPUs; will keep retrying.', flush=True)

        atomic_write_json(status_path, {
            'time': time.time(),
            'endpoint': endpoint,
            'ssh': ssh_alias,
            'host': host_ip,
            'attached': attached,
            'attempts': attempts,
            'consecutive_failures': consecutive_failures,
            'last_probe_ok': ok,
            'last_detail': detail,
        }, mode=0o644)
        time.sleep(poll_online if attached else poll_offline)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--status', type=Path, default=STATUS_PATH)
    parser.add_argument('--endpoint', default=ENDPOINT)
    parser.add_argument('--ssh', default='layerevo-cloud')
    parser.add_argument('--host', default='36.103.234.60')
    parser.add_argument('--weight', type=int, default=2)
    parser.add_argument('--poll-offline', type=int, default=15)
    parser.add_argument('--poll-online', type=int, default=30)
    parser.add_argument('--fail-threshold', type=int, default=3)
    args = parser.parse_args()
    lock_path = args.status.with_suffix('.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.config, args.status, args.endpoint, args.ssh, args.host,
            args.weight, args.poll_offline, args.poll_online, args.fail_threshold)


if __name__ == '__main__':
    main()

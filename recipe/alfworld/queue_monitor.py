"""Bounded background health checks and conservative recovery for the L1 queue."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

from recipe.alfworld.l1_versions import canonical

UNITS = {'v2': 'layerevo-alfworld-skillopt-v2.service',
    'v1': 'layerevo-alfworld-l1-online-v1.service', 'v3': 'layerevo-alfworld-l1-v3.service',
    'v1.1': 'layerevo-alfworld-l1-v11.service',
    'v1.4': 'layerevo-alfworld-l1-v14.service',
    'v1.5': 'layerevo-alfworld-l1-v15.service',
    'v1.6': 'layerevo-alfworld-l1-v16.service',
    'v1.7': 'layerevo-alfworld-l1-v17.service',
    'v1.7.1': 'layerevo-alfworld-l1-v171.service',
    'v1.8': 'layerevo-alfworld-l1-v18.service',
    'v1.9': 'layerevo-alfworld-l1-v19.service',
    'v1.9.1': 'layerevo-alfworld-l1-v191.service',
    'v1.9.2': 'layerevo-alfworld-l1-v192.service',
    'v1.9.3': 'layerevo-alfworld-l1-v193.service',
    'v1.2': 'layerevo-alfworld-l1-v4.service', 'v0.1': 'layerevo-alfworld-l1-v5.service',
    'v1.3': 'layerevo-alfworld-l1-v6.service'}


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def command(args):
    return subprocess.run(args, capture_output=True, text=True, timeout=30)


def health(port):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/v1/models', timeout=5) as response:
            return bool(json.load(response).get('data'))
    except Exception:
        return False


def phase_path(root, status):
    stage = status.get('stage')
    if stage in {'initial_validation', 'final_test'}:
        return root / stage
    if stage not in {'train_roll', 'test', 'validation'} or not status.get('epoch'):
        return None
    folder = root / 'L1' / f'epoch{status["epoch"]:02d}'
    if stage in {'train_roll', 'validation'} and status.get('task_index'):
        folder /= f'task{status["task_index"]:02d}'
    return folder / {'train_roll': 'train', 'test': 'test', 'validation': 'validation'}[stage]


def phase_error(phase):
    summary = read(phase / 'summary.json') if phase else {}
    return bool(summary.get('errors')) and summary.get('state') == 'complete_with_infrastructure_errors'


def archive_failed_phase(root, phase, now):
    relative = phase.resolve().relative_to(root.resolve())
    if phase.name not in {'train', 'test', 'validation', 'initial_validation', 'final_test'} or not phase_error(phase):
        raise ValueError('Only a whole completed phase with infrastructure errors may be archived')
    target = root / 'recovery_archive' / str(int(now)) / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError('Recovery archive already exists')
    shutil.move(str(phase), target)
    return target


def latest_progress(root, status):
    phase = phase_path(root, status)
    folder = phase if phase else root / 'L1' / f'epoch{status.get("epoch", 0):02d}'
    times = [p.stat().st_mtime for p in folder.rglob('*.json')
             if '_retry' not in p.name and '.invalid.' not in p.name
             and p.name not in {'status.json', 'input.json', 'arm_protocol.json', 'action_audit.json',
                                'sampling_schedule.json', 'source_records.json'}]
    return max(times, default=folder.stat().st_mtime if folder.exists() else root.stat().st_mtime)


def run(queue_path):
    now = time.time()
    queue = read(queue_path)
    report_path = queue_path.parent / 'alfworld_queue_monitor.json'
    previous = read(report_path)
    history = list(previous.get('recovery_history', []))
    recovery_counts = dict(previous.get('phase_recovery_counts', {}))
    report = {'time': now, 'state': 'healthy', 'alerts': [], 'recovery_history': history,
              'phase_recovery_counts': recovery_counts}
    paused = [canonical(v) for v in queue.get('monitor_order', queue.get('order', []))
              if read(Path(queue['experiments'][v]) / 'paused.json').get('paused')]
    report['paused_versions'] = paused
    pending = [(canonical(v), Path(queue['experiments'][v])) for v in queue.get('monitor_order', queue.get('order', [])) if canonical(v) in UNITS
               and canonical(v) not in paused
               and read(Path(queue['experiments'][v]) / 'summary.json').get('state') != 'complete']
    if not pending:
        report['state'] = 'paused' if paused else 'queue_complete'
        write(report_path, report)
        return report
    version, root = pending[0]
    status = read(root / 'status.json')
    report.update({'current_version': version, 'current_root': str(root), 'experiment_status': status})
    report['health'] = {str(port): health(port) for port in (18090, 18091, 18092)}
    from recipe.math_evolution.dual_proxy import load_extra_replicas
    if 'http://127.0.0.1:18093' in load_extra_replicas(queue.get('replica_config')):
        report['optional_gpu_health'] = {'18093': health(18093)}
        if not report['optional_gpu_health']['18093']:
            report['alerts'].append('Optional cloud GPU endpoint unavailable; primary GPU fallback remains enabled')
            tunnel = 'layerevo-cloud-tunnel.service'
            if command(['systemctl', '--user', 'is-active', tunnel]).stdout.strip() in {'inactive', 'failed'}:
                command(['systemctl', '--user', 'start', tunnel])
            prefix = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'layerevo-cloud', 'sudo', 'systemctl']
            if command(prefix + ['is-active', 'vllm-qwen']).stdout.strip() in {'inactive', 'failed'}:
                command(prefix + ['start', 'vllm-qwen'])
    inference_units = [(18090, 'layerevo-math256-model-local.service'),
                       (18091, 'layerevo-math256-tunnel.service'),
                       (18092, 'layerevo-math256-proxy.service')]
    if queue.get('proxy_port'):
        port = int(queue['proxy_port'])
        report['health'][str(port)] = health(port)
        inference_units.append((port, queue['proxy_unit']))
    for port, unit in inference_units:
        if report['health'][str(port)]:
            continue
        report['alerts'].append(f'Inference endpoint {port} unavailable')
        active = command(['systemctl', '--user', 'is-active', unit]).stdout.strip()
        if active in {'inactive', 'failed'}:
            result = command(['systemctl', '--user', 'start', unit])
            history.append({'time': now, 'action': 'start_inactive_inference_unit', 'unit': unit,
                            'returncode': result.returncode})
    remote = command(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'tsinghua@219.223.185.205',
        'python3 -c \'import json,shutil; print(json.dumps({"free_bytes":shutil.disk_usage("/home/tsinghua/LayerEvo/runs").free}))\''])
    report['local_free_gib'] = round(shutil.disk_usage(root).free / 1024**3, 2)
    if remote.returncode:
        report['alerts'].append('Remote SSH or disk check failed: ' + remote.stderr[-300:])
    else:
        report['remote_free_gib'] = round(json.loads(remote.stdout)['free_bytes'] / 1024**3, 2)
        if not report['health']['18091']:
            remote_unit = 'layerevo-math256-model-remote.service'
            prefix = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'tsinghua@219.223.185.205']
            state = command(prefix + ['systemctl', '--user', 'is-active', remote_unit]).stdout.strip()
            if state in {'inactive', 'failed'}:
                started = command(prefix + ['systemctl', '--user', 'start', remote_unit])
                history.append({'time': now, 'action': 'start_inactive_remote_inference',
                                'unit': remote_unit, 'returncode': started.returncode})
    if min(report['local_free_gib'], report.get('remote_free_gib', 999)) < 16:
        report['alerts'].append('Disk below 16 GiB; requested existing bounded storage maintenance')
        command(['systemctl', '--user', 'start', '--no-block', 'layerevo-experiment-storage.service'])
    unit = UNITS[version]
    phase = phase_path(root, status)
    if phase_error(phase) and all(report['health'].values()):
        key = str(phase)
        if recovery_counts.get(key, 0) < 2:
            stopped = command(['systemctl', '--user', 'stop', unit])
            if stopped.returncode:
                raise RuntimeError('Could not stop controller safely before archiving failed phase')
            target = archive_failed_phase(root, phase, now)
            recovery_counts[key] = recovery_counts.get(key, 0) + 1
            started = command(['systemctl', '--user', 'start', unit])
            history.append({'time': now, 'action': 'replay_whole_infrastructure_failed_phase',
                            'phase': key, 'archive': str(target), 'returncode': started.returncode})
        else:
            report['alerts'].append('Whole-phase infrastructure replay limit reached; inspection required')
    active = command(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '-p', 'NRestarts']).stdout
    report['controller'] = dict(line.split('=', 1) for line in active.splitlines() if '=' in line)
    if report['controller'].get('ActiveState') in {'inactive', 'failed'}:
        result = command(['systemctl', '--user', 'start', unit])
        history.append({'time': now, 'action': 'resume_inactive_experiment', 'unit': unit,
                        'returncode': result.returncode})
    if not status.get('state', '').startswith('waiting'):
        age = now - latest_progress(root, status)
        report['seconds_without_artifact_progress'] = round(age)
        if age > 5400:
            report['alerts'].append('No trajectory or valid evolution artifact progress for over 90 minutes')
    if int(report['controller'].get('NRestarts', '0')) >= 3:
        report['alerts'].append('Controller repeatedly restarted; inspect bounded log tail')
        log = root / 'supervisor.log'
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 6000))
                report['recent_log_tail'] = stream.read().decode(errors='replace')[-4000:]
    report['recovery_history'] = history[-20:]
    report['state'] = 'attention_required' if report['alerts'] else 'healthy'
    write(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', type=Path, required=True)
    args = parser.parse_args()
    queue = args.queue.resolve()
    try:
        report = run(queue)
    except Exception as error:
        path = queue.parent / 'alfworld_queue_monitor.json'
        report = read(path)
        report.update({'time': time.time(), 'state': 'monitor_error', 'alerts': [str(error)]})
        write(path, report)
        raise
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()

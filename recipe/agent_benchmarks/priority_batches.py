import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from recipe.agent_benchmarks.run_suite import read, write


def complete(job):
    path = Path(job['summary'])
    return path.exists() and read(path).get('state') == 'complete'


def active(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip() in {'active', 'activating', 'reloading'}


def control(action, unit):
    subprocess.run(['systemctl', '--user', action, unit], check=True)


def install_gates(root, jobs, units=None, marker='secondary_released.json'):
    units = units or Path.home()/'.config/systemd/user'
    for job in jobs:
        folder = units/(job['unit']+'.d'); folder.mkdir(parents=True, exist_ok=True)
        (folder/'zzz-priority-batch.conf').write_text(
            '[Unit]\nConditionPathExists='+str((root/marker).resolve())+'\n')


def deferred_jobs(root, config):
    jobs = config.get('deferred', [])
    if not jobs:
        return [], []
    path = root/'deferred_state.json'
    watchers = config.get('completion_watch', []) + jobs
    completed = {job['unit'] for job in watchers if complete(job)}
    state = read(path) if path.exists() else {
        'seen_completed': sorted(completed), 'released': [], 'credits': 0}
    fresh = completed - set(state['seen_completed'])
    state['seen_completed'] = sorted(set(state['seen_completed']) | completed)
    state['credits'] += len(fresh)
    for job in jobs:
        if complete(job) or job['unit'] in state['released']:
            continue
        if not state['credits']:
            break
        state['released'].append(job['unit'])
        state['credits'] -= 1
    write(path, state)
    released, waiting = [], []
    for job in jobs:
        if job['unit'] in state['released']:
            marker = root/'deferred_releases'/(job['unit']+'.json')
            if not marker.exists():
                write(marker, {'state': 'complete', 'purpose': 'resume authorization after capacity release',
                    'completed_jobs': state['seen_completed'], 'time': time.time()})
            released.append(job)
        elif not complete(job):
            waiting.append(job)
            if active(job['unit']): control('stop', job['unit'])
    return released, waiting


def tick(root, config):
    released, deferred = deferred_jobs(root, config)
    concurrent = [job for job in config.get('concurrent', []) + released if not complete(job)]
    for job in concurrent:
        if not active(job['unit']): control('start', job['unit'])
    pending = [job for job in config['primary'] if not complete(job)]
    if pending:
        for job in config.get('next', []) + config['secondary']:
            if active(job['unit']): control('stop', job['unit'])
        for job in pending:
            if not active(job['unit']): control('start', job['unit'])
        state = {'state': 'running', 'batch': 'v2.1 + v2.2',
            'pending_primary': [job['unit'] for job in pending],
            'queued_next': [job['unit'] for job in config.get('next', []) if not complete(job)],
            'secondary': 'paused; completed checkpoints retained', 'time': time.time()}
    else:
        if not (root/'primary_completed.json').exists():
            write(root/'primary_completed.json', {'state': 'complete',
                'reason': 'Both priority experiments completed all benchmark epochs', 'time': time.time()})
        next_jobs = [job for job in config.get('next', []) if not complete(job)]
        if next_jobs:
            for job in config['secondary']:
                if active(job['unit']): control('stop', job['unit'])
            for job in next_jobs:
                if not active(job['unit']): control('start', job['unit'])
            state = {'state': 'running', 'batch': config.get('next_batch', 'next experiments'),
                'pending_next': [job['unit'] for job in next_jobs],
                'pending_concurrent': [job['unit'] for job in concurrent],
                'paused_deferred': [job['unit'] for job in deferred],
                'secondary': 'paused; completed checkpoints retained', 'time': time.time()}
            write(root/'status.json', state)
            return state
        if not (root/'secondary_released.json').exists():
            write(root/'secondary_released.json', {'state': 'complete',
                'reason': 'Both priority experiments completed all benchmark epochs', 'time': time.time()})
        pending = [job for job in config['secondary'] if not complete(job)]
        for job in pending:
            if not active(job['unit']): control('start', job['unit'])
        state = {'state': 'running' if pending or concurrent or deferred else 'complete', 'batch': 'remaining experiments',
            'pending_secondary': [job['unit'] for job in pending], 'time': time.time()}
        if not pending and not concurrent and not deferred: write(root/'summary.json', state)
    state['pending_concurrent'] = [job['unit'] for job in concurrent]
    state['paused_deferred'] = [job['unit'] for job in deferred]
    write(root/'status.json', state)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'queue.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(root/'configuration.json')
    install_gates(root, config['secondary'])
    install_gates(root, config.get('next', []), marker='primary_completed.json')
    for job in config.get('deferred', []):
        install_gates(root, [job], marker='deferred_releases/'+job['unit']+'.json')
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    previous = None
    while True:
        state = tick(root, config)
        if state['batch'] != previous:
            print(state, flush=True); previous = state['batch']
        if state['state'] == 'complete': return
        time.sleep(30)


if __name__ == '__main__':
    main()

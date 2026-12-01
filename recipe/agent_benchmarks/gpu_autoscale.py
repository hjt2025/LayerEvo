import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time
import urllib.request

from recipe.agent_benchmarks.run_suite import read, write

HOSTS = [('local', None, 18090), ('lab', 'tsinghua@219.223.185.205', 18091),
         ('cloud', 'layerevo-cloud', 28093)]
CONFIG = Path.home()/'.config/layerevo'


def monitored_hosts():
    path = CONFIG/'inference_extra_replicas.json'
    if path.exists() and not read(path).get('enabled'):
        return [host for host in HOSTS if host[0] != 'cloud']
    return HOSTS


def fetch(port, path):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=5) as response:
        return response.read().decode()


def metric(text, name, label=None):
    return sum(float(line.rsplit(' ', 1)[1]) for line in text.splitlines()
        if (line.startswith(name+'{') or line.startswith(name+' ')) and (label is None or label in line))


def sample(host):
    name, ssh, port = host
    row = {'host': name, 'healthy': False}
    try:
        text = fetch(port, '/metrics')
        row.update(healthy=True, running=metric(text, 'vllm:num_requests_running'),
            waiting=metric(text, 'vllm:num_requests_waiting'),
            cache=max(metric(text, 'vllm:kv_cache_usage_perc'), metric(text, 'vllm:gpu_cache_usage_perc')),
            preemptions=metric(text, 'vllm:num_preemptions_total'),
            errors=metric(text, 'vllm:request_success_total', 'finished_reason="error"'),
            generated_tokens=metric(text, 'vllm:generation_tokens_total'))
    except (OSError, ValueError):
        return row
    try:
        argv = ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits']
        if ssh:
            argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', ssh, shlex.join(argv)]
        values = subprocess.check_output(argv, text=True, timeout=8, stderr=subprocess.DEVNULL).strip().splitlines()[0]
        util, used, total = [float(v.strip()) for v in values.split(',')]
        row.update(gpu_util=util, memory_used_mib=used, memory_total_mib=total)
    except (OSError, ValueError, subprocess.SubprocessError):
        row['gpu_util'] = None
    return row


def decide(hosts, admission, previous, policy, current_limit):
    healthy = [h for h in hosts if h['healthy']]
    cache = max((h['cache'] for h in healthy), default=0)
    queued = sum(h['waiting'] for h in healthy)
    running = sum(h['running'] for h in healthy)
    previous = {h['host']: h for h in previous}
    host_preemptions = {
        h['host']: max(0, h['preemptions']-previous.get(h['host'], {}).get('preemptions', h['preemptions']))
        for h in healthy
    }
    preemptions = sum(host_preemptions.values())
    preempting_hosts = [name for name, count in host_preemptions.items() if count > 0]
    errors = sum(max(0, h['errors']-previous.get(h['host'], {}).get('errors', h['errors'])) for h in healthy)
    errors += admission.get('errors_since_last_sample', 0)
    util = [h['gpu_util'] for h in healthy if h.get('gpu_util') is not None]
    # A decoder can report 100% GPU activity with a small, inefficient batch.
    underused = bool(util) and (sum(util)/len(util) < 90 or running < 24)
    result = dict(policy); target = current_limit; reason = 'hold'
    imbalanced = cache >= .9 and sum(h['cache'] < .6 for h in healthy) >= 2 and not preemptions and not errors
    single_hot_preemption = (preemptions > 0 and len(preempting_hosts) == 1
                             and sum(h['cache'] < .65 and host_preemptions[h['host']] == 0 for h in healthy) >= 2
                             and not errors)
    shared_pressure = cache >= .9 and not imbalanced and not single_hot_preemption
    if len(healthy) < len(hosts):
        target = min(current_limit, max(8, len(healthy)*8)); reason = 'replica unavailable'
    elif imbalanced:
        target = min(64, current_limit+4) if admission.get('waiting', 0) else current_limit
        reason = 'rebalance hot replica; use spare cards'
    elif single_hot_preemption:
        reason = 'single-replica preemption; rebalance hot replica'
    elif shared_pressure or preemptions or errors or (queued > 6 and cache > .80):
        target = max(8, int(current_limit*.8)); reason = 'KV pressure, preemption or errors'
        for key, minimum in [('reflection', 2), ('officeqa', 4), ('spreadsheetbench', 8)]:
            result[key] = max(minimum, int(result[key]*.8))
    elif cache < .75 and not queued and (admission.get('waiting', 0) or (underused and running > 1)):
        target = min(64, current_limit+4); reason = 'available capacity'
        for key, step, maximum in [('reflection', 2, 16), ('officeqa', 2, 32), ('spreadsheetbench', 4, 48)]:
            result[key] = min(maximum, result[key]+step)
    elif (healthy and min(h['cache'] for h in healthy) < .72 and cache < .88
          and not queued and admission.get('waiting', 0) > 0):
        target = min(64, current_limit+3); reason = 'spare replica headroom'
        for key, step, maximum in [('reflection', 1, 16), ('officeqa', 2, 32), ('spreadsheetbench', 4, 48)]:
            result[key] = min(maximum, result[key]+step)
    return target, result, reason, {'max_kv_usage': cache, 'shared_pressure': shared_pressure, 'queued': queued,
        'preemptions_since_last_sample': preemptions, 'errors_since_last_sample': errors,
        'mean_gpu_util': sum(util)/len(util) if util else None}


def balance_cloud(hosts, previous=None):
    path = CONFIG/'inference_extra_replicas.json'
    if not path.exists(): return
    rows = {h['host']: h for h in hosts if h['healthy']}
    if len(rows) != 3: return
    prev = {h['host']: h for h in (previous or [])}
    cloud = rows['cloud']; others = [rows['local'], rows['lab']]
    cloud_preemptions = max(0, cloud.get('preemptions', 0) - prev.get('cloud', {}).get('preemptions', cloud.get('preemptions', 0)))
    other_preemptions = max(
        (max(0, h.get('preemptions', 0) - prev.get(h['host'], {}).get('preemptions', h.get('preemptions', 0))) for h in others),
        default=0,
    )
    overloaded = (cloud['cache'] > .78 and max(h['cache'] for h in others) < .68
                  or cloud['waiting'] > 2 and not any(h['waiting'] for h in others)
                  or cloud_preemptions > 0 and other_preemptions == 0)
    config = read(path)
    for replica in config.get('replicas', []):
        if replica.get('ssh') != 'layerevo-cloud': continue
        current_weight = int(replica.get('weight', 1))
        others_busy = all((h.get('gpu_util') or 0) > 90 for h in others)
        cloud_util = cloud.get('gpu_util')
        cache_gap = min(h['cache'] for h in others) - cloud['cache']
        if overloaded:
            target = max(1, current_weight - 1)
        elif (cloud_preemptions == 0 and cloud['cache'] < .50 and cloud_util is not None
              and cloud_util < 65 and others_busy and min(h['cache'] for h in others) >= .75):
            target = min(3, current_weight + 1)
        elif cloud_preemptions == 0 and cloud['cache'] < .68 and cache_gap >= .18:
            target = min(2, max(2, current_weight))
        else:
            target = current_weight
        if target != current_weight:
            replica['weight'] = target
            write(path, config)


def run(root, long_admission, interval=30):
    initial = {'reflection': 8, 'officeqa': 16, 'spreadsheetbench': 32, 'long_reflection': 2}
    policy_path = CONFIG/'concurrency.json'; admission_path = CONFIG/'inference_admission.json'
    if not policy_path.exists(): write(policy_path, initial)
    if not admission_path.exists(): write(admission_path, {'limit': 24})
    previous = []; last_admission = {}; last_time = time.time()
    while True:
        started = time.time()
        with ThreadPoolExecutor(max_workers=3) as pool:
            hosts = list(pool.map(sample, monitored_hosts()))
        try:
            admission = json.loads(fetch(18092, '/layerevo/admission'))
        except (OSError, ValueError):
            admission = {}
        admission['errors_since_last_sample'] = max(0, admission.get('errors', 0)-last_admission.get('errors', admission.get('errors', 0)))
        admission['timeouts_since_last_sample'] = max(0, admission.get('timeouts', 0)-last_admission.get('timeouts', admission.get('timeouts', 0)))
        current = read(admission_path)['limit']; policy = {**initial, **read(policy_path)}
        target, updated, reason, stats = decide(hosts, admission, previous, policy, current)
        balance_cloud(hosts, previous)
        if target != current: write(admission_path, {'limit': target})
        if policy != updated: write(policy_path, updated)
        if long_admission.exists():
            long_limit = read(long_admission)['limit']
            new_long = (max(1, long_limit-1) if stats['shared_pressure'] or stats['preemptions_since_last_sample']
                        else min(3, long_limit+1) if stats['max_kv_usage'] < .65 else long_limit)
            if new_long != long_limit: write(long_admission, {'limit': new_long})
        elapsed = max(1, time.time()-last_time)
        old = {h['host']: h for h in previous}
        throughput = sum(max(0, h.get('generated_tokens', 0)-old.get(h['host'], {}).get('generated_tokens', h.get('generated_tokens', 0))) for h in hosts)/elapsed
        state = {'time': time.time(), 'request_limit': target, 'worker_limits': updated,
            'reason': reason, 'hosts': hosts, 'admission': admission, **stats,
            'generation_tokens_per_second': throughput if previous else None,
            'interval_seconds': interval, 'paid_api': bool(
                read(CONFIG/'siliconflow_supplement.json').get('enabled'))
                if (CONFIG/'siliconflow_supplement.json').exists() else False}
        write(root/'status.json', state)
        if target != current or updated != policy:
            trace = root/'decisions.jsonl'
            if trace.exists() and trace.stat().st_size > 4*1024**2:
                trace.replace(root/'decisions.previous.jsonl')
            with trace.open('a') as stream:
                stream.write(json.dumps(state)+'\n')
            print(json.dumps({'request_limit': target, 'worker_limits': updated, 'reason': reason,
                              'mean_gpu_util': stats['mean_gpu_util']}), flush=True)
        previous, last_admission, last_time = hosts, admission, time.time()
        time.sleep(max(1, interval-(time.time()-started)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--long-admission', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=30)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    run(args.output, args.long_admission, args.interval)


if __name__ == '__main__':
    main()

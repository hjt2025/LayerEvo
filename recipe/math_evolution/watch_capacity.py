import argparse
import fcntl
import json
from pathlib import Path
import re
import time
import urllib.request


class CapacityController:
    def __init__(self, max_workers=20, last_change=0):
        self.max_workers=max_workers
        self.last_change=last_change
        self.low_samples=0
        self.previous_preemptions=None

    def recommend(self, workers, values, now, probe_active=False):
        preemptions=values.get('num_preemptions_total')
        new_preemption=(preemptions is not None and self.previous_preemptions is not None
                        and preemptions>self.previous_preemptions)
        self.previous_preemptions=preemptions
        kv=values.get('kv_cache_usage_perc')
        running=values.get('num_requests_running')
        waiting=values.get('num_requests_waiting')
        if probe_active or any(v is None for v in (kv,running,waiting)):
            self.low_samples=0
            return workers,''
        if running+waiting>workers:
            # A previous reduction is draining requests. Another reduction cannot
            # free their memory; wait for it to take effect before changing again.
            self.low_samples=0
            return workers,''
        pressure=kv>=0.85 or waiting>0 or new_preemption
        if pressure:
            self.low_samples=0
            if workers>8 and now-self.last_change>=60:
                self.last_change=now
                return max(8,workers-4),'High cache pressure, queueing, or new preemptions; drain active requests'
            return workers,''
        target=min(self.max_workers,workers+4)
        healthy=(kv<=0.55 and waiting==0 and running>=workers-1
                 and not new_preemption and kv*target/workers<=0.7)
        self.low_samples=self.low_samples+1 if healthy else 0
        if workers<self.max_workers and self.low_samples>=3 and now-self.last_change>=180:
            self.last_change=now
            self.low_samples=0
            return target,'Cache stayed low for three checks; no queueing or preemptions; restore concurrency'
        return workers,''


def main(args):
    lock=(args.output/'capacity_guard.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initial=json.loads((args.output/'worker_control.json').read_text())
    controller=CapacityController(args.max_workers,last_change=float(initial.get('time',0)))
    while True:
        if (args.output/'comparison.json').exists():
            return
        try:
            state=json.loads((args.output/'supervisor_state.json').read_text())
            if state.get('state') in ('complete','cancelled','needs_attention'):
                return
            text=urllib.request.urlopen(args.api_base.rstrip('/')+'/metrics',timeout=10).read().decode()
            values={}
            for name in ('num_requests_running','num_requests_waiting','kv_cache_usage_perc',
                         'generation_tokens_total','num_preemptions_total'):
                match=re.search(r'^vllm:'+name+r'\{[^\n]*\} ([0-9.e+\-]+)$',text,re.M)
                values[name]=float(match[1]) if match else None
            control=args.output/'worker_control.json'
            config=json.loads(control.read_text())
            workers=int(config['workers'])
            event={'time':time.time(),'workers':workers,'metrics':values}
            probe_active=float(config.get('probe_until',0))>time.time()
            target,reason=controller.recommend(workers,values,time.time(),probe_active)
            if target!=workers:
                config.update(workers=target,time=time.time(),reason=reason,max_workers=args.max_workers)
                tmp=control.with_suffix('.tmp')
                tmp.write_text(json.dumps(config,indent=2));tmp.replace(control)
                event['reduced_to' if target<workers else 'increased_to']=target
                event['reason']=reason
                print(json.dumps(event),flush=True)
            with (args.output/'capacity_metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(event)+'\n')
        except (OSError,ValueError,KeyError,TypeError) as exc:
            print('Capacity monitor retry:',repr(exc),flush=True)
        time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--api-base',default='http://127.0.0.1:8000')
    parser.add_argument('--max-workers',type=int,default=20)
    main(parser.parse_args())

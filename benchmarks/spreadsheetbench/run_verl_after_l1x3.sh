#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
ROOT=${1:?experiment root required}
REMOTE=tsinghua@219.223.185.205
VERL_ENV=$HOME/.venvs/layerevo-verl
cd "$REPO"
exec 9>/tmp/layerevo-sb-verl-l1x3.lock
flock -n 9 || exit 4

state() {
    "$VERL_ENV/bin/python" - "$ROOT" "$1" <<'STATE'
from pathlib import Path
import sys
from recipe.verl.after_train import write_status
write_status(Path(sys.argv[1])/'pipeline_status.json',sys.argv[2])
STATE
}
cleanup() {
    result=$?
    systemctl --user stop --no-block layerevo-verl-ray-head.service 2>/dev/null || true
    ssh -o ConnectTimeout=10 "$REMOTE" 'systemctl --user stop --no-block layerevo-verl-ray-worker.service 2>/dev/null || true' || true
    if [[ "$result" -ne 0 ]]; then state failed || true; fi
    exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

if [[ -s "$ROOT/metrics.jsonl" ]]; then
    "$VERL_ENV/bin/python" - "$ROOT/train.yaml" <<'RESUME'
import sys,yaml
config=yaml.safe_load(open(sys.argv[1]))
if config['trainer'].get('resume_mode')!='resume_path':
    raise RuntimeError('Existing metrics require an explicit resume checkpoint')
RESUME
fi
state checking_gpu_release
for attempt in $(seq 1 60); do
    local_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    remote_pids=$(ssh "$REMOTE" 'nvidia-smi --query-compute-apps=pid --format=csv,noheader')
    if [[ -z "$local_pids" && -z "$remote_pids" ]]; then break; fi
    if [[ "$attempt" == 60 ]]; then echo 'GPUs are still occupied after previous evaluation' >&2; exit 5; fi
    sleep 2
done

state synchronizing
for directory in recipe/verl layerevo/rl/grpo benchmarks/spreadsheetbench/grpo; do
    rsync -az --exclude=__pycache__ "$REPO/$directory/" "$REMOTE:$REPO/$directory/"
done
rsync -az --exclude=checkpoints/ --exclude=rollouts/ --exclude=train_before_recovery.log \
    "$ROOT/" "$REMOTE:$ROOT/"

state starting_dual_ray
systemctl --user reset-failed layerevo-verl-ray-head.service 2>/dev/null || true
ssh "$REMOTE" 'systemctl --user reset-failed layerevo-verl-ray-worker.service 2>/dev/null || true'
sleep 1
systemd-run --user --unit=layerevo-verl-ray-head --property=WorkingDirectory="$REPO" \
    --property=TimeoutStopSec=20 --property="StandardOutput=append:$ROOT/ray_head.log" \
    --property="StandardError=append:$ROOT/ray_head.log" "$REPO/recipe/verl/ray_node.sh" head
sleep 5
ssh "$REMOTE" systemd-run --user --unit=layerevo-verl-ray-worker --property=WorkingDirectory="$REPO" \
    --property=TimeoutStopSec=20 --property="StandardOutput=append:$ROOT/ray_worker.log" \
    --property="StandardError=append:$ROOT/ray_worker.log" "$REPO/recipe/verl/ray_node.sh" worker
timeout 240 "$VERL_ENV/bin/python" - <<'RAY'
import time
import ray
ray.init(address='auto')
for attempt in range(90):
    nodes=[node for node in ray.nodes() if node['Alive'] and node['Resources'].get('GPU',0)>=1]
    if len(nodes)==2:
        print('Both training GPUs joined:',[node['NodeManagerAddress'] for node in nodes],flush=True)
        break
    time.sleep(2)
else:
    raise RuntimeError('Expected two live GPU nodes')
ray.shutdown()
RAY

state training
bash "$REPO/recipe/verl/run.sh" "$ROOT/train.yaml" > "$ROOT/train.log" 2>&1
# Ray may place TaskRunner and its file logger on either GPU node.
if ssh "$REMOTE" test -s "$ROOT/metrics.jsonl"; then
    rsync -az "$REMOTE:$ROOT/metrics.jsonl" "$ROOT/metrics.remote.jsonl"
    "$VERL_ENV/bin/python" - "$ROOT" <<'METRICS'
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
def last_step(path):
    step=0
    if path.exists():
        with path.open() as handle:
            for line in handle:
                if line.strip(): step=max(step,int(json.loads(line)['step']))
    return step
remote=root/'metrics.remote.jsonl'
local=root/'metrics.jsonl'
if last_step(remote)>last_step(local):
    local.write_bytes(remote.read_bytes())
METRICS
fi
"$VERL_ENV/bin/python" - "$ROOT" <<'CHECK'
import sys
from pathlib import Path
from recipe.verl.after_train import check_finished,write_status
root=Path(sys.argv[1])
check_finished(root,100,{'ActiveState':'inactive','Result':'success','ExecMainStatus':'0'})
write_status(root/'after_train_status.json','running_evaluation',completed_step=100)
CHECK
state evaluating
bash "$ROOT/run_final_evaluate.sh" "$ROOT" > "$ROOT/evaluation/auto_evaluate.log" 2>&1
"$VERL_ENV/bin/python" - "$ROOT" <<'COMPLETE'
import sys
from pathlib import Path
from recipe.verl.after_train import write_status
root=Path(sys.argv[1])
write_status(root/'after_train_status.json','complete',completed_step=100,
             evaluation_summary=str(root/'evaluation/summary.json'))
COMPLETE
state complete

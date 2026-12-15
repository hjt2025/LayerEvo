#!/usr/bin/env bash
# Run a task-injected GRPO job and export its adapter, resuming native checkpoints.
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
ROOT=${1:?job root required}
REMOTE=tsinghua@219.223.185.205
VENV=$HOME/.venvs/layerevo-verl
cd "$REPO"
"$REPO/.venv/bin/python" -m recipe.alfworld.priority_gate --job "$ROOT"
cleanup() {
 result=$?
 systemctl --user stop layerevo-mathrl-ray-head.service 2>/dev/null || true
 ssh -o ConnectTimeout=10 "$REMOTE" 'systemctl --user stop layerevo-mathrl-ray-worker.service 2>/dev/null || true' || true
 exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
systemctl --user stop layerevo-mathrl-ray-head.service 2>/dev/null || true
ssh "$REMOTE" 'systemctl --user stop layerevo-mathrl-ray-worker.service 2>/dev/null || true'
"$VENV/bin/python" -m recipe.verl.prepare --config "$ROOT/config.json" --output "$ROOT" > "$ROOT/prepare.log"
for folder in recipe/verl layerevo/rl/grpo; do
 rsync -az --exclude=__pycache__ "$REPO/$folder/" "$REMOTE:$REPO/$folder/"
done
# Keep the Qwen mRoPE jagged-layout repair identical on both training nodes.
rsync -azR .external/verl/verl/utils/tensordict_utils.py .external/verl/verl/workers/utils/padding.py "$REMOTE:$REPO/"
rsync -az "$REPO/recipe/math_evolution/grpo_adapter.py" "$REMOTE:$REPO/recipe/math_evolution/grpo_adapter.py"
ssh "$REMOTE" mkdir -p "$ROOT/checkpoints"
rsync -az --exclude=checkpoints/ --exclude=rollouts/ --exclude=final_export/ "$ROOT/" "$REMOTE:$ROOT/"
mkdir -p "$ROOT/checkpoints"
# Mirror both rank files so Ray can assign either rank to either physical GPU.
rsync -az --ignore-existing --exclude=latest_checkpointed_iteration.txt "$REMOTE:$ROOT/checkpoints/" "$ROOT/checkpoints/"
"$VENV/bin/python" -m recipe.verl.checkpoint_sync --root "$ROOT" --pin-config
rsync -az "$ROOT/checkpoints/" "$REMOTE:$ROOT/checkpoints/"
rsync -az "$ROOT/train.yaml" "$REMOTE:$ROOT/train.yaml"
envflags=(--setenv=RAY_HEAD_PORT=6392 --setenv=RAY_DASHBOARD_PORT=8267 --setenv=RAY_OBJECT_PORT=8431
 --setenv=RAY_NODE_PORT=8432 --setenv=RAY_WORKER_MIN=24400 --setenv=RAY_WORKER_MAX=24499)
systemctl --user reset-failed layerevo-mathrl-ray-head.service 2>/dev/null || true
systemd-run --user --unit=layerevo-mathrl-ray-head --property=TimeoutStopSec=20 \
 --property=WorkingDirectory="$REPO" --property="StandardOutput=append:$ROOT/ray_head.log" \
 --property="StandardError=append:$ROOT/ray_head.log" "${envflags[@]}" bash "$REPO/recipe/verl/ray_node.sh" head
sleep 5
ssh "$REMOTE" bash -s -- "$ROOT" <<'WORKER'
set -euo pipefail
ROOT=$1
systemctl --user reset-failed layerevo-mathrl-ray-worker.service 2>/dev/null || true
systemd-run --user --unit=layerevo-mathrl-ray-worker --property=TimeoutStopSec=20 \
 --property=WorkingDirectory=/home/tsinghua/LayerEvo --property="StandardOutput=append:$ROOT/ray_worker.log" \
 --property="StandardError=append:$ROOT/ray_worker.log" --setenv=RAY_HEAD_PORT=6392 \
 --setenv=RAY_DASHBOARD_PORT=8267 --setenv=RAY_OBJECT_PORT=8431 --setenv=RAY_NODE_PORT=8432 \
 --setenv=RAY_WORKER_MIN=24400 --setenv=RAY_WORKER_MAX=24499 \
 bash /home/tsinghua/LayerEvo/recipe/verl/ray_node.sh worker
WORKER
timeout 240 "$VENV/bin/python" - <<'READY'
import time,ray
ray.init(address='219.223.187.24:6392')
for _ in range(90):
 nodes=[n for n in ray.nodes() if n['Alive'] and n['Resources'].get('GPU',0)>=1]
 if len(nodes)==2:break
 time.sleep(2)
else:raise RuntimeError('Both GRPO GPU nodes must join')
print('Both GRPO GPU nodes joined',flush=True)
ray.shutdown()
READY
bash "$REPO/recipe/verl/run.sh" "$ROOT/train.yaml"
if ssh "$REMOTE" test -s "$ROOT/metrics.jsonl"; then
 rsync -az "$REMOTE:$ROOT/metrics.jsonl" "$ROOT/metrics.remote.jsonl"
fi
rsync -az --ignore-existing --exclude=latest_checkpointed_iteration.txt "$REMOTE:$ROOT/checkpoints/" "$ROOT/checkpoints/"
"$VENV/bin/python" -m recipe.verl.checkpoint_sync --root "$ROOT"
rsync -az "$ROOT/checkpoints/" "$REMOTE:$ROOT/checkpoints/"
"$VENV/bin/python" - "$ROOT" <<'EXPORT'
from pathlib import Path
import json,sys
from recipe.verl.after_train import completed_step,check_finished
from recipe.verl.export_adapter import export_adapter
root=Path(sys.argv[1]);remote=root/'metrics.remote.jsonl'
def last(path):
 step=0
 if path.exists():
  with path.open() as f:
   for line in f:
    if line.strip():step=max(step,int(json.loads(line)['step']))
 return step
if last(remote)>completed_step(root):(root/'metrics.jsonl').write_bytes(remote.read_bytes())
source=json.loads((root/'config.json').read_text())
expected=source.get('stop_after_step',source.get('total_training_steps',128))
check_finished(root,expected,{'ActiveState':'inactive','Result':'success','ExecMainStatus':'0'})
try:
 export_adapter(root/f'checkpoints/global_step_{expected}/actor',
                root/f'boundary_export_{expected}' if source.get('stop_after_step') else root/'final_export',
                source['base_model'],exclude_modules='.*visual.*')
except RuntimeError as error:
 if 'All LoRA B weights are zero' not in str(error) or source.get('initial_adapter'):
  raise
 # A flat-reward GRPO group can legitimately yield no effective update.
 (root/'no_update.json').write_text(json.dumps({'step':expected,'reason':'No effective LoRA update; all B tensors remain zero'})+'\n')
EXPORT
# Agent-loop and driver actors may land on either machine.
for audit_dir in rollouts segment_updates; do
 if ssh "$REMOTE" test -d "$ROOT/$audit_dir"; then
  mkdir -p "$ROOT/$audit_dir"
  rsync -az "$REMOTE:$ROOT/$audit_dir/" "$ROOT/$audit_dir/"
 fi
done

#!/usr/bin/env bash
# Dual-node LayerEvo v5 GRPO launcher (VERL V1 + vLLM + FlashAttention 2).
# Calls recipe.verl.v5_prepare (never v4 prepare), syncs checkpoints, runs training, and exports LoRA.
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
ROOT=${1:?Usage: run_v5_dual_job.sh /abs/path/to/verl_job_dir}
REMOTE=${LAYEREVO_VERL_REMOTE:?Set LAYEREVO_VERL_REMOTE (e.g. user@worker-host) for dual-node mode}
RAY_HEAD_ADDR=${LAYEREVO_RAY_ADDRESS:?Set LAYEREVO_RAY_ADDRESS (e.g. head-ip:6392) for dual-node mode}
VENV=${VERL_ENV:-$HOME/.venvs/layerevo-verl}
cd "$REPO"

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

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$REPO/.external/verl" ]]; then
    export PYTHONPATH="$REPO:$REPO/.external/verl${PYTHONPATH:+:$PYTHONPATH}"
fi

"$VENV/bin/python" -m recipe.verl.v5_prepare --config "$ROOT/config.json" --output "$ROOT" > "$ROOT/prepare.log"
for folder in recipe/verl recipe/agent_benchmarks recipe/spreadsheet_evolution layerevo/rl/grpo; do
    if [[ -d "$REPO/$folder" ]]; then
        rsync -az --exclude=__pycache__ "$REPO/$folder/" "$REMOTE:$REPO/$folder/"
    fi
done
rsync -azR .external/verl/verl/utils/tensordict_utils.py .external/verl/verl/workers/utils/padding.py "$REMOTE:$REPO/" 2>/dev/null || true
ssh "$REMOTE" mkdir -p "$ROOT/checkpoints"
rsync -az --exclude=checkpoints/ --exclude=rollouts/ --exclude=final_export/ "$ROOT/" "$REMOTE:$ROOT/"
mkdir -p "$ROOT/checkpoints"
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
ssh "$REMOTE" bash -s -- "$ROOT" "$REPO" <<'WORKER'
set -euo pipefail
ROOT=$1
REPO=$2
systemctl --user reset-failed layerevo-mathrl-ray-worker.service 2>/dev/null || true
systemd-run --user --unit=layerevo-mathrl-ray-worker --property=TimeoutStopSec=20 \
    --property=WorkingDirectory="$REPO" --property="StandardOutput=append:$ROOT/ray_worker.log" \
    --property="StandardError=append:$ROOT/ray_worker.log" --setenv=RAY_HEAD_PORT=6392 \
    --setenv=RAY_DASHBOARD_PORT=8267 --setenv=RAY_OBJECT_PORT=8431 --setenv=RAY_NODE_PORT=8432 \
    --setenv=RAY_WORKER_MIN=24400 --setenv=RAY_WORKER_MAX=24499 \
    bash "$REPO/recipe/verl/ray_node.sh" worker
WORKER

timeout 240 "$VENV/bin/python" - "$RAY_HEAD_ADDR" <<'READY'
import sys, time, ray
ray.init(address=sys.argv[1])
for _ in range(90):
    nodes = [n for n in ray.nodes() if n['Alive'] and n['Resources'].get('GPU', 0) >= 1]
    if len(nodes) == 2:
        break
    time.sleep(2)
else:
    raise RuntimeError('Both GRPO GPU nodes must join')
print('Both GRPO GPU nodes joined', flush=True)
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
import json
import sys
from recipe.verl.after_train import completed_step, check_finished
from recipe.verl.export_adapter import export_adapter

root = Path(sys.argv[1])
remote = root / 'metrics.remote.jsonl'
def last(path):
    step = 0
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    step = max(step, int(json.loads(line)['step']))
    return step
if last(remote) > completed_step(root):
    (root / 'metrics.jsonl').write_bytes(remote.read_bytes())
source = json.loads((root / 'config.json').read_text())
expected = source.get('stop_after_step', source.get('total_training_steps', 128))
check_finished(root, expected, {'ActiveState': 'inactive', 'Result': 'success', 'ExecMainStatus': '0'})
try:
    export_adapter(
        root / f'checkpoints/global_step_{expected}/actor',
        root / f'boundary_export_{expected}' if source.get('stop_after_step') else root / 'final_export',
        source['base_model'],
        exclude_modules=source.get('lora_exclude_modules', '.*visual.*'),
    )
except RuntimeError as error:
    if 'All LoRA B weights are zero' not in str(error) or source.get('initial_adapter'):
        raise
    (root / 'no_update.json').write_text(
        json.dumps({'step': expected, 'reason': 'No effective LoRA update; all B tensors remain zero'}) + '\n'
    )
EXPORT

for audit_dir in rollouts episode_updates; do
    if ssh "$REMOTE" test -d "$ROOT/$audit_dir"; then
        mkdir -p "$ROOT/$audit_dir"
        rsync -az "$REMOTE:$ROOT/$audit_dir/" "$ROOT/$audit_dir/"
    fi
done

#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
BASE=$REPO/.external/SpreadsheetBench
ROOT=$REPO/runs/spreadsheetbench_exp11b_l3x2_t09/vrf_evolution_comparison
SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
STRATEGY=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/epoch3/batch3/strategy.md
TAG=q-exp11b-l3x2-vrf-evolution-t09
TUNNEL_PID=
MOUNT_CHANGED=0
REMOTE_CHANGED=0
mkdir -p "$ROOT"
cd "$REPO"
exec 8>/tmp/layerevo-exp11b-vrf-evolution.lock
flock -n 8 || exit 4
echo 'waiting for the 712-problem evaluation to finish'
while systemctl --user is-active --quiet layerevo-exp11b-full-e1.service; do sleep 30; done
test -s "$REPO/runs/spreadsheetbench_exp11b_l3x2_t09/full_comparison/l3x1.json"

cleanup() {
  local status=$?
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
  if [ "$MOUNT_CHANGED" -eq 1 ]; then
    docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
    docker cp "$ROOT/api_config_before.json" layerevo-spreadsheetbench-api:/app/config.json || true
    docker restart layerevo-spreadsheetbench-api >/dev/null || true
  fi
  if [ "$REMOTE_CHANGED" -eq 1 ]; then
    ssh "$REMOTE" 'bash -s' <<'RESTORE' || true
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules locomo-l3=/home/tsinghua/LayerEvo/runs/locomo_1540_seed2026_grouped/l3_smoke/batch_adapter
RESTORE
  fi
  exit "$status"
}
trap cleanup EXIT
exec 9>/tmp/layerevo-sb-runner.lock
flock -n 9 || exit 4
if [ ! -f "$ROOT/api_config_before.json" ]; then
  docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
fi
"$REPO/.venv/bin/python" - "$ROOT/api_config_verified.json" "$BASE/data/spreadsheetbench_verified_400" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path': sys.argv[2]}) + '\n')
PY
MOUNT_CHANGED=1
docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
docker cp "$ROOT/api_config_verified.json" layerevo-spreadsheetbench-api:/app/config.json
docker restart layerevo-spreadsheetbench-api >/dev/null
flock -u 9
exec 9>&-
REMOTE_CHANGED=1
ssh "$REMOTE" 'bash -s' <<'SERVE'
set -euo pipefail
test -f /home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch2/adapter/training_manifest.json
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules exp11b-l3-e2=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch2/adapter
SERVE
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18008:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1 SPLITS
export MODEL=exp11b-l3-e2 BASE_URL=http://127.0.0.1:18008/v1 CONCURRENCY=8
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
if [ ! -s "$BASE/outputs/eval_react_exec_${TAG}.json" ]; then
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$TAG" --strategy-file "$STRATEGY" --temperature 0.9
fi
"$REPO/.venv/bin/python" - "$REPO" "$ROOT" "$TAG" <<'PY'
import json, sys
from pathlib import Path
repo, root = map(Path, sys.argv[1:3]); tag = sys.argv[3]
splits = json.loads((repo / 'runs/spreadsheetbench_deepseek_v3_verified/splits.json').read_text())
ids = set(map(str, splits['evolve']))
assert len(ids) == 200
scores = repo / '.external/SpreadsheetBench/outputs'
result = {'split_role': 'evolution', 'temperature': 0.9, 'concurrency': 8,
          'unusable_input_ids': ['250-20', '408-39'], 'scores': {}}
for name, source in [('L1_3_epochs', 'q-exp11b-l3-e1-evolve'),
                     ('L1_3_epochs_plus_L3_1_epoch', 'q-exp11b-l3-e2-evolve'),
                     ('L1_3_epochs_plus_L3_2_epochs', tag)]:
    rows = json.loads((scores / f'eval_react_exec_{source}.json').read_text())
    seen = {str(row['id']) for row in rows}
    assert seen <= ids and ids - seen <= {'250-20', '408-39'}
    passes = sum(int(row['hard_restriction']) for row in rows)
    result['scores'][name] = {'tasks': 200, 'hard_passes': passes,
                             'pass_rate': passes / 200, 'source_tag': source,
                             'missing_evaluation_ids': sorted(ids - seen)}
(root / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PY

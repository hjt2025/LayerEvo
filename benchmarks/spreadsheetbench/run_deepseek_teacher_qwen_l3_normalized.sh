#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized
if [ -f "$ROOT/ABANDONED" ]; then echo 'DeepSeek teacher experiment cancelled'; exit 0; fi
BASE=$REPO/.external/SpreadsheetBench
SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-deepseek-teacher-qwen-normalized.lock
flock -n 8 || exit 4
echo 'waiting for the original teacher experiment to finish'
while [ ! -s "$REPO/runs/spreadsheetbench_deepseek_teacher_qwen_l3/full_result.json" ] || systemctl --user is-active --quiet layerevo-deepseek-teacher-qwen-l3.service; do
 sleep 30
done
exec 9>/tmp/layerevo-sb-runner.lock
flock -n 9 || exit 4
flock -u 9
exec 9>&-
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
ssh "$REMOTE" 'mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized/data'
scp "$ROOT"/data/train_{6656,6144,5632,4096}.jsonl "$ROOT/data/manifest.json" \
 "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized/data/"
scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
REMOTE_CHANGED=1
ssh "$REMOTE" 'bash -s' <<'TRAIN'
set -euo pipefail
cd /home/tsinghua/LayerEvo
arm=runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
if [ ! -f "$arm/selected_length.txt" ]; then
 for length in 6656 6144 5632 4096; do
  if [ -f "$arm/adapter_${length}/training_manifest.json" ]; then
   echo "$length" > "$arm/selected_length.txt"
   break
  fi
  if [ -d "$arm/adapter_${length}" ]; then
   mv "$arm/adapter_${length}" "$arm/failed_adapter_${length}_$(date +%s)"
  fi
  if /home/tsinghua/.venvs/layerevo-train/bin/python -m benchmarks.spreadsheetbench.train_lora \
   --train "$arm/data/train_${length}.jsonl" --base-model .models/Qwen3.5-4B \
   --output "$arm/adapter_${length}" --max-length "$length" --epochs 1 --grad-accum 4 \
   > "$arm/train_${length}.log" 2>&1; then
   echo "$length" > "$arm/selected_length.txt"
   break
  fi
  grep -q 'CUDA out of memory' "$arm/train_${length}.log" || exit 1
 done
fi
test -s "$arm/selected_length.txt"
length=$(cat "$arm/selected_length.txt")
echo "DeepSeek success data trained from original Qwen base; window=$length"
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 8 \
 --lora-modules deepseek-teacher-qwen-l3-normalized=/home/tsinghua/LayerEvo/$arm/adapter_${length}
TRAIN
scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized/selected_length.txt" "$ROOT/"
length=$(cat "$ROOT/selected_length.txt")
scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized/adapter_${length}/training_manifest.json" "$ROOT/training_manifest.json"
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18011:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
if [ ! -f "$ROOT/api_config_before.json" ]; then
 docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
fi
export MODEL=deepseek-teacher-qwen-l3-normalized BASE_URL=http://127.0.0.1:18011/v1 CONCURRENCY=24
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
for suite in vrf full; do
 if [ "$suite" = vrf ]; then
  export DATASET=spreadsheetbench_verified_400 TEST_CASES=1
  export INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx'
  export SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
 else
  export DATASET=all_data_912_v0.1 TEST_CASES=3 INPUT_NAME='{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_answer.xlsx'
  export SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
 fi
 "$REPO/.venv/bin/python" - "$ROOT/api_config.json" "$BASE/data/$DATASET" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path': sys.argv[2]}) + '\n')
PY
 MOUNT_CHANGED=1
 docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
 docker cp "$ROOT/api_config.json" layerevo-spreadsheetbench-api:/app/config.json
 docker restart layerevo-spreadsheetbench-api >/dev/null
 tag=q-deepseek-teacher-qwen-l3-normalized-${suite}-t09
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 0.9
 fi
 "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$ROOT/${suite}_result.json" "$SPLITS" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
expected = set(map(str, json.loads(Path(sys.argv[3]).read_text())['evolve']))
assert len(rows) == len(expected) and {str(r['id']) for r in rows} == expected
hard = sum(int(r['hard_restriction']) for r in rows)
cases = sum(len(r['test_case_results']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
result = {'tasks': len(rows), 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'soft_passes': soft, 'cases': cases, 'soft_rate': soft / cases,
          'temperature': 0.9, 'concurrency': 24, 'training_initialization': 'original Qwen3.5-4B base model', 'teacher_model': 'DeepSeek-V4.1-Flash', 'l1_rules': False}
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PY
done
"$REPO/.venv/bin/python" "$REPO/runs/export_results.py"

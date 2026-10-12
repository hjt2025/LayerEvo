#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_l3_only_cumulative_t09
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-l3-only-cumulative.lock
flock -n 8 || exit 4
echo 'waiting for the normalized teacher experiment to finish'
while [ ! -s "$REPO/runs/spreadsheetbench_deepseek_teacher_qwen_l3_normalized/full_result.json" ] || \
 systemctl --user is-active --quiet layerevo-deepseek-teacher-qwen-normalized.service; do sleep 30; done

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
if [ ! -f "$ROOT/api_config_before.json" ]; then
 docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
fi
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18012:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
"$REPO/.venv/bin/python" - <<'PY'
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18012/v1', api_key='EMPTY')
assert 'qwen3.5-4b' in {m.id for m in c.models.list().data}
PY
export BASE_URL=http://127.0.0.1:18012/v1 CONCURRENCY=24
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5

mount_dataset() {
 exec 9>/tmp/layerevo-sb-runner.lock
 flock -n 9 || exit 4
 "$REPO/.venv/bin/python" - "$ROOT/api_config.json" "$BASE/data/$DATASET" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path': sys.argv[2]}) + '\n')
PY
 MOUNT_CHANGED=1
 docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
 docker cp "$ROOT/api_config.json" layerevo-spreadsheetbench-api:/app/config.json
 docker restart layerevo-spreadsheetbench-api >/dev/null
 flock -u 9
 exec 9>&-
}

run_suite() {
 local role=$1 model=$2 tag=$3
 export MODEL=$model
 if [ "$role" = full ]; then
  export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3 SPLITS=$FULL_SPLITS
 else
  export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1
  if [ "$role" = evolve ]; then export SPLITS=$EVOLVE_SPLITS; else export SPLITS=$TEST_SPLITS; fi
 fi
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  mount_dataset
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 0.9
 fi
}

train_stage() {
 local epoch=$1 arm=$ROOT/epoch$1
 ssh "$REMOTE" "mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_only_cumulative_t09/epoch${epoch}/merged"
 scp "$arm"/merged/train_{6656,6144,5632,4096}.jsonl "$arm/merged/manifest.json" \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_only_cumulative_t09/epoch${epoch}/merged/"
 scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$epoch" <<'TRAIN'
set -euo pipefail
epoch=$1
cd /home/tsinghua/LayerEvo
arm=runs/spreadsheetbench_l3_only_cumulative_t09/epoch${epoch}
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
   --train "$arm/merged/train_${length}.jsonl" --base-model .models/Qwen3.5-4B \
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
echo "L3 epoch $epoch trained fresh from base at $length tokens"
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 8 \
 --lora-modules l3only-cumulative-e${epoch}=/home/tsinghua/LayerEvo/$arm/adapter_${length}
TRAIN
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_only_cumulative_t09/epoch${epoch}/selected_length.txt" "$arm/"
 local length
 length=$(cat "$arm/selected_length.txt")
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_only_cumulative_t09/epoch${epoch}/adapter_${length}/training_manifest.json" "$arm/training_manifest.json"
 "$REPO/.venv/bin/python" - "$epoch" <<'PY'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18012/v1', api_key='EMPTY')
assert f'l3only-cumulative-e{sys.argv[1]}' in {m.id for m in c.models.list().data}
PY
}

for epoch in 1 2 3; do
 arm=$ROOT/epoch$epoch
 mkdir -p "$arm"
 if [ "$epoch" -eq 1 ]; then model=qwen3.5-4b; else model=l3only-cumulative-e$((epoch - 1)); fi
 tag=q-l3only-cumulative-e${epoch}-evolve
 echo "L3 epoch $epoch: rolling fresh evolution trajectories with $model"
 run_suite evolve "$model" "$tag"
 if [ ! -f "$arm/raw/manifest.json" ]; then
  "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.build_sft \
   --conversations "$BASE/inference/outputs/conv_multi_react_exec_${tag}.jsonl" \
   --evaluation "$BASE/outputs/eval_react_exec_${tag}.json" --splits "$EVOLVE_SPLITS" \
   --output-dir "$arm/raw" --allow-missing-unusable --supervise-successful-turns \
   --max-seq-length 6656 --reflection-model qwen3.5-4b --reflection-provider openai \
   --reflection-base-url "$BASE_URL" --temperature 0.9 --repair-workers 8 > "$arm/build.log" 2>&1
 fi
 if [ ! -f "$arm/normalized/manifest.json" ]; then
  "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.normalize_sft \
   --input "$arm/raw/verified.jsonl" --splits "$EVOLVE_SPLITS" \
   --output-dir "$arm/normalized" --source-model "$model" --allow-overlength \
   --skip-invalid-targets > "$arm/normalize.log" 2>&1
 fi
 inputs=()
 for previous in $(seq 1 "$epoch"); do inputs+=("$ROOT/epoch${previous}/normalized/verified.jsonl"); done
 "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.merge_sft \
  --inputs "${inputs[@]}" --splits "$EVOLVE_SPLITS" --output-dir "$arm/merged" > "$arm/merge.log" 2>&1
 train_stage "$epoch"
 for suite in vrf full; do
  tag=q-l3only-cumulative-e${epoch}-${suite}-t09
  echo "L3 epoch $epoch: evaluating $suite"
  run_suite "$suite" "l3only-cumulative-e${epoch}" "$tag"
  "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$arm/${suite}_result.json" <<'PY'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
expected = set(map(str, json.loads(Path(sys.argv[2]).read_text())['evolve']))
assert len(rows) == len(expected) and {str(r['id']) for r in rows} == expected
cases = sum(len(r['test_case_results']) for r in rows)
hard = sum(int(r['hard_restriction']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
result = {'tasks': len(rows), 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'soft_passes': soft, 'cases': cases, 'soft_rate': soft / cases,
          'temperature': 0.9, 'thinking': False, 'concurrency': 24,
          'training_initialization': 'original Qwen3.5-4B with fresh LoRA', 'l1_rules': False}
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PY
 done
 "$REPO/.venv/bin/python" "$REPO/runs/export_results.py"
done

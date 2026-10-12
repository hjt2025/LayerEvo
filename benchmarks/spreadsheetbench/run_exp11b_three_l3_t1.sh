#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-exp11b-l3x3.lock
flock -n 8 || exit 4
STRATEGY=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/epoch3/batch3/strategy.md
test -s "$STRATEGY"
echo 'queued: waiting for #11b L3 1/2 retests and cleanup'
while [ ! -s "$REPO/runs/spreadsheetbench_exp11b_l3_retest_t1/epoch2/full_result.json" ] || \
 systemctl --user is-active --quiet layerevo-exp11b-l3-retest-t1.service; do sleep 30; done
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


if [ ! -f "$ROOT/api_config_before.json" ]; then
 docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
fi
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18014:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18014/v1 CONCURRENCY=24 DISABLE_THINKING=1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5

serve_stage() {
 local stage=$1
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$stage" <<'SERVE'
set -euo pipefail
stage=$1
if [ "$stage" = 3 ]; then
 length=$(cat /home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch3/selected_length.txt)
 adapter=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch3/adapter_${length}
else
 adapter=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch${stage}/adapter
fi
test -s "$adapter/training_manifest.json"
test -s "$adapter/adapter_model.safetensors"
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 8 --lora-modules exp11b-l3-e${stage}="$adapter"
SERVE
 "$REPO/.venv/bin/python" - "$stage" <<'PYMODEL'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18014/v1', api_key='EMPTY')
assert f'exp11b-l3-e{sys.argv[1]}' in {m.id for m in c.models.list().data}
PYMODEL
}

train_stage() {
 local epoch=$1 arm=$ROOT/epoch$1
 ssh "$REMOTE" "mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch${epoch}/merged"
 scp "$arm"/merged/train_{7168,6656,6144,5632,4096}.jsonl "$arm/merged/manifest.json" \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch${epoch}/merged/"
 scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$epoch" <<'TRAIN'
set -euo pipefail
epoch=$1
cd /home/tsinghua/LayerEvo
arm=runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch${epoch}
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
if [ ! -f "$arm/selected_length.txt" ]; then
 for length in 7168 6656 6144 5632 4096; do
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
 --lora-modules exp11b-l3-e${epoch}=/home/tsinghua/LayerEvo/$arm/adapter_${length}
TRAIN
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch${epoch}/selected_length.txt" "$arm/"
 local length
 length=$(cat "$arm/selected_length.txt")
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch${epoch}/adapter_${length}/training_manifest.json" "$arm/training_manifest.json"
 "$REPO/.venv/bin/python" - "$epoch" <<'PY'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18014/v1', api_key='EMPTY')
assert f'exp11b-l3-e{sys.argv[1]}' in {m.id for m in c.models.list().data}
PY
}


prepare_third_stage() {
 local arm=$ROOT/epoch3
 mkdir -p "$arm"
 if [ -s "$arm/training_manifest.json" ]; then return; fi
 serve_stage 2
 export MODEL=exp11b-l3-e2 DATASET=spreadsheetbench_verified_400
 export INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
 export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1 SPLITS=$EVOLVE_SPLITS
 local tag=q-exp11b-l3-e3-evolve
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  mount_dataset
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --strategy-file "$STRATEGY" --temperature 0.9
 fi
 if [ ! -f "$arm/raw/manifest.json" ]; then
  "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.build_sft \
   --conversations "$BASE/inference/outputs/conv_multi_react_exec_${tag}.jsonl" \
   --evaluation "$BASE/outputs/eval_react_exec_${tag}.json" --splits "$EVOLVE_SPLITS" \
   --output-dir "$arm/raw" --allow-missing-unusable --supervise-successful-turns \
   --max-seq-length 7168 --reflection-model qwen3.5-4b --reflection-provider openai \
   --reflection-base-url "$BASE_URL" --temperature 0.9 --repair-workers 8 > "$arm/build.log" 2>&1
 fi
 for round in 1 2 3; do
  local input model
  if [ "$round" = 3 ]; then
   input=$arm/raw/verified.jsonl
   model=exp11b-l3-e2
  else
   input=$REPO/runs/spreadsheetbench_exp11b_l3x2_t09/epoch${round}/data/verified.jsonl
   if [ "$round" = 1 ]; then model=qwen3.5-4b; else model=exp11b-l3-e1; fi
  fi
  if [ ! -f "$ROOT/epoch${round}/normalized/manifest.json" ]; then
   "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.normalize_sft \
    --input "$input" --splits "$EVOLVE_SPLITS" --output-dir "$ROOT/epoch${round}/normalized" \
    --source-model "$model" --allow-overlength --skip-invalid-targets > "$ROOT/normalize${round}.log" 2>&1
  fi
 done
 "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.merge_sft \
  --inputs "$ROOT/epoch1/normalized/verified.jsonl" "$ROOT/epoch2/normalized/verified.jsonl" "$ROOT/epoch3/normalized/verified.jsonl" \
  --splits "$EVOLVE_SPLITS" --output-dir "$arm/merged" > "$arm/merge.log" 2>&1
 train_stage 3
}

prepare_third_stage

for stage in 3; do
 arm=$ROOT/epoch$stage
 mkdir -p "$arm"
 if [ -s "$arm/vrf_result.json" ] && [ -s "$arm/full_result.json" ]; then continue; fi
 serve_stage "$stage"

 export MODEL=exp11b-l3-e${stage}
 for suite in vrf full; do
  tag=q-exp11b-l3-e${stage}-${suite}-t1
  if [ "$suite" = full ]; then
   export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
   export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3 SPLITS=$FULL_SPLITS
  else
   export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
   export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1 SPLITS=$TEST_SPLITS
  fi
  if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
   mount_dataset
   echo "retesting #11b + $stage L3: $suite at temperature 1.0"
   "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --strategy-file "$STRATEGY" --temperature 1.0
  fi
  "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$arm/${suite}_result.json" "$stage" "$STRATEGY" <<'PYSCORE'
import json, sys, hashlib
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
expected = set(map(str, json.loads(Path(sys.argv[2]).read_text())['evolve']))
assert len(rows) == len(expected) and {str(r['id']) for r in rows} == expected
cases = sum(len(r['test_case_results']) for r in rows)
assert (len(rows), cases) in ((200, 200), (712, 2131))
hard = sum(int(r['hard_restriction']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
result = {'tasks': len(rows), 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'soft_passes': soft, 'cases': cases, 'soft_rate': soft / cases,
          'temperature': 1.0, 'thinking': False, 'concurrency': 24,
          'checkpoint': f'runs/spreadsheetbench_exp11b_l3x3_cumulative_t1/epoch{sys.argv[4]}',
          'training_initialization': 'original Qwen3.5-4B with fresh LoRA, cumulative deduplicated rounds 1/2/3',
          'l1_strategy': sys.argv[5], 'strategy_sha256': hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest(),
          'input_isolation': 'private copy of readonly pristine source', 'retrained': True}
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
 done
 "$REPO/.venv/bin/python" "$REPO/runs/export_results.py"
done
echo 'completed #11b + three L3 cumulative-data experiment at temperature 1.0'

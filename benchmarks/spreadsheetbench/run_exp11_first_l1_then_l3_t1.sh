#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_exp11_first_l1_then_l3_t1
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-exp11-first-l1-l3.lock
flock -n 8 || exit 4
SOURCE_STRATEGY=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v15_qwen35_rollface_l1/epoch1/batch3/strategy.md
STRATEGY=$ROOT/strategy.md
test -s "$SOURCE_STRATEGY"
if [ ! -s "$STRATEGY" ]; then cp "$SOURCE_STRATEGY" "$STRATEGY"; fi
echo 'queued: waiting for L3-only temperature 1.0 retest and cleanup'
while [ ! -s "$REPO/runs/spreadsheetbench_l3_only_retest_t1/epoch1/full_result.json" ] || \
 systemctl --user is-active --quiet layerevo-l3-only-retest-t1.service; do sleep 30; done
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
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18016:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18016/v1 CONCURRENCY=24 DISABLE_THINKING=1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5

train_stage() {
 local epoch=$1 arm=$ROOT/epoch$1
 ssh "$REMOTE" "mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/epoch${epoch}/merged"
 scp "$arm"/merged/train_{7168,6656,6144,5632,4096}.jsonl "$arm/merged/manifest.json" \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/epoch${epoch}/merged/"
 scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$epoch" <<'TRAIN'
set -euo pipefail
epoch=$1
cd /home/tsinghua/LayerEvo
arm=runs/spreadsheetbench_exp11_first_l1_then_l3_t1/epoch${epoch}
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
   --learning-rate 5e-5 --lora-dropout 0 --warmup-ratio 0.05 --lr-scheduler cosine \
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
 --lora-modules exp11-first-l1-l3-e${epoch}=/home/tsinghua/LayerEvo/$arm/adapter_${length}
TRAIN
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/epoch${epoch}/selected_length.txt" "$arm/"
 local length
 length=$(cat "$arm/selected_length.txt")
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/epoch${epoch}/adapter_${length}/training_manifest.json" "$arm/training_manifest.json"
 "$REPO/.venv/bin/python" - "$epoch" <<'PY'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18016/v1', api_key='EMPTY')
assert f'exp11-first-l1-l3-e{sys.argv[1]}' in {m.id for m in c.models.list().data}
PY
}


serve_base() {
 REMOTE_CHANGED=1
 ssh "$REMOTE" 'bash -s' <<'SERVE'
set -euo pipefail
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b
SERVE
}

run_suite() {
 local suite=$1 model=$2 tag=$3 temperature=$4
 export MODEL=$model
 if [ "$suite" = full ]; then
  export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3 SPLITS=$FULL_SPLITS
 else
  export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1
  if [ "$suite" = evolve ]; then export SPLITS=$EVOLVE_SPLITS; else export SPLITS=$TEST_SPLITS; fi
 fi
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  mount_dataset
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --strategy-file "$STRATEGY" --temperature "$temperature"
 fi
}

score_suite() {
 local tag=$1 output=$2 phase=$3
 "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$output" "$phase" "$STRATEGY" <<'PYSCORE'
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
          'phase': sys.argv[4], 'l1_source': '#11 original evolution temperature 0.2, epoch1/batch3',
          'l1_strategy': sys.argv[5], 'strategy_sha256': hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest(),
          'input_isolation': 'private copy of readonly pristine source', 'heldout_used_for_training': False}
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
}

serve_base
for suite in vrf full; do
 tag=q-exp11-first-l1-${suite}-t1
 echo "#11 first L1: evaluating $suite at temperature 1.0"
 run_suite "$suite" qwen3.5-4b "$tag" 1.0
 score_suite "$tag" "$ROOT/l1/${suite}_result.json" l1
 "$REPO/.venv/bin/python" "$REPO/runs/export_results.py"
done

arm=$ROOT/epoch1
mkdir -p "$arm"
tag=q-exp11-first-l1-l3-e1-evolve
echo '#11 first L1 + one L3: rolling 200 evolution tasks at temperature 0.9'
run_suite evolve qwen3.5-4b "$tag" 0.9
if [ ! -f "$arm/raw/manifest.json" ]; then
 "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.build_sft \
  --conversations "$BASE/inference/outputs/conv_multi_react_exec_${tag}.jsonl" \
  --evaluation "$BASE/outputs/eval_react_exec_${tag}.json" --splits "$EVOLVE_SPLITS" \
  --output-dir "$arm/raw" --allow-missing-unusable --supervise-successful-turns \
  --max-seq-length 7168 --reflection-model qwen3.5-4b --reflection-provider openai \
  --reflection-base-url "$BASE_URL" --temperature 0.9 --repair-workers 8 > "$arm/build.log" 2>&1
fi
if [ ! -f "$arm/normalized/manifest.json" ]; then
 "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.normalize_sft \
  --input "$arm/raw/verified.jsonl" --splits "$EVOLVE_SPLITS" --output-dir "$arm/normalized" \
  --source-model qwen3.5-4b --allow-overlength --skip-invalid-targets > "$arm/normalize.log" 2>&1
fi
"$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.merge_sft \
 --inputs "$arm/normalized/verified.jsonl" --splits "$EVOLVE_SPLITS" --output-dir "$arm/merged" > "$arm/merge.log" 2>&1
train_stage 1
for suite in vrf full; do
 tag=q-exp11-first-l1-l3-e1-${suite}-t1
 echo "#11 first L1 + one L3: evaluating $suite at temperature 1.0"
 run_suite "$suite" exp11-first-l1-l3-e1 "$tag" 1.0
 score_suite "$tag" "$arm/${suite}_result.json" l1_plus_one_l3
 "$REPO/.venv/bin/python" "$REPO/runs/export_results.py"
done
echo 'completed #11 first L1 and first L1 + one L3'

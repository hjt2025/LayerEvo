#!/usr/bin/env bash
# Continue SpreadsheetBench experiment #11b (temperature 0.9) with two L3 epochs.
set -euo pipefail

REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
BASE=$REPO/.external/SpreadsheetBench
ROOT=$REPO/runs/spreadsheetbench_exp11b_l3x2_t09
SOURCE=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09
STRATEGY=$SOURCE/epoch3/batch3/strategy.md
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$SOURCE/test_splits.json
TUNNEL_PID=
REMOTE_REPLACED=0

restore() {
  local status=$?
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
  if [ "$REMOTE_REPLACED" -eq 1 ]; then
    ssh "$REMOTE" 'bash -s' <<'REMOTE_RESTORE' || true
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules locomo-l3=/home/tsinghua/LayerEvo/runs/locomo_1540_seed2026_grouped/l3_smoke/batch_adapter
REMOTE_RESTORE
  fi
  exit "$status"
}
trap restore EXIT

cd "$REPO"
mkdir -p "$ROOT"
test -s "$STRATEGY"
$REPO/.venv/bin/python - "$EVOLVE_SPLITS" "$TEST_SPLITS" <<'PY'
import json, sys
from pathlib import Path
e, t = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
assert len(e['evolve']) == len(e['test']) == 200
assert set(map(str, e['evolve'])).isdisjoint(map(str, e['test']))
assert set(map(str, e['test'])) == set(map(str, t['evolve'])) == set(map(str, t['test']))
PY

ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18006:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
$REPO/.venv/bin/python - <<'PY'
from openai import OpenAI
client = OpenAI(base_url='http://127.0.0.1:18006/v1', api_key='EMPTY')
assert 'qwen3.5-4b' in {item.id for item in client.models.list().data}
PY

prepare_train_files() {
  local stage=$1
  "$REPO/.venv/bin/python" - "$ROOT/epoch$stage/data" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / 'verified.jsonl').read_text().splitlines() if line.strip()]
for length in (7168, 6656, 6144, 5632):
    keep = [row for row in rows if row['tokens']['total'] <= length]
    if not keep:
        raise ValueError(f'no verified examples fit {length}')
    (root / f'train_{length}.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in keep))
    print(f'window {length}: {len(keep)} verified examples', flush=True)
PY
}

train_stage() {
  local stage=$1
  local remote_root=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch$stage
  ssh "$REMOTE" "mkdir -p '$remote_root/data' /home/tsinghua/LayerEvo/benchmarks/spreadsheetbench"
  scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" \
    "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
  scp "$ROOT/epoch$stage"/data/train_{7168,6656,6144,5632}.jsonl \
    "$REMOTE:$remote_root/data/"
  REMOTE_REPLACED=1
  ssh "$REMOTE" bash -s -- "$stage" <<'REMOTE_TRAIN'
set -euo pipefail
stage=$1
cd /home/tsinghua/LayerEvo
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
arm="runs/spreadsheetbench_exp11b_l3x2_t09/epoch${stage}"
train_py=/home/tsinghua/.venvs/layerevo-train/bin/python
if [ ! -f "$arm/adapter/training_manifest.json" ]; then
  for length in 7168 6656 6144 5632; do
    rm -rf "$arm/adapter"
    if "$train_py" -m benchmarks.spreadsheetbench.train_lora \
        --train "$arm/data/train_${length}.jsonl" \
        --base-model .models/Qwen3.5-4B --output "$arm/adapter" \
        --max-length "$length" --epochs 1 --grad-accum 4 \
        > "$arm/train_${length}.log" 2>&1; then
      echo "$length" > "$arm/selected_length.txt"
      break
    fi
    echo "epoch $stage training failed at $length; trying shorter window"
  done
fi
test -s "$arm/selected_length.txt"
echo "epoch $stage trained at $(cat "$arm/selected_length.txt") tokens"
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules exp11b-l3-e${stage}=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch${stage}/adapter
REMOTE_TRAIN
  scp "$REMOTE:$remote_root/selected_length.txt" "$ROOT/epoch$stage/selected_length.txt"
  "$REPO/.venv/bin/python" - "$stage" <<'PY'
import sys
from openai import OpenAI
stage = sys.argv[1]
client = OpenAI(base_url='http://127.0.0.1:18006/v1', api_key='EMPTY')
assert f'exp11b-l3-e{stage}' in {item.id for item in client.models.list().data}
PY
}

for stage in 1 2; do
  arm=$ROOT/epoch$stage
  mkdir -p "$arm"
  if [ "$stage" -eq 1 ]; then model=qwen3.5-4b; else model=exp11b-l3-e1; fi
  evolve_tag=q-exp11b-l3-e${stage}-evolve
  heldout_tag=q-exp11b-l3-e${stage}-heldout
  echo "epoch $stage: rolling evolution split with $model and #11b rules at temperature 0.9"
  if [ ! -s "$BASE/outputs/eval_react_exec_${evolve_tag}.json" ]; then
    SPLITS="$EVOLVE_SPLITS" MODEL="$model" BASE_URL=http://127.0.0.1:18006/v1 \
      CONCURRENCY=8 MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5 \
      "$REPO/scripts/run_spreadsheetbench_agent.sh" "$evolve_tag" \
      --strategy-file "$STRATEGY" --temperature 0.9
  fi
  if [ ! -f "$arm/data/manifest.json" ]; then
    "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.build_sft \
      --conversations "$BASE/inference/outputs/conv_multi_react_exec_${evolve_tag}.jsonl" \
      --evaluation "$BASE/outputs/eval_react_exec_${evolve_tag}.json" \
      --splits "$EVOLVE_SPLITS" --output-dir "$arm/data" \
      --allow-missing-unusable --supervise-successful-turns --max-seq-length 7168 \
      --reflection-model qwen3.5-4b --reflection-provider openai \
      --reflection-base-url http://127.0.0.1:18006/v1 \
      --temperature 0.9 \
      --repair-workers 4 > "$arm/build.log" 2>&1
  fi
  if [ "$stage" -eq 2 ]; then
    "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.merge_sft \
      --inputs "$ROOT/epoch1/data/verified.jsonl" "$ROOT/epoch2/data/verified.jsonl" \
      --splits "$EVOLVE_SPLITS" --output-dir "$ROOT/epoch2_merged_from_base/data"
    kill "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=
    exec /bin/bash "$REPO/benchmarks/spreadsheetbench/run_exp11b_merged_from_base.sh"
  fi
  prepare_train_files "$stage"
  train_stage "$stage"
  echo "epoch $stage: evaluating held-out split"
  if [ ! -s "$BASE/outputs/eval_react_exec_${heldout_tag}.json" ]; then
    SPLITS="$TEST_SPLITS" MODEL="exp11b-l3-e${stage}" \
      BASE_URL=http://127.0.0.1:18006/v1 CONCURRENCY=8 \
      MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5 \
      "$REPO/scripts/run_spreadsheetbench_agent.sh" "$heldout_tag" \
      --strategy-file "$STRATEGY" --temperature 0.9
  fi
  "$REPO/.venv/bin/python" - "$arm" "$BASE/outputs/eval_react_exec_${heldout_tag}.json" <<'PY'
import json, sys
from pathlib import Path
arm, score = map(Path, sys.argv[1:])
rows = json.loads(score.read_text())
assert len(rows) == 200
manifest = json.loads((arm / 'data/manifest.json').read_text())
result = {'experiment': '#11b @0.9 + sequential L3 @0.9', 'heldout_tasks': len(rows),
          'hard_passes': sum(int(row.get('hard_restriction', 0)) for row in rows),
          'soft_passes': sum(sum(row.get('test_case_results', [])) for row in rows),
          'training_examples': sum(1 for line in (arm / 'data' / f'train_{(arm / "selected_length.txt").read_text().strip()}.jsonl').open() if line.strip()),
          'max_length': int((arm / 'selected_length.txt').read_text()),
          'verified_repairs': manifest['verified_repairs'],
          'heldout_used_for_training': manifest['heldout_used']}
(arm / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False), flush=True)
PY
done

#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-qwenflash5-after_l1x3.lock
flock 8
STRATEGY=$ROOT/strategy.md
test -f "$STRATEGY"
test -s "$ROOT/data_ready.json"
echo 'queued: waiting for final-only L3 evaluation, artifact audit and cleanup'
while [ ! -s "$REPO/runs/spreadsheetbench_artifact_audit_20261011/result.json" ] || \
 systemctl --user is-active --quiet layerevo-l3-artifact-audit.service; do sleep 30; done
echo 'waiting for current teacher-only experiment to finish'
while systemctl --user is-active --quiet layerevo-glm-teacher-only-retrain.service || [ ! -s "$REPO/runs/spreadsheetbench_glm_teacher_only_retrain_v1/epocht01/full_result.json" ]; do sleep 30; done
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
for pid in $(ps -eo pid,args | awk '/[b]enchmarks.spreadsheetbench.train_lora/ && /spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 16 \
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
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18029:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18029/v1 CONCURRENCY=24 DISABLE_THINKING=1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5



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
 if [ "$suite" = full ] || [ "$suite" = dev ]; then
  export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3
  if [ "$suite" = dev ]; then export SPLITS=$ROOT/dev_splits.json; else export SPLITS=$FULL_SPLITS; fi
 else
  export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1
  if [ "$suite" = evolve ]; then export SPLITS=$EVOLVE_SPLITS; else export SPLITS=$TEST_SPLITS; fi
 fi
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  mount_dataset
  local extra_strategy=()
  if [ -s "$STRATEGY" ]; then extra_strategy=(--strategy-file "$STRATEGY"); fi
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" "${extra_strategy[@]}" --temperature "$temperature"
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
assert (len(rows), cases) in ((200, 200), (712, 2131)) or (len(rows) == 40 and 40 <= cases <= 120)
hard = sum(int(r['hard_restriction']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
result = {'tasks': len(rows), 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'soft_passes': soft, 'cases': cases, 'soft_rate': soft / cases,
          'temperature': 1.0, 'thinking': False, 'concurrency': 24,
          'phase': sys.argv[4], 'teacher_model': 'Qwen3.8-Flash', 'teacher_tasks': json.loads((Path(sys.argv[5]).parent/'data_ready.json').read_text())['teacher_tasks'], 'qwen_training_examples': 0, 'fresh_base_training': True, 'supervise_intermediate_actions': True, 'full_context_preserved': True, 'l1_source': '#11b three L1 epochs; evolution temperature 0.9',
          'l1_strategy': sys.argv[5], 'strategy_sha256': hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest(),
          'input_isolation': 'private copy of readonly pristine source', 'heldout_used_for_training': False, 'checkpoint_selection': 'fixed epoch3', 'training_examples': json.loads((Path(sys.argv[5]).parent/'data_ready.json').read_text())['training_examples']}
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
}


scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
scp "$REPO/benchmarks/spreadsheetbench/supervision.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/supervision.py"
ssh "$REMOTE" 'mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/data'
scp "$ROOT/data/train_8192.jsonl" "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/data/"
scp "$ROOT/data_ready.json" "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/data_ready.json"
for branch in b02; do
 read learning_rate effective_batch < <("$REPO/.venv/bin/python" - "$ROOT/branches.json" "$branch" <<'CFG'
import json,sys
c=next(x for x in json.load(open(sys.argv[1])) if x['id']==sys.argv[2]);print(c['lr'],c['effective_batch'])
CFG
 )
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$branch" "$learning_rate" "$effective_batch" <<'TRAIN'
set -euo pipefail
cd /home/tsinghua/LayerEvo
branch=$1
learning_rate=$2
effective_batch=$3
arm=runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/branch$branch
mkdir -p "$arm"
max_length=$(python3 - "$arm/../data_ready.json" <<'LENGTH'
import json,sys
print(json.load(open(sys.argv[1]))['max_length'])
LENGTH
)
offload_flags=()
if [ "$max_length" -gt 65536 ]; then offload_flags=(--activation-offload); fi
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
if [ ! -s "$arm/adapter/training_manifest.json" ]; then
 if [ -d "$arm/adapter" ]; then mv "$arm/adapter" "$arm/incomplete_adapter_$(date +%s)"; fi
 /home/tsinghua/.venvs/layerevo-train/bin/python -m benchmarks.spreadsheetbench.train_lora \
  --train runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/data/train_8192.jsonl \
  --base-model .models/Qwen3.5-4B --output "$arm/adapter" --max-length "$max_length" \
  --epochs 3 --batch-size 2 --grad-accum "$((effective_batch / 2))" --rank 16 --quantization nf4 \
  --max-batch-tokens 16384 --require-all-records --save-each-epoch "${offload_flags[@]}" \
  --learning-rate "$learning_rate" --lora-dropout 0 --warmup-ratio 0.05 --lr-scheduler cosine \
  > "$arm/train.log" 2>&1
fi
for epoch in 1 2 3; do test -s "$arm/adapter/epoch${epoch}/checkpoint_manifest.json"; done
TRAIN
 for epoch in 1 2 3; do
  mkdir -p "$ROOT/epoch${branch}e${epoch}"
  scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/branch${branch}/adapter/epoch${epoch}/checkpoint_manifest.json" "$ROOT/epoch${branch}e${epoch}/checkpoint_manifest.json"
 done
done
ssh "$REMOTE" 'bash -s' <<'SERVE_CONTROL'
set -euo pipefail
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 16 \
 --lora-modules qwenflash5-after_l1x3-b02e3=/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_roundbudget_strict5/after_l1x3/branchb02/adapter/epoch3
SERVE_CONTROL
candidate=b02e3
for suite in vrf full; do
 tag=q-qwenflash5-after_l1x3-baseline-${suite}-t1
 run_suite "$suite" qwen3.5-4b "$tag" 1.0
 score_suite "$tag" "$ROOT/baseline/${suite}_result.json" baseline
done
for suite in vrf full; do
 tag=q-qwenflash5-after_l1x3-${candidate}-${suite}-t1
 run_suite "$suite" qwenflash5-after_l1x3-$candidate "$tag" 1.0
 score_suite "$tag" "$ROOT/epoch${candidate}/${suite}_result.json" "$candidate"
done
"$REPO/.venv/bin/python" - "$ROOT" <<'COMPARE'
import json,sys
from pathlib import Path
from benchmarks.spreadsheetbench.report_vrf_selected_holdout import subset_score
root=Path(sys.argv[1]);base=Path('.external/SpreadsheetBench/outputs')
ids=set(map(str,json.loads((root/'full512_unselected_ids.json').read_text())))
files={'baseline':'q-qwenflash5-after_l1x3-baseline-full-t1','candidate':'q-qwenflash5-after_l1x3-b02e3-full-t1'}
result={'checkpoint':'fixed b02e3','subset_tasks':512,'temperature':1.0,'thinking':False,'not_used_for_this_run_training_or_checkpoint_selection':True}
for name,tag in files.items():
 result[name]=subset_score(json.loads((base/f'eval_react_exec_{tag}.json').read_text()),ids)
(root/'full512_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
COMPARE
echo 'Qwen Flash after_l1x3 distillation completed'

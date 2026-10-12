#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_teacher_epoch_series
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-teacher-epoch-series.lock
flock -n 8 || exit 4
SOURCE_STRATEGY=$REPO/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/strategy.md
STRATEGY=$ROOT/strategy.md
test -s "$SOURCE_STRATEGY"
if [ ! -s "$STRATEGY" ]; then cp "$SOURCE_STRATEGY" "$STRATEGY"; fi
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
for pid in $(ps -eo pid,args | awk '/[b]enchmarks.spreadsheetbench.train_lora/ && /spreadsheetbench_teacher_epoch_series/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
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
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18026:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18026/v1 CONCURRENCY=24 DISABLE_THINKING=1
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
assert (len(rows), cases) in ((200, 200), (712, 2131)) or (len(rows) == 40 and 40 <= cases <= 120)
hard = sum(int(r['hard_restriction']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
result = {'tasks': len(rows), 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'soft_passes': soft, 'cases': cases, 'soft_rate': soft / cases,
          'temperature': 1.0, 'thinking': False, 'concurrency': 24,
          'phase': sys.argv[4], 'teacher_model': 'glm-5.3', 'teacher_tasks': 88, 'qwen_training_examples': 0, 'fresh_base_training': True, 'supervise_intermediate_actions': True, 'full_context_preserved': True, 'l1_source': '#11 original evolution temperature 0.2, epoch1/batch3',
          'l1_strategy': sys.argv[5], 'strategy_sha256': hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest(),
          'input_isolation': 'private copy of readonly pristine source', 'heldout_used_for_training': False}
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
}


# Each branch has one optimizer/scheduler trajectory and saves every epoch.
scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
ssh "$REMOTE" 'mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_teacher_epoch_series/data'
scp "$ROOT/data/train_40960.jsonl" "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_teacher_epoch_series/data/"
for branch in b01 b02 b03 b04 b05; do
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
arm=runs/spreadsheetbench_teacher_epoch_series/branch$branch
mkdir -p "$arm"
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
if [ ! -s "$arm/adapter/training_manifest.json" ]; then
 if [ -d "$arm/adapter" ]; then mv "$arm/adapter" "$arm/incomplete_adapter_$(date +%s)"; fi
 /home/tsinghua/.venvs/layerevo-train/bin/python -m benchmarks.spreadsheetbench.train_lora \
  --train runs/spreadsheetbench_teacher_epoch_series/data/train_40960.jsonl \
  --base-model .models/Qwen3.5-4B --output "$arm/adapter" --max-length 40960 \
  --epochs 3 --batch-size 2 --grad-accum "$((effective_batch / 2))" --rank 16 --quantization nf4 \
  --max-batch-tokens 16384 --require-all-records --save-each-epoch \
  --learning-rate "$learning_rate" --lora-dropout 0 --warmup-ratio 0.05 --lr-scheduler cosine \
  > "$arm/train.log" 2>&1
fi
for epoch in 1 2 3; do test -s "$arm/adapter/epoch${epoch}/checkpoint_manifest.json"; done
TRAIN
 for epoch in 1 2 3; do
  mkdir -p "$ROOT/epoch${branch}e${epoch}"
  scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_teacher_epoch_series/branch${branch}/adapter/epoch${epoch}/checkpoint_manifest.json" "$ROOT/epoch${branch}e${epoch}/checkpoint_manifest.json"
 done
done
ssh "$REMOTE" 'bash -s' <<'SERVE_ALL'
set -euo pipefail
cd /home/tsinghua/LayerEvo
modules=()
for branch in b01 b02 b03 b04 b05; do
 for epoch in 1 2 3; do
  path=/home/tsinghua/LayerEvo/runs/spreadsheetbench_teacher_epoch_series/branch${branch}/adapter/epoch${epoch}
  test -s "$path/checkpoint_manifest.json"
  modules+=("glm-series-${branch}e${epoch}=$path")
 done
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 15 \
 --lora-modules "${modules[@]}"
SERVE_ALL
for branch in b01 b02 b03 b04 b05; do
 for epoch in 1 2 3; do
  candidate=${branch}e${epoch}
  tag=q-glm-series-${candidate}-vrf-t1
  run_suite vrf glm-series-$candidate "$tag" 1.0
  score_suite "$tag" "$ROOT/epoch${candidate}/vrf_result.json" "$candidate"
 done
done
best=$("$REPO/.venv/bin/python" - "$ROOT" <<'SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);rows=[]
for branch in json.loads((root/'branches.json').read_text()):
 for epoch in (1,2,3):
  candidate=f"{branch['id']}e{epoch}";score=json.loads((root/f'epoch{candidate}/vrf_result.json').read_text())
  rows.append({'candidate':candidate,'branch':branch,'epoch':epoch,'vrf_passes':score['hard_passes']})
best=max(rows,key=lambda x:x['vrf_passes'])
(root/'selection_vrf200.json').write_text(json.dumps({'config':{'id':best['candidate']},'selected':best,'all_candidates':rows,'selected_on':'Vrf200 development evaluation','full712_selection_overlap_tasks':200,'unselected_test_tasks':512},indent=2)+'\n')
print(best['candidate'])
SELECT
)
tag=q-glm-series-${best}-full-t1
run_suite full glm-series-$best "$tag" 1.0
score_suite "$tag" "$ROOT/epoch${best}/full_result.json" "$best"
"$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.report_vrf_selected_holdout --root "$ROOT" --tag-prefix q-glm-series
echo 'Five training branches and fifteen epoch checkpoint evaluations completed'

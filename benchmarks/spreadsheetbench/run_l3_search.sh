#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_l3_search
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-l3-search.lock
flock -n 8 || exit 4
SOURCE_STRATEGY=$REPO/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/strategy.md
STRATEGY=$ROOT/strategy.md
test -s "$SOURCE_STRATEGY"
if [ ! -s "$STRATEGY" ]; then cp "$SOURCE_STRATEGY" "$STRATEGY"; fi
echo 'queued: waiting for final-only L3 evaluation, artifact audit and cleanup'
while [ ! -s "$REPO/runs/spreadsheetbench_artifact_audit_20261011/result.json" ] || \
 systemctl --user is-active --quiet layerevo-l3-artifact-audit.service; do sleep 30; done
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
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18018:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18018/v1 CONCURRENCY=24 DISABLE_THINKING=1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5

train_stage() {
 local epoch=$1 arm=$ROOT/epoch$1
 ssh "$REMOTE" "mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_search/epoch${epoch}/merged"
 scp "$arm/config.json" "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_search/epoch${epoch}/config.json"
 scp "$arm"/merged/train_{7168,6656,6144,5632,4096}.jsonl "$arm/merged/manifest.json" \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_search/epoch${epoch}/merged/"
 scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$epoch" <<'TRAIN'
set -euo pipefail
epoch=$1
cd /home/tsinghua/LayerEvo
arm=runs/spreadsheetbench_l3_search/epoch${epoch}
read learning_rate rank epochs quantization lengths < <(python3 - "$arm/config.json" <<'CONFIG'
import json,sys
c=json.load(open(sys.argv[1]));print(c['lr'],c['rank'],c['epochs'],c.get('quantization','nf4'),*c.get('max_lengths',[7168]))
CONFIG
)
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
if [ ! -f "$arm/selected_length.txt" ]; then
 for length in $lengths; do
  if [ -f "$arm/adapter_${length}/training_manifest.json" ]; then
   echo "$length" > "$arm/selected_length.txt"
   break
  fi
  if [ -d "$arm/adapter_${length}" ]; then
   mv "$arm/adapter_${length}" "$arm/failed_adapter_${length}_$(date +%s)"
  fi
  if /home/tsinghua/.venvs/layerevo-train/bin/python -m benchmarks.spreadsheetbench.train_lora \
   --train "$arm/merged/train_${length}.jsonl" --base-model .models/Qwen3.5-4B \
   --output "$arm/adapter_${length}" --max-length "$length" --epochs "$epochs" --grad-accum 4 --rank "$rank" --quantization "$quantization" \
   --learning-rate "$learning_rate" --lora-dropout 0 --warmup-ratio 0.05 --lr-scheduler cosine \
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
 --lora-modules l3-search-e${epoch}=/home/tsinghua/LayerEvo/$arm/adapter_${length}
TRAIN
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_search/epoch${epoch}/selected_length.txt" "$arm/"
 local length
 length=$(cat "$arm/selected_length.txt")
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_search/epoch${epoch}/adapter_${length}/training_manifest.json" "$arm/training_manifest.json"
 "$REPO/.venv/bin/python" - "$epoch" <<'PY'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18018/v1', api_key='EMPTY')
assert f'l3-search-e{sys.argv[1]}' in {m.id for m in c.models.list().data}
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
          'phase': sys.argv[4], 'supervise_intermediate_actions': False, 'l1_source': '#11 original evolution temperature 0.2, epoch1/batch3',
          'l1_strategy': sys.argv[5], 'strategy_sha256': hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest(),
          'input_isolation': 'private copy of readonly pristine source', 'heldout_used_for_training': False}
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
}

if "$REPO/.venv/bin/python" - "$REPO/runs/spreadsheetbench_exp11_first_l1_l3_final_only_t1/epoch1" <<'AUDIT'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);v=json.loads((r/'vrf_result.json').read_text());f=json.loads((r/'full_result.json').read_text())
audit=json.loads(Path('/home/tsinghua/LayerEvo/runs/spreadsheetbench_artifact_audit_20261011/result.json').read_text())
b=audit['baseline'];passed=v['hard_passes']>=max(22,b['vrf']['hard_passes']) and f['soft_passes']>=max(288,b['full']['soft_passes']) and f['hard_passes']>max(83,b['full']['hard_passes'])
raise SystemExit(0 if passed else 1)
AUDIT
then
 echo 'current final-only L3 already exceeds baseline; skipping optional pilot search'
 exit 0
fi
serve_base
baseline_tag=q-l3-search-base-dev-t1
run_suite dev qwen3.5-4b "$baseline_tag" 1.0
score_suite "$baseline_tag" "$ROOT/baseline_dev.json" baseline_dev
for candidate in $("$REPO/.venv/bin/python" -c 'import json,sys;print(" ".join(c["id"] for c in json.load(open(sys.argv[1]))))' "$ROOT/candidates.json"); do
 arm=$ROOT/epoch$candidate
 mkdir -p "$arm"
 "$REPO/.venv/bin/python" - "$ROOT/candidates.json" "$candidate" "$arm/config.json" <<'PREP'
import json,sys
from pathlib import Path
cfg=next(c for c in json.loads(Path(sys.argv[1]).read_text()) if c['id']==sys.argv[2])
Path(sys.argv[3]).write_text(json.dumps(cfg,indent=2)+'\n')
PREP
 data=$("$REPO/.venv/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["data"])' "$arm/config.json")
 "$REPO/.venv/bin/python" -m benchmarks.spreadsheetbench.merge_sft \
  --inputs "$ROOT/data/$data/normalized/verified.jsonl" --splits "$ROOT/train_splits.json" \
  --output-dir "$arm/merged" > "$arm/merge.log" 2>&1
 train_stage "$candidate"
 tag=q-l3-search-${candidate}-dev-t1
 run_suite dev l3-search-e$candidate "$tag" 1.0
 score_suite "$tag" "$arm/dev_result.json" "$candidate"
done
best=$("$REPO/.venv/bin/python" - "$ROOT" <<'SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);base=json.loads((root/'baseline_dev.json').read_text())
configs=json.loads((root/'candidates.json').read_text())
rows=[(c,json.loads((root/f"epoch{c['id']}/dev_result.json").read_text())) for c in configs]
cfg,score=max(rows,key=lambda pair:(pair[1]['hard_passes'],pair[1]['soft_passes']))
improved=(score['hard_passes'],score['soft_passes'])>(base['hard_passes'],base['soft_passes'])
(root/'selection.json').write_text(json.dumps({'config':cfg,'dev':score,'baseline_dev':base,'dev_improved':improved,'selected_on':'40 evolution tasks only','heldout_used_for_selection':False},indent=2)+'\n')
if improved:print(cfg['id'])
SELECT
)
if [ -z "$best" ]; then
 echo 'no candidate improved internal dev; further data/method experiments needed'
 exit 0
fi
arm=$ROOT/epoch$best
# Reload the selected adapter before its held-out evaluation.
train_stage "$best"
for suite in vrf full; do
 tag=q-l3-search-${best}-${suite}-t1
 run_suite "$suite" l3-search-e$best "$tag" 1.0
 score_suite "$tag" "$arm/${suite}_result.json" "$best"
done
echo 'pilot search completed; held-out results ready for goal audit'

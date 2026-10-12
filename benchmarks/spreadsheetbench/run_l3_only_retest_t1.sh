#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_l3_only_retest_t1
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-l3-only-retest.lock
flock -n 8 || exit 4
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
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18015:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18015/v1 CONCURRENCY=24 DISABLE_THINKING=1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5

serve_stage() {
 local stage=$1
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$stage" <<'SERVE'
set -euo pipefail
stage=$1
adapter=/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_only_cumulative_t09/epoch${stage}/adapter_6656
test -s "$adapter/training_manifest.json"
test -s "$adapter/adapter_model.safetensors"
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 8 --lora-modules l3only-cumulative-e${stage}="$adapter"
SERVE
 "$REPO/.venv/bin/python" - "$stage" <<'PYMODEL'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18015/v1', api_key='EMPTY')
assert f'l3only-cumulative-e{sys.argv[1]}' in {m.id for m in c.models.list().data}
PYMODEL
}

for stage in 1; do
 arm=$ROOT/epoch$stage
 mkdir -p "$arm"
 if [ -s "$arm/vrf_result.json" ] && [ -s "$arm/full_result.json" ]; then continue; fi
 serve_stage "$stage"
 scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_l3_only_cumulative_t09/epoch${stage}/adapter_6656/training_manifest.json" "$arm/training_manifest.json"
 export MODEL=l3only-cumulative-e${stage}
 for suite in vrf full; do
  tag=q-l3only-cumulative-e${stage}-${suite}-t1
  if [ "$suite" = full ]; then
   export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
   export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3 SPLITS=$FULL_SPLITS
  else
   export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
   export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1 SPLITS=$TEST_SPLITS
  fi
  if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
   mount_dataset
   echo "retesting L3-only round $stage: $suite at temperature 1.0"
   "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 1.0
  fi
  "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$arm/${suite}_result.json" "$stage" <<'PYSCORE'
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
          'checkpoint': f'runs/spreadsheetbench_l3_only_cumulative_t09/epoch{sys.argv[4]}/adapter_6656',
          'l1_rules': False,
          'input_isolation': 'private copy of readonly pristine source', 'retrained': False}
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
 done
 "$REPO/.venv/bin/python" "$REPO/runs/export_results.py"
done
echo 'completed L3-only round 1 checkpoint retest at temperature 1.0'

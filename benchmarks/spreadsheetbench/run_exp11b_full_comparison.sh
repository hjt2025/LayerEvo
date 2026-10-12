#!/usr/bin/env bash
set -euo pipefail

REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_exp11b_l3x2_t09/full_comparison
BASE=$REPO/.external/SpreadsheetBench
STRATEGY=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/epoch3/batch3/strategy.md
SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
MOUNT_CHANGED=0
REMOTE_CHANGED=0
L3_STAGE=${L3_STAGE:-2}
case "$L3_STAGE" in 1|2) ;; *) echo 'L3_STAGE must be 1 or 2' >&2; exit 2 ;; esac
mkdir -p "$ROOT"
cd "$REPO"
exec 8>/tmp/layerevo-exp11b-full-comparison.lock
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

exec 9>/tmp/layerevo-sb-runner.lock
flock -n 9 || { echo 'another benchmark runner is active' >&2; exit 4; }
if [ ! -f "$ROOT/api_config_before.json" ]; then
  docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
fi
"$REPO/.venv/bin/python" - "$ROOT/api_config_full.json" "$BASE/data/all_data_912_v0.1" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path': sys.argv[2]}) + '\n')
PY
MOUNT_CHANGED=1
docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
docker cp "$ROOT/api_config_full.json" layerevo-spreadsheetbench-api:/app/config.json
docker restart layerevo-spreadsheetbench-api >/dev/null
flock -u 9
exec 9>&-

REMOTE_CHANGED=1
ssh "$REMOTE" bash -s -- "$L3_STAGE" <<'SERVE'
set -euo pipefail
stage=$1
test -f "/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch${stage}/adapter/training_manifest.json"
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules exp11b-l3-e${stage}=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11b_l3x2_t09/epoch${stage}/adapter
SERVE

ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18007:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
"$REPO/.venv/bin/python" - "$L3_STAGE" <<'PY'
import sys
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:18007/v1', api_key='EMPTY')
assert {'qwen3.5-4b', f'exp11b-l3-e{sys.argv[1]}'} <= {m.id for m in c.models.list().data}
PY

export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3 SPLITS
export BASE_URL=http://127.0.0.1:18007/v1 CONCURRENCY=${FULL_CONCURRENCY:-16}
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
EXTRA_INFERENCE_ARGS=()
if [ -n "${FULL_EXTRA_BASE_URL:-}" ]; then
  "$REPO/.venv/bin/python" - "$FULL_EXTRA_BASE_URL" "$L3_STAGE" <<'PY'
import sys
from openai import OpenAI
c = OpenAI(base_url=sys.argv[1], api_key='EMPTY')
assert f'exp11b-l3-e{sys.argv[2]}' in {m.id for m in c.models.list().data}
PY
  EXTRA_INFERENCE_ARGS=(--base-urls "$BASE_URL,$FULL_EXTRA_BASE_URL")
fi
for arm in "l3x${L3_STAGE}"; do
  tag=q-exp11b-${arm}-full-t09
  export MODEL=exp11b-l3-e${L3_STAGE}
  echo "evaluating $arm on 712 held-out problems at temperature 0.9"
  if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
    "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" \
      --strategy-file "$STRATEGY" --temperature 0.9 "${EXTRA_INFERENCE_ARGS[@]}"
  fi
  "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$ROOT/${arm}.json" <<'PY'
import json, os, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
ids = set(map(str, json.loads(Path(sys.argv[2]).read_text())['evolve']))
assert len(rows) == len(ids) == 712
assert {str(r['id']) for r in rows} == ids
cases = sum(len(r['test_case_results']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
hard = sum(int(r['hard_restriction']) for r in rows)
result = {'problems': len(rows), 'soft_passes': soft, 'soft_cases': cases,
          'soft_rate': soft / cases, 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'temperature': 0.9, 'concurrency': int(os.environ['CONCURRENCY'])}
history = Path(sys.argv[3]).with_name('scheduling_history_' + Path(sys.argv[3]).stem + '.json')
if history.exists():
    result['scheduling_changes'] = json.loads(history.read_text())
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PY
done
"$REPO/.venv/bin/python" - "$ROOT" "$BASE/outputs/eval_react_exec_q50-full-cand.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rows = json.loads(Path(sys.argv[2]).read_text())
assert len(rows) == 712
cases = sum(len(r['test_case_results']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
hard = sum(int(r['hard_restriction']) for r in rows)
a = {'problems': len(rows), 'soft_passes': soft, 'soft_cases': cases,
     'soft_rate': soft / cases, 'hard_passes': hard, 'hard_rate': hard / len(rows),
     'source': sys.argv[2], 'evolution_temperature': 0.9,
     'evaluation_temperature': 'server_default'}
(p / 'l1only.json').write_text(json.dumps(a, indent=2) + '\n')
b = json.loads((p / 'l3x2.json').read_text())
result = {'L1_3_epochs': a, 'L1_3_epochs_plus_L3_2_epochs': b,
          'soft_pass_delta': b['soft_passes'] - a['soft_passes'],
          'hard_pass_delta': b['hard_passes'] - a['hard_passes']}
first = p / 'l3x1.json'
if first.exists():
    c = json.loads(first.read_text())
    result['L1_3_epochs_plus_L3_1_epoch'] = c
    result['first_L3_soft_pass_delta'] = c['soft_passes'] - a['soft_passes']
    result['first_L3_hard_pass_delta'] = c['hard_passes'] - a['hard_passes']
(p / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PY

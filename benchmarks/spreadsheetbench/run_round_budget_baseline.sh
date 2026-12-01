#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
ROOT=$REPO/runs/spreadsheetbench_plain_prompt_baseline_t1
BASE=$REPO/.external/SpreadsheetBench
REMOTE=tsinghua@219.223.185.205
TUNNEL_PID=
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-round-budget-baseline.lock
flock -n 8 || exit 4
cleanup() {
 local status=$?
 if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
 if [ "$MOUNT_CHANGED" -eq 1 ]; then
  docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
  docker cp "$ROOT/api_config_before.json" layerevo-spreadsheetbench-api:/app/config.json || true
  docker restart layerevo-spreadsheetbench-api >/dev/null || true
 fi
 exit "$status"
}
trap cleanup EXIT
docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
ssh "$REMOTE" /home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18030:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export PROVIDER=openai MODEL=qwen3.5-4b BASE_URL=http://127.0.0.1:18030/v1
export CONCURRENCY=24 DISABLE_THINKING=1 MAX_TOKENS=4096
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
unset ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
"$REPO/.venv/bin/python" - "$ROOT" <<'PROTOCOL'
import hashlib, json, sys
from pathlib import Path
from openai import OpenAI
root=Path(sys.argv[1])
assert 'qwen3.5-4b' in {model.id for model in OpenAI(base_url='http://127.0.0.1:18030/v1',api_key='EMPTY').models.list().data}
record={'model':'original Qwen3.5-4B','served_model':'qwen3.5-4b',
        'l1':False,'l2':False,'l3':False,'adapter_requested':False,
        'temperature':1.0,'thinking':False,'concurrency':24,
        'max_output_tokens':4096,'max_action_rounds':5,
        'round_information':'original total-round limit only; no dynamic round reminders',
        'prompt_sha256':hashlib.sha256(Path('.external/SpreadsheetBench/inference/prompt_format.py').read_bytes()).hexdigest(),
        'inference_sha256':hashlib.sha256(Path('.external/SpreadsheetBench/inference/inference_multiple.py').read_bytes()).hexdigest()}
(root/'protocol.json').write_text(json.dumps(record,indent=2)+'\n')
PROTOCOL
for suite in vrf full; do
 if [ "$suite" = vrf ]; then
  export DATASET=spreadsheetbench_verified_400 TEST_CASES=1
  export INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx'
  export SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
 else
  export DATASET=all_data_912_v0.1 TEST_CASES=3
  export INPUT_NAME='{idx}_{id}_input.xlsx' GOLDEN_NAME='{idx}_{id}_answer.xlsx'
  export SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
 fi
 tag=q-base-plainprompt-${suite}-t1
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  exec 9>/tmp/layerevo-sb-runner.lock
  flock 9
  "$REPO/.venv/bin/python" - "$ROOT/api_config.json" "$BASE/data/$DATASET" <<'MOUNT'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path':sys.argv[2]})+'\n')
MOUNT
  MOUNT_CHANGED=1
  docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
  docker cp "$ROOT/api_config.json" layerevo-spreadsheetbench-api:/app/config.json
  docker restart layerevo-spreadsheetbench-api >/dev/null
  flock -u 9
  exec 9>&-
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 1.0
 fi
 "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$ROOT/${suite}_result.json" "$ROOT/protocol.json" <<'SCORE'
import json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_text())
ids=set(map(str,json.loads(Path(sys.argv[2]).read_text())['evolve']))
assert len(rows)==len(ids) and {str(row['id']) for row in rows}==ids
cases=sum(len(row['test_case_results']) for row in rows)
assert (len(rows),cases) in [(200,200),(712,2131)]
hard=sum(row['hard_restriction'] for row in rows)
soft=sum(sum(row['test_case_results']) for row in rows)
result={**json.loads(Path(sys.argv[4]).read_text()),'tasks':len(rows),'cases':cases,
        'hard_passes':hard,'soft_passes':soft,'hard_rate':hard/len(rows),'soft_rate':soft/cases}
Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
SCORE
done
echo 'Original base model with original prompt: Vrf and full evaluation completed'

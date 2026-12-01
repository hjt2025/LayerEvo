#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
ROOT=$REPO/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/evaluation
SOURCE=$REPO/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014
BASE=$REPO/.external/SpreadsheetBench
REMOTE=tsinghua@219.223.185.205
TUNNEL_PID=
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-qwenflash-plain-repaired-eval.lock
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
mkdir -p "$ROOT/l3" "$ROOT/l1l3"
cp "$SOURCE/from_zero/strategy.md" "$ROOT/l3/strategy.md"
cp "$SOURCE/after_l1x3/strategy.md" "$ROOT/l1l3/strategy.md"
"$REPO/.venv/bin/python" - "$ROOT" <<'PROTOCOL'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
prompt=Path('.external/SpreadsheetBench/inference/prompt_format.py').read_bytes()
assert b'Current round:' not in prompt and b'interaction_budget' not in prompt
record={'arms':['l3','l1l3'],'evaluation_only':True,'retrain':False,
        'model':'Qwen3.5-4B','teacher':'Qwen3.8-Flash','checkpoint':'epoch3',
        'temperature':1.0,'thinking':False,'concurrency':24,'max_output_tokens':4096,
        'max_action_rounds':5,'dynamic_round_reminders':False,
        'adapters_trained_with_round_reminders':False,'repaired_only':True,
        'prompt_sha256':hashlib.sha256(prompt).hexdigest(),
        'inference_sha256':hashlib.sha256(Path('.external/SpreadsheetBench/inference/inference_multiple.py').read_bytes()).hexdigest()}
(root/'protocol.json').write_text(json.dumps(record,indent=2)+'\n')
PROTOCOL
ssh "$REMOTE" 'bash -s' <<'SERVE'
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
source=$REPO/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014
test -s "$source/from_zero/branchb02/adapter/epoch3/adapter_model.safetensors"
test -s "$source/after_l1x3/branchb02/adapter/epoch3/adapter_model.safetensors"
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
"$REPO/scripts/start_vllm_qwen.sh" "$REPO/.models/Qwen3.5-4B" qwen3.5-4b \
 --enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 2 \
 --lora-modules "plain-repaired-l3=$source/from_zero/branchb02/adapter/epoch3" \
 "plain-repaired-l1l3=$source/after_l1x3/branchb02/adapter/epoch3"
SERVE
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18031:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export PROVIDER=openai BASE_URL=http://127.0.0.1:18031/v1
export CONCURRENCY=24 DISABLE_THINKING=1 MAX_TOKENS=4096
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
unset ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
for suite in vrf full; do
 if [ "$suite" = vrf ]; then
  export DATASET=spreadsheetbench_verified_400 TEST_CASES=1
  export INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx' GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx'
  export SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
 else
  export DATASET=all_data_912_v0.1 TEST_CASES=3
  export INPUT_NAME='{idx}_{id}_input.xlsx' GOLDEN_NAME='{idx}_{id}_answer.xlsx'
  export SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
 fi
 for arm in l3 l1l3; do
  export MODEL=plain-repaired-$arm
  tag=q-flash5plain-repaired-${arm}-${suite}-t1
  "$REPO/.venv/bin/python" - "$ROOT" "$arm" "$suite" <<'STATUS'
import json,sys
from pathlib import Path
(Path(sys.argv[1])/'status.json').write_text(json.dumps({'arm':sys.argv[2],'suite':sys.argv[3],'stage':'evaluating'},indent=2)+'\n')
STATUS
  if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
   exec 9>/tmp/layerevo-sb-runner.lock
   flock 9
   "$REPO/.venv/bin/python" - "$ROOT/api_config.json" "$BASE/data/$DATASET" <<'CONFIG'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path':sys.argv[2]})+'\n')
CONFIG
   MOUNT_CHANGED=1
   docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
   docker cp "$ROOT/api_config.json" layerevo-spreadsheetbench-api:/app/config.json
   docker restart layerevo-spreadsheetbench-api >/dev/null
   flock -u 9
   exec 9>&-
   extra=()
   if [ "$arm" = l1l3 ]; then extra=(--strategy-file "$ROOT/l1l3/strategy.md"); fi
   "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 1.0 "${extra[@]}"
  fi
  "$REPO/.venv/bin/python" - "$ROOT" "$arm" "$suite" "$tag" "$SPLITS" <<'SCORE'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);arm,suite,tag=sys.argv[2:5]
rows=json.loads(Path(f'.external/SpreadsheetBench/outputs/eval_react_exec_{tag}.json').read_text())
ids=set(map(str,json.loads(Path(sys.argv[5]).read_text())['evolve']))
assert len(rows)==len(ids) and {str(row['id']) for row in rows}==ids
cases=sum(len(row['test_case_results']) for row in rows)
assert (len(rows),cases) in [(200,200),(712,2131)]
hard=sum(row['hard_restriction'] for row in rows);soft=sum(sum(row['test_case_results']) for row in rows)
result={**json.loads((root/'protocol.json').read_text()),'arm':arm,'l1':arm=='l1l3','l2':False,'l3':True,
        'strategy_sha256':hashlib.sha256((root/arm/'strategy.md').read_bytes()).hexdigest(),
        'tasks':len(rows),'cases':cases,'hard_passes':hard,'soft_passes':soft,
        'hard_rate':hard/len(rows),'soft_rate':soft/cases}
(root/arm/f'{suite}_result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
SCORE
 done
done
echo '{"stage":"complete","arms":["l3","l1l3"]}' > "$ROOT/status.json"

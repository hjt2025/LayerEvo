#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
ROOT=${1:?evaluation root required}
REMOTE=tsinghua@219.223.185.205
WEIGHTS=$REPO/.models/Qwen3.5-4B-Base
BENCH=$REPO/.external/SpreadsheetBench
PY=$REPO/.venv/bin/python
LOCAL_UNIT=layerevo-sb-base-model-local.service
REMOTE_UNIT=layerevo-sb-base-model-remote.service
API_CONTAINER=layerevo-sb-base-eval-api
PREFIX=spreadsheetbench-base-l1x3
TUNNEL_PID=
cd "$REPO"
exec 8>/tmp/layerevo-sb-base-evaluate.lock
flock -n 8 || exit 4
state() {
    "$PY" - "$ROOT" "$1" "${2:-}" "${3:-}" <<'STATE'
import sys
from pathlib import Path
from recipe.verl.after_train import write_status
write_status(Path(sys.argv[1])/'status.json',sys.argv[2],arm=sys.argv[3],suite=sys.argv[4])
STATE
}
cleanup() {
    result=$?
    if [[ -n "$TUNNEL_PID" ]]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
    docker ps -aq --filter "name=^conv-${PREFIX}" | xargs -r docker rm -f >/dev/null 2>&1 || true
    docker rm -f "$API_CONTAINER" >/dev/null 2>&1 || true
    systemctl --user stop --no-block "$LOCAL_UNIT" 2>/dev/null || true
    ssh -o ConnectTimeout=10 "$REMOTE" "systemctl --user stop --no-block $REMOTE_UNIT" 2>/dev/null || true
    if [[ "$result" -ne 0 ]]; then state failed || true; fi
    exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

state synchronizing_base_model
rsync -az "$WEIGHTS/" "$REMOTE:$WEIGHTS/"
rsync -az "$REPO/recipe/verl/serve.sh" "$REMOTE:$REPO/recipe/verl/serve.sh"
rsync -az "$ROOT/weights.sha256" "$REMOTE:$WEIGHTS/evaluation_weights.sha256"
ssh "$REMOTE" "cd $REPO && sha256sum -c $WEIGHTS/evaluation_weights.sha256" > "$ROOT/remote_weights_verified.log"

state starting_inference
systemctl --user reset-failed "$LOCAL_UNIT" 2>/dev/null || true
systemd-run --user --unit=layerevo-sb-base-model-local --property=WorkingDirectory="$REPO" \
    --property=TimeoutStopSec=30 --property="StandardOutput=append:$ROOT/model_local.log" \
    --property="StandardError=append:$ROOT/model_local.log" \
    --setenv=VLLM_PORT=18086 --setenv=SERVED_MODEL_NAME=qwen35-base \
    "$REPO/recipe/verl/serve.sh" "$WEIGHTS"
ssh "$REMOTE" bash -s -- "$ROOT" <<'REMOTE'
set -euo pipefail
ROOT=$1
systemctl --user reset-failed layerevo-sb-base-model-remote.service 2>/dev/null || true
mkdir -p "$ROOT"
systemd-run --user --unit=layerevo-sb-base-model-remote \
    --property=WorkingDirectory=/home/tsinghua/LayerEvo --property=TimeoutStopSec=30 \
    --property="StandardOutput=append:$ROOT/model_remote.log" \
    --property="StandardError=append:$ROOT/model_remote.log" \
    --setenv=VLLM_PORT=18084 --setenv=SERVED_MODEL_NAME=qwen35-base \
    /home/tsinghua/LayerEvo/recipe/verl/serve.sh /home/tsinghua/LayerEvo/.models/Qwen3.5-4B-Base
REMOTE
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -N -L 127.0.0.1:18084:127.0.0.1:18084 "$REMOTE" &
TUNNEL_PID=$!
"$PY" - "$ROOT" <<'READY'
import json,sys,time,urllib.request
from pathlib import Path
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
body=json.dumps({'model':'qwen35-base','messages':[{'role':'user','content':'Write Python code that prints 1.'}],
                 'temperature':0,'max_tokens':64,'chat_template_kwargs':{'enable_thinking':False}}).encode()
probes={}
for port in (18086,18084):
    for attempt in range(120):
        try:
            request=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=body,
                                           headers={'Content-Type':'application/json'})
            with opener.open(request,timeout=30) as response: result=json.load(response)
            if result.get('choices'):
                probes[str(port)]=result
                break
        except Exception:
            if attempt==119:raise
            time.sleep(5)
    else:raise RuntimeError(f'Base model endpoint {port} is not ready')
Path(sys.argv[1],'api_probes.json').write_text(json.dumps(probes,indent=2)+'\n')
READY

export MODEL=qwen35-base PROVIDER=openai API_KEY=EMPTY BASE_URL=http://127.0.0.1:18084/v1
export CONCURRENCY=48 DISABLE_THINKING=1 MAX_TOKENS=4096
export EXEC_URL=http://127.0.0.1:18082/execute EXEC_API_CONTAINER="$API_CONTAINER"
export CONV_ID_PREFIX="$PREFIX" RUNNER_LOCK=/tmp/layerevo-sb-base-runner.lock
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
unset ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
for arm in baseline l1x3; do
    strategy_flags=()
    if [[ "$arm" == l1x3 ]]; then strategy_flags=(--strategy-file "$ROOT/strategy.md"); fi
    for suite in vrf full; do
        state evaluating "$arm" "$suite"
        EVAL=$ROOT/$arm/evaluation
        export SPLITS=$EVAL/${suite}_splits.json
        if [[ "$suite" == vrf ]]; then
            export DATASET=spreadsheetbench_verified_400 TEST_CASES=1
            export INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
            export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx'
        else
            export DATASET=all_data_912_v0.1 TEST_CASES=3
            export INPUT_NAME='{idx}_{id}_input.xlsx' GOLDEN_NAME='{idx}_{id}_answer.xlsx'
        fi
        tag="q35-base-${arm}-${suite}-20261017-t1"
        result=$BENCH/outputs/eval_react_exec_$tag.json
        if [[ ! -s "$result" ]]; then
            "$PY" - "$EVAL/api_${suite}.json" "$BENCH/data/$DATASET" "$PREFIX" <<'CONFIG'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path':sys.argv[2],'conversation_prefix':sys.argv[3]})+'\n')
CONFIG
            docker rm -f "$API_CONTAINER" >/dev/null 2>&1 || true
            docker run -d --name "$API_CONTAINER" --label layerevo.experiment=base-l1x3-evaluation \
                -p 127.0.0.1:18082:8081 -v /var/run/docker.sock:/var/run/docker.sock \
                -v "$EVAL/api_${suite}.json:/app/config.json:ro" \
                -v "$ROOT/executor_api/api.py:/app/api.py:ro" \
                -v "$ROOT/executor_api/jupyter.py:/app/jupyter.py:ro" \
                layerevo/spreadsheetbench-api:latest > "$EVAL/api_container_id.txt"
            bash "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 1.0 \
                --base-urls http://127.0.0.1:18086/v1,http://127.0.0.1:18084/v1 "${strategy_flags[@]}"
        fi
        "$PY" -m benchmarks.spreadsheetbench.verl_evaluation score --root "$ROOT/$arm" \
            --suite "$suite" --result "$result"
    done
    "$PY" -m benchmarks.spreadsheetbench.verl_evaluation summarize --root "$ROOT/$arm"
done
"$PY" - "$ROOT" <<'SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
results={arm:json.loads((root/arm/'evaluation/summary.json').read_text()) for arm in ['baseline','l1x3']}
(root/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
lines=['| Model | Vrf /200 | Soft /2131 | Hard /712 |','|---|---:|---:|---:|']
for arm,data in results.items():
    cells=[f'{data[k]["passes"]}/{data[k]["total"]} ({data[k]["rate"]:.2%})' for k in ['vrf','soft','hard']]
    lines.append('| '+arm+' | '+' | '.join(cells)+' |')
(root/'comparison.md').write_text('\n'.join(lines)+'\n')
SUMMARY
state complete

#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
ROOT=${1:?training root required}
REMOTE=tsinghua@219.223.185.205
BASE=$REPO/.external/SpreadsheetBench
PY=$REPO/.venv/bin/python
EVAL=$ROOT/evaluation
API_CONTAINER=layerevo-sb-verl-final-eval-api
CONV_PREFIX=spreadsheetbench-verl-final
MODEL_UNIT=layerevo-sb-verl-final-model.service
LOCAL_MODEL_UNIT=layerevo-sb-verl-final-model-local.service
TUNNEL_PID=
mkdir -p "$EVAL"
cd "$REPO"
exec 8>/tmp/layerevo-sb-verl-final-eval.lock
flock -n 8 || exit 4

status() {
    "$PY" - "$EVAL/status.json" "$1" <<'PY'
import json,pathlib,sys,time
p=pathlib.Path(sys.argv[1]);t=p.with_suffix('.tmp')
t.write_text(json.dumps({'stage':sys.argv[2],'updated_at':time.time()},indent=2)+'\n');t.replace(p)
PY
}

cleanup() {
    local result=$?
    if [[ -n "$TUNNEL_PID" ]]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
    docker ps -aq --filter "name=^conv-${CONV_PREFIX}" | xargs -r docker rm -f >/dev/null 2>&1 || true
    docker rm -f "$API_CONTAINER" >/dev/null 2>&1 || true
    systemctl --user stop --no-block "$LOCAL_MODEL_UNIT" 2>/dev/null || true
    ssh -o ConnectTimeout=10 "$REMOTE" "systemctl --user stop --no-block $MODEL_UNIT" 2>/dev/null || true
    if [[ "$result" -ne 0 ]]; then status failed || true; fi
    exit "$result"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

STEP=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint_step"])' "$EVAL/protocol.json")
STRATEGY=$("$PY" - "$EVAL/protocol.json" <<'STRATEGY'
import hashlib,json,pathlib,sys
p=json.load(open(sys.argv[1]));path=p.get('strategy_file','')
if path and hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()!=p['strategy_sha256']:
    raise RuntimeError('Frozen L1 strategy changed since evaluation preparation')
print(path)
STRATEGY
)
TAG_PREFIX=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("tag_prefix","verl-q35-grpo200-final"))' "$EVAL/protocol.json")
strategy_flags=()
if [[ -n "$STRATEGY" ]]; then strategy_flags=(--strategy-file "$STRATEGY"); fi
ACTOR=$ROOT/checkpoints/global_step_$STEP/actor
status exporting_final_checkpoint
test -d "$ACTOR"
# Rank zero is on the remote node; gather model shards without copying optimizer state.
rsync -az --exclude='optim_world_size_*' --exclude='extra_state_world_size_*' \
    "$ACTOR/" "$REMOTE:$ACTOR/"
ssh "$REMOTE" bash -s -- "$ROOT" "$STEP" <<'EXPORT'
set -euo pipefail
ROOT=$1
STEP=$2
cd /home/tsinghua/LayerEvo
CUDA_VISIBLE_DEVICES='' /home/tsinghua/.venvs/layerevo-verl/bin/python -m recipe.verl.export_adapter \
    --checkpoint "$ROOT/checkpoints/global_step_$STEP/actor" \
    --output "$ROOT/final_export" --base-model /home/tsinghua/LayerEvo/.models/Qwen3.5-4B \
    --exclude-modules '.*visual.*'
EXPORT
rsync -az "$REMOTE:$ROOT/final_export/" "$ROOT/final_export/"
ADAPTER_HASH=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["weights_sha256"])' "$ROOT/final_export/export.json")

status releasing_training_workers
systemctl --user stop --no-block layerevo-verl-ray-head.service 2>/dev/null || true
ssh "$REMOTE" 'systemctl --user stop --no-block layerevo-verl-ray-worker.service 2>/dev/null || true'
for _ in $(seq 1 15); do
    local_state=$(systemctl --user show layerevo-verl-ray-head.service -p ActiveState --value)
    remote_state=$(ssh "$REMOTE" 'systemctl --user show layerevo-verl-ray-worker.service -p ActiveState --value')
    if [[ "$local_state" != active && "$local_state" != deactivating && "$remote_state" != active && "$remote_state" != deactivating ]]; then break; fi
    sleep 2
done
if [[ "$(systemctl --user show layerevo-verl-ray-head.service -p ActiveState --value)" =~ ^(active|deactivating)$ ]]; then
    systemctl --user kill --signal=SIGKILL layerevo-verl-ray-head.service
fi
ssh "$REMOTE" 'case $(systemctl --user show layerevo-verl-ray-worker.service -p ActiveState --value) in active|deactivating) systemctl --user kill --signal=SIGKILL layerevo-verl-ray-worker.service;; esac'

status starting_inference
if ! systemctl --user is-active --quiet "$LOCAL_MODEL_UNIT"; then
    systemctl --user reset-failed "$LOCAL_MODEL_UNIT" 2>/dev/null || true
    sleep 1
    systemd-run --user --unit=layerevo-sb-verl-final-model-local \
        --property=WorkingDirectory="$REPO" --property=TimeoutStopSec=30 \
        --property="StandardOutput=append:$EVAL/model_local.log" \
        --property="StandardError=append:$EVAL/model_local.log" --setenv=VLLM_PORT=18086 \
        "$REPO/recipe/verl/serve.sh" "$REPO/.models/Qwen3.5-4B" "$ROOT/final_export/lora_adapter"
fi
ssh "$REMOTE" bash -s -- "$ROOT" <<'SERVE'
set -euo pipefail
ROOT=$1
systemctl --user stop layerevo-sb-verl-final-model.service 2>/dev/null || true
systemctl --user reset-failed layerevo-sb-verl-final-model.service 2>/dev/null || true
sleep 1
systemd-run --user --unit=layerevo-sb-verl-final-model \
    --property=WorkingDirectory=/home/tsinghua/LayerEvo --property=TimeoutStopSec=30 \
    --property="StandardOutput=append:$ROOT/evaluation/model.log" \
    --property="StandardError=append:$ROOT/evaluation/model.log" \
    /home/tsinghua/LayerEvo/recipe/verl/serve.sh /home/tsinghua/LayerEvo/.models/Qwen3.5-4B \
    "$ROOT/final_export/lora_adapter"
SERVE
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -N -L 127.0.0.1:18084:127.0.0.1:18084 "$REMOTE" &
TUNNEL_PID=$!
"$PY" - <<'READY'
import json,time,urllib.request
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
body=json.dumps({'model':'verl-final','messages':[{'role':'user','content':'Reply OK.'}],
                 'temperature':0,'max_tokens':64,'chat_template_kwargs':{'enable_thinking':False}}).encode()
for port in (18086,18084):
    for attempt in range(90):
        try:
            request=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=body,
                                           headers={'Content-Type':'application/json'})
            with opener.open(request,timeout=30) as response: result=json.load(response)
            if result.get('choices'): break
        except Exception:
            if attempt==89: raise
            time.sleep(5)
    else: raise RuntimeError(f'Final checkpoint inference on port {port} did not become ready')
READY

export PROVIDER=openai MODEL=verl-final BASE_URL=http://127.0.0.1:18084/v1 API_KEY=EMPTY
export CONCURRENCY=48 DISABLE_THINKING=1 MAX_TOKENS=4096
BASE_URLS=http://127.0.0.1:18086/v1,http://127.0.0.1:18084/v1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5
export EXEC_URL=http://127.0.0.1:18082/execute EXEC_API_CONTAINER="$API_CONTAINER"
export CONV_ID_PREFIX="$CONV_PREFIX" RUNNER_LOCK=/tmp/layerevo-sb-verl-final-runner.lock
unset ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
for suite in vrf full; do
    status "evaluating_$suite"
    export SPLITS=$EVAL/${suite}_splits.json
    if [[ "$suite" == vrf ]]; then
        export DATASET=spreadsheetbench_verified_400 TEST_CASES=1
        export INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
        export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx'
    else
        export DATASET=all_data_912_v0.1 TEST_CASES=3
        export INPUT_NAME='{idx}_{id}_input.xlsx' GOLDEN_NAME='{idx}_{id}_answer.xlsx'
    fi
    tag="${TAG_PREFIX}-${suite}-20261015-${ADAPTER_HASH:0:10}-t1"
    result_file=$BASE/outputs/eval_react_exec_$tag.json
    if [[ ! -s "$result_file" ]]; then
        "$PY" - "$EVAL/api_${suite}.json" "$BASE/data/$DATASET" <<'CONFIG'
import json,pathlib,sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({'volumes_path':sys.argv[2],
                                               'conversation_prefix':'spreadsheetbench-verl-final'})+'\n')
CONFIG
        docker rm -f "$API_CONTAINER" >/dev/null 2>&1 || true
        docker run -d --name "$API_CONTAINER" --label layerevo.experiment=verl-final-evaluation \
            -p 127.0.0.1:18082:8081 -v /var/run/docker.sock:/var/run/docker.sock \
            -v "$EVAL/api_${suite}.json:/app/config.json:ro" \
            -v "$EVAL/executor_api/api.py:/app/api.py:ro" \
            -v "$EVAL/executor_api/jupyter.py:/app/jupyter.py:ro" \
            layerevo/spreadsheetbench-api:latest > "$EVAL/api_container_id.txt"
        "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --temperature 1.0 --base-urls "$BASE_URLS" "${strategy_flags[@]}"
    fi
    "$PY" -m benchmarks.spreadsheetbench.verl_evaluation score --root "$ROOT" \
        --suite "$suite" --result "$result_file"
done
"$PY" -m benchmarks.spreadsheetbench.verl_evaluation summarize --root "$ROOT"
status complete

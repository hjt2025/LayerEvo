#!/usr/bin/env bash
# Run the SpreadsheetBench react_exec agent once and score the result.
#
# usage: run_spreadsheetbench_agent.sh <run-tag> [extra inference args...]
#   e.g. run_spreadsheetbench_agent.sh deepseek-r3-rep1 --strategy-file path/to/patch.md
#        run_spreadsheetbench_agent.sh deepseek-r2-rep1 --runtime-policy-file path/to/policy.json
#
# The task list is the evolve split, so gate/test tasks stay held out.  The
# remote endpoint and the local kernel service both hiccup occasionally, so an
# incomplete pass is resumed (the harness skips ids already in its log) instead
# of being restarted from scratch.
set -euo pipefail

RUN_TAG=${1:?usage: run_spreadsheetbench_agent.sh <run-tag> [extra inference args...]}
shift
SPLITS=${SPLITS:-/home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_v2/splits.json}
BASE=/home/tsinghua/LayerEvo/.external/SpreadsheetBench
PY=/home/tsinghua/LayerEvo/.venv/bin/python
LOG=/home/tsinghua/LayerEvo/runs/sb_${RUN_TAG}.log
CONV_LOG=$BASE/inference/outputs/conv_multi_react_exec_${RUN_TAG}.jsonl

set -a
. /home/tsinghua/.layerevo/paratera.env
set +a

IDS=$($PY -c "import json;d=json.load(open('$SPLITS'));print(','.join(map(str,d['evolve'])))")
EXPECTED=$(echo "$IDS" | tr ',' '\n' | wc -l)
echo "run tag: $RUN_TAG | tasks: $EXPECTED | extra args: $*" | tee -a "$LOG"

# Start from a clean host: per-task kernels from an earlier run can still be
# alive and would slow down every execution of this one.
docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true

cd "$BASE/inference"
for attempt in 1 2 3 4; do
  $PY inference_multiple.py \
    --model DeepSeek-V4.1-Flash --provider anthropic --base_url https://llmapi.paratera.com \
    --setting react_exec --dataset sample_data_200 \
    --code_exec_url http://127.0.0.1:8081/execute --conv_id spreadsheetbench-deepseek \
    --max_turn_num 5 --max_tokens 32768 --concurrency 12 --resume \
    --run-tag "$RUN_TAG" --task-ids "$IDS" "$@" >> "$LOG" 2>&1 || true
  DONE=$( [ -f "$CONV_LOG" ] && wc -l < "$CONV_LOG" || echo 0 )
  echo "attempt $attempt: $DONE/$EXPECTED conversations" | tee -a "$LOG"
  [ "$DONE" -ge "$EXPECTED" ] && break
  sleep $((attempt * 60))
done

DONE=$( [ -f "$CONV_LOG" ] && wc -l < "$CONV_LOG" || echo 0 )
if [ "$DONE" -lt "$EXPECTED" ]; then
  echo "INCOMPLETE: $DONE/$EXPECTED after retries; not scoring" | tee -a "$LOG"
  exit 1
fi

/home/tsinghua/LayerEvo/scripts/score_spreadsheetbench_run.sh "$RUN_TAG" "$SPLITS" | tail -2

# Stop the per-conversation kernels this run created.  The harness cleans its
# held-out evaluation kernels, but generation kernels stay alive, so a
# 184-task pool leaves one running container per task behind and a long
# evolution line accumulates them until the host runs out of resources.
docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
echo "leftover kernels: $(docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | wc -l) | disk: $(df -h / | tail -1 | awk '{print $4}') free" | tee -a "$LOG"

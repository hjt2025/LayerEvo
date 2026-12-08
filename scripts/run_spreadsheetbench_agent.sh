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
#
# A run is only scored when it is complete AND the kernel service stayed
# healthy: when that service fails, every later turn returns a canned
# execution error, so the run silently loses output workbooks and its score
# measures the outage rather than the agent.
set -euo pipefail
export PATH="$PATH:/home/tsinghua/anaconda3/bin:/usr/local/bin:/usr/bin:/bin"

RUN_TAG=${1:?usage: run_spreadsheetbench_agent.sh <run-tag> [extra inference args...]}
shift
# --tools-dir installs L1 helper modules into the dataset directory, which the
# executor container mounts at /mnt/data; the harness itself has no such flag.
TOOLS_DIR=""
PASSTHRU=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--tools-dir" ]; then TOOLS_DIR=$2; shift 2; continue; fi
  PASSTHRU+=("$1"); shift
done
set -- "${PASSTHRU[@]+"${PASSTHRU[@]}"}"
SPLITS=${SPLITS:-/home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_v3_verified/splits.json}
# Dataset layout differs between releases; these default to
# SpreadsheetBench-Verified (one init/golden case per problem).
DATASET=${DATASET:-spreadsheetbench_verified_400}
INPUT_NAME=${INPUT_NAME:-'{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'}
TEST_CASES=${TEST_CASES:-1}
# Model binding defaults to the local qwen server; the DeepSeek line overrides
# these with its paratera endpoint.  ``DISABLE_THINKING`` is the served qwen's
# switch that keeps responses to executable code.
MODEL=${MODEL:-qwen3.5-4b}
PROVIDER=${PROVIDER:-openai}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
MAX_TOKENS=${MAX_TOKENS:-4096}
CONCURRENCY=${CONCURRENCY:-12}
DISABLE_THINKING=${DISABLE_THINKING:-1}
BASE=/home/tsinghua/LayerEvo/.external/SpreadsheetBench
PY=/home/tsinghua/LayerEvo/.venv/bin/python
LOG=/home/tsinghua/LayerEvo/runs/sb_${RUN_TAG}.log
CONV_LOG=$BASE/inference/outputs/conv_multi_react_exec_${RUN_TAG}.jsonl
EXEC_URL=${EXEC_URL:-http://127.0.0.1:8081/execute}
EXEC_API_CONTAINER=${EXEC_API_CONTAINER:-layerevo-spreadsheetbench-api}
CONV_ID_PREFIX=${CONV_ID_PREFIX:-spreadsheetbench-deepseek}
RUNNER_LOCK=${RUNNER_LOCK:-/tmp/layerevo-sb-runner.lock}
#: Baseline runs show 1-2 service errors per 184 tasks; 5% is far above that
#: and far below the ~20-80% seen while the gateway was broken.
MAX_SERVICE_ERRORS_PCT=${MAX_SERVICE_ERRORS_PCT:-5}
MAX_SERVICE_REPAIR_CYCLES=${MAX_SERVICE_REPAIR_CYCLES:-5}

# One runner at a time.  Two runners on one run tag interleave their writes into
# a single conversation log (a 712-task pool came out as 712 lines only after a
# 1171-line pass had been rewritten), and two concurrent pools starve the shared
# kernel service; either way both runs measure the collision, not the agent.
# The lock is taken before any cleanup or health check, because those touch the
# service that another run may be using.
exec 9>"$RUNNER_LOCK"
if ! flock -w "${RUNNER_WAIT_SECONDS:-0}" 9; then
  echo "ABORT: another benchmark runner already holds $RUNNER_LOCK" | tee -a "$LOG"
  exit 4
fi

if [ "$PROVIDER" = "openai" ]; then
  set -a
  . /home/tsinghua/.layerevo/paratera.env
  set +a
fi

# A few problems ship no input workbook at all (task 408-39 in the Verified
# release); no arm can run them, and counting them as missing conversations made
# the completeness gate refuse to score otherwise complete runs.
IDS=$($PY - "$SPLITS" "$BASE/data/$DATASET" <<'PYEOF'
import json, os, sys
splits_path, dataset_path = sys.argv[1], sys.argv[2]
splits = json.load(open(splits_path))
dataset = {str(row["id"]): row for row in json.load(open(f"{dataset_path}/dataset.json"))}
usable, skipped = [], []
for task_id in splits["evolve"]:
    row = dataset.get(str(task_id))
    folder = f"{dataset_path}/{row['spreadsheet_path']}" if row else ""
    names = os.listdir(folder) if folder and os.path.isdir(folder) else []
    has_input = any(
        name.endswith(".xlsx") and "golden" not in name.lower() and "answer" not in name.lower()
        for name in names
    )
    (usable if has_input else skipped).append(str(task_id))
if skipped:
    print(f"skipping {len(skipped)} tasks with no input workbook: {','.join(skipped)}", file=sys.stderr)
print(",".join(usable))
PYEOF
)
EXPECTED=$(echo "$IDS" | tr ',' '\n' | wc -l)
echo "run tag: $RUN_TAG | tasks: $EXPECTED | extra args: $*" | tee -a "$LOG"

# Create output directories as the host user before execution kernels write files.
# Older runs may have a root-owned directory, which prevents host-side retries
# from removing stale workbooks even though Docker can write new ones.
OUTPUT_DIR="$BASE/data/$DATASET/outputs/multi_react_exec_${RUN_TAG}"
mkdir -p "$OUTPUT_DIR"
if [ ! -w "$OUTPUT_DIR" ]; then
  docker run --rm --user 0 --entrypoint python \
    -v "$OUTPUT_DIR:/repair" layerevo/spreadsheetbench-api:latest \
    -c 'import os,sys; os.chown("/repair",int(sys.argv[1]),int(sys.argv[2]))' "$(id -u)" "$(id -g)"
fi

exec_healthy() {
  # The probe conversation lives inside the experiment's namespace so the
  # cleanup collects its kernel, and it carries the run tag because the kernel
  # service remembers every convid it has seen: reusing one whose container was
  # already removed fails and would look like an outage.  A single slow reply is
  # likewise not evidence of an outage, so probe more than once before
  # restarting anything (a restart kills live kernels).
  local attempt convid response
  for attempt in 1 2 3; do
    convid="${CONV_ID_PREFIX}-health-$RUN_TAG-$BASHPID-$attempt-$(date +%s%N)"
    response=$(curl -s -m 60 -X POST "$EXEC_URL" -H 'Content-Type: application/json' \
      -d "{\"convid\":\"$convid\",\"code\":\"print(1)\"}" || true)
    curl -s -m 15 -X POST "${EXEC_URL%/execute}/cleanup" \
      -H 'Content-Type: application/json' -d "{\"convid\":\"$convid\"}" >/dev/null || true
    if echo "$response" | grep -q '"result"'; then
      return 0
    fi
    sleep 15
  done
  return 1
}

# Clean up on every exit path: a run that refuses to score used to leave one
# live container per task behind, and the pile-up is what degrades the service.
cleanup_kernels() {
  docker ps -aq --filter "name=conv-${CONV_ID_PREFIX}" | xargs -r docker rm -f >/dev/null 2>&1 || true
}
trap cleanup_kernels EXIT

# Start from a clean host and a live kernel service.
docker ps -aq --filter "name=conv-${CONV_ID_PREFIX}" | xargs -r docker rm -f >/dev/null 2>&1 || true
if ! exec_healthy; then
  echo "kernel service unhealthy before start; restarting it once" | tee -a "$LOG"
  docker restart "$EXEC_API_CONTAINER" >/dev/null 2>&1 || true
  sleep 20
  exec_healthy || { echo "ABORT: kernel service still unhealthy" | tee -a "$LOG"; exit 3; }
fi

cd "$BASE/inference"
if [ -n "$TOOLS_DIR" ] && [ -d "$TOOLS_DIR" ]; then
  mkdir -p "$BASE/data/$DATASET/tools"
  find "$TOOLS_DIR" -maxdepth 1 -name '*.py' -type f -exec cp {} "$BASE/data/$DATASET/tools/" \;
  echo "installed helper modules: $(ls "$BASE/data/$DATASET/tools" | wc -l)" | tee -a "$LOG"
fi
# Conversations whose turns hit the kernel service failure path record the
# outage rather than the agent's program.  Dropping them from the log (with
# their stale workbooks) makes the next --resume pass regenerate exactly those
# tasks, which is far cheaper than re-running the whole pool.
repair_service_errors() {
  $PY - "$CONV_LOG" "$BASE/data/$DATASET/outputs/multi_react_exec_${RUN_TAG}" <<'PYEOF'
import glob, json, os, shutil, sys
log_path, outdir = sys.argv[1], sys.argv[2]
keep, dropped, failures = [], [], []
for line in open(log_path, encoding='utf-8'):
    if not line.strip():
        continue
    record = json.loads(line)
    turns = record["conversation"]
    if any("Error occur when running code." in message
           for index, message in enumerate(turns) if index % 2 == 0):
        dropped.append(str(record["id"]))
        failures.append(line)
    else:
        keep.append(line)
with open(log_path, 'w', encoding='utf-8') as fp:
    fp.writelines(keep)
if failures:
    with open(log_path + '.service_errors.jsonl', 'a', encoding='utf-8') as fp:
        fp.writelines(failures)
for task_id in dropped:
    for index in (1, 2, 3):
        path = os.path.join(outdir, f'{index}_{task_id}_output.xlsx')
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)
print(len(dropped))
PYEOF
}

conv_stats() {
  $PY - "$CONV_LOG" <<'PYEOF'
import json, sys
ids, lines = set(), 0
try:
    handle = open(sys.argv[1], encoding='utf-8')
except FileNotFoundError:
    print("0 0")
    raise SystemExit
with handle as fp:
    for line in fp:
        if line.strip():
            lines += 1
            ids.add(json.loads(line)["id"])
print(len(ids), lines)
PYEOF
}

for cycle in $(seq 1 "$MAX_SERVICE_REPAIR_CYCLES"); do
  for attempt in 1 2 3 4; do
    $PY inference_multiple.py \
      --model "$MODEL" --provider "$PROVIDER" --base_url "$BASE_URL" \
      --setting react_exec --dataset "$DATASET" \
      --input-name "$INPUT_NAME" --test-cases "$TEST_CASES" \
      --code_exec_url "$EXEC_URL" --conv_id "$CONV_ID_PREFIX" \
      --max_turn_num 5 --max_tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" --resume \
      $([ "$DISABLE_THINKING" = "1" ] && echo --disable_thinking) \
      $([ "$PROVIDER" = "openai" ] && echo --api_key "${API_KEY:-EMPTY}") \
      --run-tag "$RUN_TAG" --task-ids "$IDS" "$@" >> "$LOG" 2>&1 || true
    read -r UNIQUE DONE <<<"$(conv_stats)"
    echo "attempt $attempt: $DONE lines / $UNIQUE unique of $EXPECTED conversations" | tee -a "$LOG"
    [ "$UNIQUE" -ge "$EXPECTED" ] && break
    sleep $((attempt * 60))
  done

  read -r UNIQUE DONE <<<"$(conv_stats)"
  if [ "$UNIQUE" -lt "$EXPECTED" ]; then
    echo "INCOMPLETE: $DONE lines / $UNIQUE unique of $EXPECTED after retries; not scoring" | tee -a "$LOG"
    exit 1
  fi

  # Count conversations whose turns hit the kernel service failure path rather
  # than an error in the agent's own program.
  SERVICE_ERRORS=$($PY - "$CONV_LOG" <<'PYEOF'
import json, sys
hits = 0
for line in open(sys.argv[1]):
    if not line.strip():
        continue
    record = json.loads(line)
    turns = record["conversation"]
    if any("Error occur when running code." in message for index, message in enumerate(turns) if index % 2 == 0):
        hits += 1
print(hits)
PYEOF
)
  echo "cycle $cycle: kernel-service errors: $SERVICE_ERRORS/$DONE conversations" | tee -a "$LOG"
  if [ $((SERVICE_ERRORS * 100)) -le $((MAX_SERVICE_ERRORS_PCT * DONE)) ]; then
    break
  fi
  if [ "$cycle" -ge "$MAX_SERVICE_REPAIR_CYCLES" ]; then
    echo "INVALID: kernel service failed during this run; not scoring and not promoting" | tee -a "$LOG"
    exit 2
  fi
  DROPPED=$(repair_service_errors)
  echo "cycle $cycle: dropped $DROPPED conversations for a repair pass" | tee -a "$LOG"
  # The API keeps a conversation-to-kernel map in memory. Its containers may
  # already be gone after a failed request or cleanup, so retries under the
  # same conversation IDs need a fresh API process to clear stale entries.
  docker restart "$EXEC_API_CONTAINER" >/dev/null
  sleep 10
  exec_healthy || { echo "ABORT: kernel service unhealthy after restart" | tee -a "$LOG"; exit 3; }
done

/home/tsinghua/LayerEvo/scripts/score_spreadsheetbench_run.sh "$RUN_TAG" "$SPLITS" | tail -2

# Stop the per-conversation kernels this run created.  The harness cleans its
# held-out evaluation kernels, but generation kernels stay alive, so a
# 184-task pool leaves one running container per task behind and a long
# evolution line accumulates them until the host runs out of resources.
docker ps -aq --filter "name=conv-${CONV_ID_PREFIX}" | xargs -r docker rm -f >/dev/null 2>&1 || true
echo "leftover kernels: $(docker ps -aq --filter "name=conv-${CONV_ID_PREFIX}" | wc -l) | disk: $(df -h / | tail -1 | awk '{print $4}') free" | tee -a "$LOG"

#!/usr/bin/env bash
# Train one LoCoMo L3 batch, then serve the resulting adapter with vLLM.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
TRAIN_PYTHON=${LOCOMO_TRAIN_PYTHON:-/home/tsinghua/.venvs/layerevo-train/bin/python}
BASE_MODEL=""
ROLL=""
TRAIN_SPLIT=""
OUTPUT=""
PARENT=""
PROMPT=""
MAX_STEPS=0
ADAPTER_MODEL=locomo-l3

while (($#)); do
  case "$1" in
    --base-model) BASE_MODEL=$2; shift 2 ;;
    --roll) ROLL=$2; shift 2 ;;
    --train-split) TRAIN_SPLIT=$2; shift 2 ;;
    --output) OUTPUT=$2; shift 2 ;;
    --parent-adapter) PARENT=$2; shift 2 ;;
    --prompt-append) PROMPT=$2; shift 2 ;;
    --max-steps) MAX_STEPS=$2; shift 2 ;;
    --adapter-model) ADAPTER_MODEL=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z $ROLL || -z $TRAIN_SPLIT || -z $OUTPUT || -z $BASE_MODEL || -z $PROMPT ]]; then
  echo "missing required LoCoMo L3 training argument" >&2
  exit 2
fi
if [[ $BASE_MODEL != /* ]]; then BASE_MODEL="$REPO/$BASE_MODEL"; fi

stop_service() {
  # vLLM and training share one GPU on the remote host. Stop only its server.
  for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do
    kill "$pid" 2>/dev/null || true
  done
  for _ in $(seq 1 60); do
    if [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]]; then
      break
    fi
    sleep 2
  done
}
stop_service

restore_service() {
  stop_service
  if [[ -n $PARENT && -f $PARENT/adapter_config.json ]]; then
    "$REPO/scripts/start_vllm_qwen.sh" "$BASE_MODEL" qwen3.5-4b \
      --enable-lora --max-lora-rank 8 --lora-modules "$ADAPTER_MODEL=$PARENT"
  else
    "$REPO/scripts/start_vllm_qwen.sh" "$BASE_MODEL" qwen3.5-4b
  fi
}
trap restore_service ERR

if [[ ! -f $OUTPUT/adapter_config.json ]]; then
  cd "$REPO"
  cmd=("$TRAIN_PYTHON" -m benchmarks.locomo.train_lora
    --roll "$ROLL" --train-split "$TRAIN_SPLIT" --output "$OUTPUT" --base-model "$BASE_MODEL"
    --prompt-append "$PROMPT" --max-steps "$MAX_STEPS")
  if [[ -n $PARENT ]]; then cmd+=(--parent-adapter "$PARENT"); fi
  "${cmd[@]}"
fi

"$REPO/scripts/start_vllm_qwen.sh" "$BASE_MODEL" qwen3.5-4b \
  --enable-lora --max-lora-rank 8 --lora-modules "$ADAPTER_MODEL=$OUTPUT"
"$REPO/.venv/bin/python" - "$ADAPTER_MODEL" <<'PY'
import sys
from openai import OpenAI

model = sys.argv[1]
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
if model not in {item.id for item in client.models.list().data}:
    raise SystemExit(f"trained adapter is not served: {model}")
response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Reply OK."}],
    max_tokens=32,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(f"L3 adapter served: {model}, completion={response.id}")
PY
trap - ERR

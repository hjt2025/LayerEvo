#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
VERL_ENV=${VERL_ENV:-$HOME/.venvs/layerevo-verl}
BASE_MODEL=${1:?base model required}
ADAPTER=${2:-}
PORT=${VLLM_PORT:-18084}
SERVED_MODEL=${SERVED_MODEL_NAME:-verl-base}
export CUDA_HOME="$REPO/.cuda-toolkit"
export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
export PATH="$VERL_ENV/bin:$CUDA_HOME/bin:$REPO/runs/toolchain:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
lora_flags=()
if [[ -n "$ADAPTER" ]]; then
    lora_flags=(--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules "verl-final=$ADAPTER")
fi
exec "$VERL_ENV/bin/vllm" serve "$BASE_MODEL" \
    --host 127.0.0.1 --port "$PORT" --served-model-name "$SERVED_MODEL" \
    --dtype bfloat16 --max-model-len 32768 --enforce-eager \
    --gpu-memory-utilization 0.85 --max-num-seqs 24 \
    --limit-mm-per-prompt '{"image":0,"video":0}' "${lora_flags[@]}"

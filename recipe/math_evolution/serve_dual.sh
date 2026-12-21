#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
VENV=$HOME/.venvs/layerevo-verl
PORT=${1:?port required}
ADAPTER=${2:-}
TOOLS=${3:-}
export CUDA_HOME="$REPO/.cuda-toolkit"
export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
export PATH="$VENV/bin:$CUDA_HOME/bin:$REPO/runs/toolchain:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
flags=(--served-model-name qwen3.5-4b qwen35-raw)
eager_flags=()
if [[ -n "$ADAPTER" ]]; then
 flags=(--served-model-name qwen35-raw --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules "qwen3.5-4b=$ADAPTER")
 eager_flags=(--enforce-eager)
fi
if [[ "${LAYEREVO_ENFORCE_EAGER:-0}" == "1" ]]; then
 eager_flags=(--enforce-eager)
fi
if [[ "$TOOLS" == tools ]]; then
 flags+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder)
fi
exec "$VENV/bin/vllm" serve "$REPO/.models/Qwen3.5-4B" \
 --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --max-model-len ${LAYEREVO_MAX_MODEL_LEN:-32768} \
 "${eager_flags[@]}" --reasoning-parser qwen3 --gpu-memory-utilization 0.85 \
 --max-num-seqs 24 --limit-mm-per-prompt '{"image":0,"video":0}' "${flags[@]}"

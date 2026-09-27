#!/usr/bin/env bash
# Serve Qwen3.5-4B for the evolution runs (OpenAI-compatible, port 8000).
#
# Four things this box needs, each learned the hard way:
#   1. CUDA_HOME must point at the repo's toolkit, otherwise vLLM raises
#      "Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist".
#   2. The venv's ninja must be on PATH; it is installed there but not exported,
#      and vLLM's JIT build dies with "No such file or directory: 'ninja'".
#   3. The host compiler must be GCC 14 (from the same toolkit), not the
#      GCC 16 in .toolchain: nvcc refuses anything newer than 15 when flashinfer
#      compiles its sampling kernels.
#   4. LD_LIBRARY_PATH must include the toolkit's lib, because those kernels are
#      linked against its libstdc++ (GLIBCXX_3.4.32) and the system one is older.
#
# usage: start_vllm_qwen.sh [model-dir] [served-name] [extra vllm serve args...]
#   defaults to Qwen3.5-4B as qwen3.5-4b; pass e.g.
#   start_vllm_qwen.sh .models/Qwen3-4B qwen3-4b
set -euo pipefail

REPO=/home/tsinghua/LayerEvo
TOOLKIT=$REPO/.cuda-toolkit
MODEL_DIR=${1:-$REPO/.models/Qwen3.5-4B}
SERVED_NAME=${2:-qwen3.5-4b}
[ $# -gt 0 ] && shift
[ $# -gt 0 ] && shift
LOG=$REPO/runs/vllm_${SERVED_NAME//./_}.log
PIDFILE=$REPO/runs/vllm.pid

serving() {
  # A real completion, so a server that is listed but broken does not pass.
  # Thinking is disabled because a reasoning model spends a 16-token budget on
  # hidden reasoning and returns no content at all.
  "$REPO/.venv/bin/python" - "$SERVED_NAME" <<'PYSERVING' 2>/dev/null
import sys
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
# Any successful completion with the right model id counts as ready: a thinking
# model can legitimately answer a short probe with empty content, and treating
# that as "not serving" left the caller waiting forever.
listed = {m.id for m in client.models.list().data}
if sys.argv[1] not in listed:
    raise SystemExit(1)
client.chat.completions.create(
    model=sys.argv[1], max_tokens=64,
    messages=[{"role": "user", "content": "reply ok"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print("RESPONDED")
PYSERVING
}

if serving | grep -qiE "ok|responded"; then
  echo "$SERVED_NAME is already serving on 127.0.0.1:8000"
  exit 0
fi

# A different model on the port would collide with the new server, and starting
# while the old one still holds the GPU fails on memory.  Stop the old server
# and wait for the device to actually be free before launching.
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do
  kill "$pid" 2>/dev/null || true
done
for _ in $(seq 1 30); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
    break
  fi
  sleep 2
done

export CUDA_HOME=$TOOLKIT
export CC=$TOOLKIT/bin/x86_64-conda-linux-gnu-gcc
export CXX=$TOOLKIT/bin/x86_64-conda-linux-gnu-g++
export LD_LIBRARY_PATH=$TOOLKIT/lib:${LD_LIBRARY_PATH:-}
export PATH=$REPO/.venv/bin:$TOOLKIT/bin:$REPO/runs/toolchain:$PATH

setsid nohup "$REPO/.venv/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 32768 \
  --enforce-eager --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --gpu-memory-utilization 0.85 --max-num-seqs 64 \
  "$@" > "$LOG" 2>&1 < /dev/null &
# Without the ``&`` this script waits for the server it just started, so the
# readiness loop below never runs and the caller blocks forever on a healthy
# server (observed as a ten-hour stall in the qwen3-4b phase).
echo $! > "$PIDFILE"

for _ in $(seq 1 60); do
  if serving | grep -qiE "ok|responded"; then
    echo "$SERVED_NAME serving on 127.0.0.1:8000 (log: $LOG)"
    exit 0
  fi
  sleep 5
done
echo "vLLM did not come up within 5 minutes; see $LOG" >&2
exit 1

#!/usr/bin/env bash
# Single-node multi-GPU LayerEvo v7 full-pipeline runner (3-tier L2 gating: off / wf_top2 / wf_040).
# Usage: bash scripts/run_v7_single_node.sh <benchmark> [static|dynamic] [extra v7_run.py flags...]
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
unset LAYEREVO_PROTOCOL_VERSION || true

BENCHMARK=${1:?Usage: run_v7_single_node.sh <benchmark> [static|dynamic] [extra flags]}
shift
L2_TIMING=""
if [[ $# -gt 0 && ( "$1" == "static" || "$1" == "dynamic" ) ]]; then
  L2_TIMING="$1"
  shift
fi

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${LAYEREVO_VERL_ENV:-$HOME/.venvs/layerevo-verl}
PY="$VENV/bin/python"

if [[ -z "$L2_TIMING" ]]; then
  case "$BENCHMARK" in
    docvqa|livemathematicianbench|searchqa) L2_TIMING=static ;;
    alfworld|officeqa|spreadsheetbench) L2_TIMING=dynamic ;;
    *) echo "Unknown benchmark: $BENCHMARK" >&2; exit 2 ;;
  esac
fi

NGPUS=${LAYEREVO_V5_WORLD_SIZE:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}
GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR==1{gsub(/ /, "", $0); v=$0} END{print v+0}')
IS_H20=0
if [[ "${GPU_MEM_MIB:-0}" -ge 90000 ]]; then
  IS_H20=1
fi

MODEL_PATH=${LAYEREVO_MODEL_PATH:-$REPO/.models/Qwen3.5-4B}
SEED=${LAYEREVO_V7_SEED:-42}
RUN_ROOT=${LAYEREVO_V7_RUN_ROOT:-$REPO/runs/v7_runs_48k}
OUT_DIR="$RUN_ROOT/$BENCHMARK"
mkdir -p "$OUT_DIR" "$RUN_ROOT/logs"

DEFAULT_EAGER=0
case "$BENCHMARK" in
  searchqa)
    DEFAULT_CONC=$((24 * NGPUS))
    DEFAULT_ACT_OFFLOAD=0
    DEFAULT_ROLLOUT_SEQS=48
    DEFAULT_ROLLOUT_MEM=0.72
    ;;
  docvqa)
    DEFAULT_CONC=$((8 * NGPUS))
    DEFAULT_ACT_OFFLOAD=0
    DEFAULT_ROLLOUT_SEQS=24
    DEFAULT_ROLLOUT_MEM=0.65
    DEFAULT_EAGER=1
    ;;
  officeqa)
    DEFAULT_CONC=$((16 * NGPUS))
    DEFAULT_ACT_OFFLOAD=0
    DEFAULT_ROLLOUT_SEQS=32
    DEFAULT_ROLLOUT_MEM=0.68
    ;;
  spreadsheetbench)
    DEFAULT_CONC=$((16 * NGPUS))
    DEFAULT_ACT_OFFLOAD=0
    DEFAULT_ROLLOUT_SEQS=32
    DEFAULT_ROLLOUT_MEM=0.68
    ;;
  *)
    DEFAULT_CONC=$((20 * NGPUS))
    DEFAULT_ACT_OFFLOAD=0
    DEFAULT_ROLLOUT_SEQS=32
    DEFAULT_ROLLOUT_MEM=0.68
    ;;
esac

if [[ "$IS_H20" -eq 1 ]]; then
  DEFAULT_PACK_TRAIN=65536
  DEFAULT_PACK_INFER=98304
  DEFAULT_BATCHED_TOKENS=32768
else
  DEFAULT_PACK_TRAIN=52428
  DEFAULT_PACK_INFER=81920
  DEFAULT_BATCHED_TOKENS=16384
fi

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LAYEREVO_DATA_ROOT="$REPO"
export LAYEREVO_MODEL_PATH="$MODEL_PATH"
export LAYEREVO_L1_IMPLEMENTATION="${LAYEREVO_L1_IMPLEMENTATION:-v6.1}"
export LAYEREVO_LORA_EXCLUDE_MODULES="${LAYEREVO_LORA_EXCLUDE_MODULES:-.*visual.*}"
export LAYEREVO_V7_SEED="$SEED"
export LAYEREVO_V7_RUN_ROOT="$RUN_ROOT"
export LAYEREVO_V7_L2_TIMING="$L2_TIMING"
export LAYEREVO_V5_SINGLE_NODE=1
export LAYEREVO_V5_WORLD_SIZE="$NGPUS"
export LAYEREVO_V5_MANAGE_LOCAL_VLLM=1
export LAYEREVO_V5_MANAGE_DUAL_VLLM=0
export LAYEREVO_LOCAL_VLLM_PROXY_PORT="${LAYEREVO_LOCAL_VLLM_PROXY_PORT:-28102}"
export LAYEREVO_LOCAL_VLLM_ENFORCE_EAGER="${LAYEREVO_LOCAL_VLLM_ENFORCE_EAGER:-0}"
export LAYEREVO_LOCAL_VLLM_START_TIMEOUT="${LAYEREVO_LOCAL_VLLM_START_TIMEOUT:-900}"
export LAYEREVO_LOCAL_VLLM_HEALTH_TIMEOUT="${LAYEREVO_LOCAL_VLLM_HEALTH_TIMEOUT:-900}"
export LAYEREVO_V5_ENFORCE_EAGER="${LAYEREVO_V5_ENFORCE_EAGER:-$DEFAULT_EAGER}"
export LAYEREVO_V5_VLLM_BASE="http://127.0.0.1:${LAYEREVO_LOCAL_VLLM_PROXY_PORT}/v1"
export LAYEREVO_V7_REFLECTION_BASE="http://127.0.0.1:${LAYEREVO_LOCAL_VLLM_PROXY_PORT}/v1"
export LAYEREVO_V5_REFLECTION_BASE="$LAYEREVO_V7_REFLECTION_BASE"
export LAYEREVO_EMBEDDING_ENDPOINT="${LAYEREVO_EMBEDDING_ENDPOINT:-http://127.0.0.1:28197/v1/embeddings}"
export LAYEREVO_VERL_EMBEDDING_ENDPOINT="${LAYEREVO_VERL_EMBEDDING_ENDPOINT:-$LAYEREVO_EMBEDDING_ENDPOINT}"
export LAYEREVO_V5_CONCURRENCY="${LAYEREVO_V5_CONCURRENCY:-$DEFAULT_CONC}"
export LAYEREVO_V5_REFLECTION_CONCURRENCY="${LAYEREVO_V5_REFLECTION_CONCURRENCY:-64}"
export LAYEREVO_V7_BRANCH_WORKERS="${LAYEREVO_V7_BRANCH_WORKERS:-2}"
export LAYEREVO_V5_ACTIVATION_OFFLOAD="${LAYEREVO_V5_ACTIVATION_OFFLOAD:-$DEFAULT_ACT_OFFLOAD}"
export LAYEREVO_V5_ROLLOUT_GPU_MEM_UTIL="${LAYEREVO_V5_ROLLOUT_GPU_MEM_UTIL:-$DEFAULT_ROLLOUT_MEM}"
export LAYEREVO_V5_ROLLOUT_MAX_NUM_SEQS="${LAYEREVO_V5_ROLLOUT_MAX_NUM_SEQS:-$DEFAULT_ROLLOUT_SEQS}"
export LAYEREVO_V5_ROLLOUT_MAX_BATCHED_TOKENS="${LAYEREVO_V5_ROLLOUT_MAX_BATCHED_TOKENS:-$DEFAULT_BATCHED_TOKENS}"
export LAYEREVO_DENSE_PACK_TRAIN_TOKENS="${LAYEREVO_DENSE_PACK_TRAIN_TOKENS:-$DEFAULT_PACK_TRAIN}"
export LAYEREVO_DENSE_PACK_INFER_TOKENS="${LAYEREVO_DENSE_PACK_INFER_TOKENS:-$DEFAULT_PACK_INFER}"
export LAYEREVO_DENSE_PACK_MAX_PAD_RATIO="${LAYEREVO_DENSE_PACK_MAX_PAD_RATIO:-1.25}"
export OFFICEQA_MAX_TOOL_TURNS="${OFFICEQA_MAX_TOOL_TURNS:-40}"
export SPREADSHEET_EXEC_PYTHON="${SPREADSHEET_EXEC_PYTHON:-$PY}"
EMB_DEVICE="${LAYEREVO_EMB_DEVICE:-cuda}"

# Ensure embedding proxy is healthy (GPU BF16 replicas by default; set LAYEREVO_EMB_DEVICE=cpu to force CPU)
if ! curl -sf http://127.0.0.1:28197/health | grep -q '"healthy": true'; then
  echo "Starting ${NGPUS} embedding replicas (device=${EMB_DEVICE}) behind embedding_proxy..."
  EPS=()
  for i in $(seq 0 $((NGPUS - 1))); do
    port=$((28200 + i))
    dev_arg="cpu"
    if [[ "$EMB_DEVICE" == "cuda" ]]; then
      dev_arg="cuda:${i}"
    fi
    setsid "$PY" -u -m recipe.agent_benchmarks.embedding_server \
      --model "$REPO/.models/Qwen3-Embedding-0.6B" --port "$port" --device "$dev_arg" \
      </dev/null >"$RUN_ROOT/logs/emb_${port}.log" 2>&1 &
    EPS+=("http://127.0.0.1:${port}")
  done
  setsid "$PY" -u -m recipe.agent_benchmarks.embedding_proxy \
    --endpoints "${EPS[@]}" --ports 28196 28197 \
    </dev/null >"$RUN_ROOT/logs/emb_proxy.log" 2>&1 &
  for _ in $(seq 1 90); do
    if curl -sf http://127.0.0.1:28197/health | grep -q '"healthy": true'; then break; fi
    sleep 1
  done
fi

cat <<JSON > "$OUT_DIR/hardware_tuning.json"
{
  "version": "v7",
  "benchmark": "$BENCHMARK",
  "seed": $LAYEREVO_V7_SEED,
  "base_model": "$LAYEREVO_MODEL_PATH",
  "l1_implementation": "$LAYEREVO_L1_IMPLEMENTATION",
  "l2_policy": "wf3_gating (off / wf_top2 / wf_040)",
  "l2_timing": "$L2_TIMING",
  "no_test_at_1": true,
  "world_size": $NGPUS,
  "single_node": true,
  "embedding_device": "$EMB_DEVICE",
  "inference_concurrency": $LAYEREVO_V5_CONCURRENCY,
  "reflection_concurrency": $LAYEREVO_V5_REFLECTION_CONCURRENCY,
  "parallel_branch_workers": $LAYEREVO_V7_BRANCH_WORKERS,
  "activation_offload": $LAYEREVO_V5_ACTIVATION_OFFLOAD,
  "enforce_eager": $LAYEREVO_V5_ENFORCE_EAGER,
  "rollout_gpu_memory_utilization": $LAYEREVO_V5_ROLLOUT_GPU_MEM_UTIL,
  "rollout_max_num_seqs": $LAYEREVO_V5_ROLLOUT_MAX_NUM_SEQS,
  "rollout_max_batched_tokens": $LAYEREVO_V5_ROLLOUT_MAX_BATCHED_TOKENS,
  "dense_pack_train_tokens": $LAYEREVO_DENSE_PACK_TRAIN_TOKENS,
  "dense_pack_infer_tokens": $LAYEREVO_DENSE_PACK_INFER_TOKENS
}
JSON

cd "$REPO"
"$PY" -u -m recipe.agent_benchmarks.v7_run \
  --benchmark "$BENCHMARK" \
  --output "$OUT_DIR" \
  --l2-timing "$L2_TIMING" \
  --prepare-only

exec "$PY" -u -m recipe.agent_benchmarks.v7_run \
  --benchmark "$BENCHMARK" \
  --output "$OUT_DIR" \
  --l2-timing "$L2_TIMING" \
  "$@"

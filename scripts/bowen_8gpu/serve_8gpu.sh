#!/usr/bin/env bash
# Start a self-contained single-node multi-GPU vLLM + Embedding + Proxy cluster
# for 8xH100 / 8xA100 servers (no SSH tunnels, no systemd, no external APIs).
#
# Usage:
#   bash scripts/bowen_8gpu/serve_8gpu.sh [--gpus 8] [--adapter /abs/path/to/lora]
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
VLLM_BIN=${VLLM_BIN:-$(command -v vllm || echo "$REPO/.venv/bin/vllm")}
PYTHON_BIN=${PYTHON_BIN:-$REPO/.venv/bin/python}
MODEL_PATH=${LAYEREVO_MODEL_PATH:-$REPO/.models/Qwen3.5-4B}
EMBED_MODEL_PATH=${LAYEREVO_EMBED_MODEL_PATH:-$REPO/.models/Qwen3-Embedding-0.6B}
STATE_DIR=${BOWEN_CLUSTER_DIR:-$REPO/runs/bowen_8gpu_cluster}
NUM_GPUS=${BOWEN_NUM_GPUS:-8}
ADAPTER=""
START_EMBEDDING=${BOWEN_START_EMBEDDING:-1}
ADMISSION_LIMIT=${BOWEN_ADMISSION_LIMIT:-192}
LONG_ADMISSION_LIMIT=${BOWEN_LONG_ADMISSION_LIMIT:-8}
BASE_PORT=18100

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) NUM_GPUS="$2"; shift 2 ;;
        --adapter) ADAPTER="$2"; shift 2 ;;
        --no-embedding) START_EMBEDDING=0; shift ;;
        --admission-limit) ADMISSION_LIMIT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$STATE_DIR" "$HOME/.config/layerevo"

# Stop any prior cluster managed by this script
if [[ -f "$STATE_DIR/pids.env" ]]; then
    bash "$REPO/scripts/bowen_8gpu/stop_8gpu.sh" || true
fi

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "ERROR: Base model directory not found: $MODEL_PATH" >&2
    echo "Set LAYEREVO_MODEL_PATH or download Qwen/Qwen3.5-4B into $REPO/.models/Qwen3.5-4B" >&2
    exit 1
fi

# Configure admission & concurrency limits for 8xH100 / 8xA100
cat > "$HOME/.config/layerevo/inference_admission.json" <<JSON
{"limit": ${ADMISSION_LIMIT}}
JSON
cat > "$STATE_DIR/long_admission.json" <<JSON
{"limit": ${LONG_ADMISSION_LIMIT}}
JSON
cat > "$HOME/.config/layerevo/concurrency.json" <<JSON
{"reflection": 32, "officeqa": 32, "spreadsheetbench": 64, "alfworld": 64, "long_reflection": ${LONG_ADMISSION_LIMIT}}
JSON

# Disable external cloud / paid API configs if absent (keep self-contained)
EXTRA_CFG="$STATE_DIR/no_extra_replicas.json"
SUPP_CFG="$STATE_DIR/no_supplement.json"
echo '{"enabled": false, "replicas": []}' > "$EXTRA_CFG"
echo '{"enabled": false}' > "$SUPP_CFG"

PIDS=()
ENDPOINTS=()

echo "[serve_8gpu] Launching ${NUM_GPUS} local vLLM replicas for Qwen3.5-4B (adapter='${ADAPTER:-none}')..."
for ((i = 0; i < NUM_GPUS; i++)); do
    PORT=$((BASE_PORT + i))
    ENDPOINTS+=("http://127.0.0.1:${PORT}")
    UTIL="0.88"
    # Reserve ~10% headroom on last GPU when co-locating Qwen3-Embedding-0.6B (~1.5 GB)
    if [[ "$START_EMBEDDING" == "1" && "$i" -eq $((NUM_GPUS - 1)) ]]; then
        UTIL="0.78"
    fi
    ADAPTER_FLAGS=(--served-model-name qwen3.5-4b qwen35-raw)
    if [[ -n "$ADAPTER" ]]; then
        ADAPTER_FLAGS=(--served-model-name qwen35-raw --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules "qwen3.5-4b=${ADAPTER}")
    fi
    CUDA_VISIBLE_DEVICES="$i" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
        nohup "$VLLM_BIN" serve "$MODEL_PATH" \
        "${ADAPTER_FLAGS[@]}" \
        --host 127.0.0.1 --port "$PORT" \
        --dtype bfloat16 --max-model-len 131072 \
        --reasoning-parser qwen3 \
        --enable-auto-tool-choice --tool-call-parser qwen3_coder \
        --enable-prefix-caching \
        --gpu-memory-utilization "$UTIL" --max-num-seqs 64 \
        > "$STATE_DIR/vllm_gpu${i}.log" 2>&1 &
    PIDS+=("$!")
done

if [[ "$START_EMBEDDING" == "1" && -d "$EMBED_MODEL_PATH" ]]; then
    EMBED_GPU=$((NUM_GPUS - 1))
    echo "[serve_8gpu] Launching Qwen3-Embedding-0.6B on GPU ${EMBED_GPU} (:28196)..."
    CUDA_VISIBLE_DEVICES="$EMBED_GPU" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
        nohup "$VLLM_BIN" serve "$EMBED_MODEL_PATH" \
        --served-model-name Qwen3-Embedding-0.6B \
        --host 127.0.0.1 --port 28196 \
        --dtype bfloat16 --gpu-memory-utilization 0.12 --max-model-len 8192 \
        > "$STATE_DIR/vllm_embedding.log" 2>&1 &
    PIDS+=("$!")
elif [[ "$START_EMBEDDING" == "1" ]]; then
    echo "[serve_8gpu] WARN: Embedding model not found at $EMBED_MODEL_PATH; skipping :28196 (needed only for v2.7/v2.7.1/v2.8)."
fi

# Launch 32K actor proxy (:18092) with prefix-affinity routing across all local GPUs
echo "[serve_8gpu] Launching 32K actor proxy (:18092) and 128K reflection proxy (:28094)..."
TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    nohup "$PYTHON_BIN" -m recipe.math_evolution.dual_proxy \
    --port 18092 --endpoints "${ENDPOINTS[@]}" \
    --replica-config "$EXTRA_CFG" --supplement-config "$SUPP_CFG" \
    --admission-config "$HOME/.config/layerevo/inference_admission.json" \
    --max-context-tokens 32768 --optional-gpu-timeout 1200 \
    > "$STATE_DIR/proxy_18092.log" 2>&1 &
PIDS+=("$!")

# Launch 128K long-context reflection proxy (:28094) for v2.2/v2.3/v2.4
TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
    nohup "$PYTHON_BIN" -m recipe.math_evolution.dual_proxy \
    --port 28094 --endpoints "${ENDPOINTS[@]}" \
    --replica-config "$EXTRA_CFG" --supplement-config "$SUPP_CFG" \
    --admission-config "$STATE_DIR/long_admission.json" \
    --max-context-tokens 131072 --optional-gpu-timeout 1200 \
    > "$STATE_DIR/proxy_28094.log" 2>&1 &
PIDS+=("$!")

printf 'PIDS=(%s)\n' "${PIDS[*]}" > "$STATE_DIR/pids.env"

echo "[serve_8gpu] Waiting for all ${NUM_GPUS} vLLM replicas + proxies to become healthy..."
for ((attempt = 1; attempt <= 180; attempt++)); do
    all_ok=1
    for ((i = 0; i < NUM_GPUS; i++)); do
        PORT=$((BASE_PORT + i))
        if ! curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            all_ok=0
            break
        fi
    done
    if [[ "$all_ok" == "1" ]] && curl -fsS --max-time 2 "http://127.0.0.1:18092/v1/models" >/dev/null 2>&1; then
        echo "[serve_8gpu] ALL ${NUM_GPUS} GPUs + :18092 + :28094 READY!"
        if [[ "$START_EMBEDDING" == "1" && -d "$EMBED_MODEL_PATH" ]]; then
            for ((e = 1; e <= 60; e++)); do
                if curl -fsS --max-time 2 "http://127.0.0.1:28196/health" >/dev/null 2>&1; then
                    echo "[serve_8gpu] Embedding :28196 READY!"
                    break
                fi
                sleep 2
            done
        fi
        exit 0
    fi
    sleep 3
done

echo "ERROR: Cluster did not become healthy within timeout. Check logs in $STATE_DIR" >&2
exit 1

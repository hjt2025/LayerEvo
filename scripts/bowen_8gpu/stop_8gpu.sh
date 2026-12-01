#!/usr/bin/env bash
# Cleanly stop the single-node multi-GPU vLLM + Proxy cluster started by serve_8gpu.sh.
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
STATE_DIR=${BOWEN_CLUSTER_DIR:-$REPO/runs/bowen_8gpu_cluster}

if [[ ! -f "$STATE_DIR/pids.env" ]]; then
    echo "[stop_8gpu] No active pids.env in $STATE_DIR"
    exit 0
fi

# shellcheck disable=SC1090
source "$STATE_DIR/pids.env"
for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
    fi
done

sleep 3
for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" 2>/dev/null || true
    fi
done

rm -f "$STATE_DIR/pids.env"
echo "[stop_8gpu] Cluster stopped and GPUs released."

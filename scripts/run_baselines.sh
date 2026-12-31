#!/usr/bin/env bash
# Single-node multi-GPU launcher for isolated external skill baselines
# (WikiSkill, SkillOpt, Trace2Skill) under the exact same unified protocol as LayerEvo.
# Usage:
#   bash scripts/run_baselines.sh --benchmarks alfworld,officeqa --methods wikiskill,skillopt,trace2skill
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${LAYEREVO_PYTHON:-$(if [[ -n "${LAYEREVO_VERL_ENV:-}" && -x "$LAYEREVO_VERL_ENV/bin/python" ]]; then echo "$LAYEREVO_VERL_ENV/bin/python"; else command -v python3; fi)}

NGPUS=${LAYEREVO_WORLD_SIZE:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LAYEREVO_DATA_ROOT="${LAYEREVO_DATA_ROOT:-$REPO}"
export LAYEREVO_MODEL_PATH="${LAYEREVO_MODEL_PATH:-$REPO/.models/Qwen3.5-4B}"
export LAYEREVO_WORLD_SIZE="$NGPUS"
export LAYEREVO_LOCAL_VLLM_PROXY_PORT="${LAYEREVO_LOCAL_VLLM_PROXY_PORT:-28102}"
export LAYEREVO_VLLM_BASE="http://127.0.0.1:${LAYEREVO_LOCAL_VLLM_PROXY_PORT}/v1"
export OFFICEQA_MAX_TOOL_TURNS="${OFFICEQA_MAX_TOOL_TURNS:-40}"
export SPREADSHEET_EXEC_PYTHON="${SPREADSHEET_EXEC_PYTHON:-$PY}"

cd "$REPO"
exec "$PY" -u -m baselines.runner --manage-pool "$@"

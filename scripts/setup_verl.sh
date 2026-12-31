#!/usr/bin/env bash
# Optional external download and setup script for VERL (used by LayerEvo L3 GRPO RL).
# VERL is intentionally NOT vendored in this repository; run this script to fetch
# upstream verl into .external/verl and apply LayerEvo's compatibility patch.
#
# Usage:
#   bash scripts/setup_verl.sh                  # clone + patch into .external/verl
#   bash scripts/setup_verl.sh --install        # also install Python dependencies via pip/uv
set -euo pipefail

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VERL_REPO=${VERL_REPO:-https://github.com/verl-project/verl.git}
VERL_REF=${VERL_REF:-v0.9.1}
VERL_SOURCE=${VERL_SOURCE:-$REPO/.external/verl}
PATCH_FILE="$REPO/layerevo/l3/patches/qwen_position_ids.patch"
DO_INSTALL=0

for arg in "$@"; do
  case "$arg" in
    --install) DO_INSTALL=1 ;;
    -h|--help)
      echo "Usage: bash scripts/setup_verl.sh [--install]"
      echo "Environment variables:"
      echo "  VERL_REPO    Upstream git URL (default: https://github.com/verl-project/verl.git)"
      echo "  VERL_REF     Git tag/branch/commit (default: v0.9.1)"
      echo "  VERL_SOURCE  Target checkout directory (default: .external/verl)"
      echo "  VERL_ENV     Optional target virtualenv directory when using --install"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$(dirname "$VERL_SOURCE")"
if [[ ! -d "$VERL_SOURCE/.git" ]]; then
  echo "[setup_verl] Cloning $VERL_REPO ($VERL_REF) -> $VERL_SOURCE"
  git clone --depth 1 --branch "$VERL_REF" "$VERL_REPO" "$VERL_SOURCE"
else
  echo "[setup_verl] Using existing VERL checkout at $VERL_SOURCE"
fi

if [[ -f "$PATCH_FILE" ]]; then
  if git -C "$VERL_SOURCE" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
    echo "[setup_verl] Compatibility patch already applied."
  else
    echo "[setup_verl] Applying compatibility patch: $PATCH_FILE"
    git -C "$VERL_SOURCE" apply "$PATCH_FILE"
  fi
fi

if [[ "$DO_INSTALL" -eq 1 ]]; then
  PY=${PYTHON:-$(command -v python3)}
  if [[ -n "${VERL_ENV:-}" ]]; then
    if [[ ! -x "$VERL_ENV/bin/python" ]]; then
      "$PY" -m venv "$VERL_ENV"
    fi
    PY="$VERL_ENV/bin/python"
  fi
  if command -v uv >/dev/null 2>&1 && [[ -f "$VERL_SOURCE/uv.lock" && -n "${VERL_ENV:-}" ]]; then
    echo "[setup_verl] Installing VERL dependencies with uv into $VERL_ENV"
    export UV_PROJECT_ENVIRONMENT="$VERL_ENV"
    (cd "$VERL_SOURCE" && uv sync --frozen --extra vllm)
    uv pip install --python "$PY" -e "$REPO[rl,serving,alfworld]"
  else
    echo "[setup_verl] Installing VERL (editable) and LayerEvo RL dependencies with pip ($PY)"
    "$PY" -m pip install --no-deps -e "$VERL_SOURCE"
    "$PY" -m pip install -e "$REPO[rl,serving]"
  fi
fi

echo "[setup_verl] Done. VERL source is ready at $VERL_SOURCE"

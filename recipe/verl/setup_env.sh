#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
VERL_SOURCE=${VERL_SOURCE:-$REPO/.external/verl}
VERL_ENV=${VERL_ENV:-$HOME/.venvs/layerevo-verl}
UV=${UV:-$HOME/.venvs/layerevo-verl-tools/bin/uv}
PYTHON=${PYTHON:-$HOME/anaconda3/bin/python3.12}
if [[ ! -f "$VERL_SOURCE/uv.lock" ]]; then
    git clone --depth 1 --branch v0.9.1 https://github.com/verl-project/verl.git "$VERL_SOURCE"
fi
export UV_PROJECT_ENVIRONMENT="$VERL_ENV" UV_HTTP_TIMEOUT=120 UV_LINK_MODE=hardlink
cd "$VERL_SOURCE"
# The v0.9.1 fsdp extra references a missing upstream FlashAttention wheel.
# Use SDPA, without padding removal, and install its other training dependencies.
"$UV" sync --frozen --extra vllm --python "$PYTHON"
"$UV" pip install --python "$VERL_ENV/bin/python" \
    'flash-linear-attention==0.5.2' 'liger-kernel==0.8.4' 'cupy-cuda13x==14.0.1' \
    'trl==0.27.0' 'openpyxl==3.1.5' 'numpy==2.3.5' anthropic nvtx
"$UV" pip check --python "$VERL_ENV/bin/python"
cd "$REPO"
"$VERL_ENV/bin/python" -m recipe.verl.preflight

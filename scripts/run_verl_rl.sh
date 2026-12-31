#!/usr/bin/env bash
# Single-node multi-GPU LayerEvo L3 GRPO launcher (VERL V1 + FSDP2 + vLLM + FlashAttention 2).
# Requires VERL installed in Python or fetched via: bash scripts/setup_verl.sh
# Usage: bash scripts/run_verl_rl.sh /abs/path/to/verl_job_dir [Hydra overrides...]
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${LAYEREVO_PYTHON:-$(if [[ -n "${LAYEREVO_VERL_ENV:-}" && -x "$LAYEREVO_VERL_ENV/bin/python" ]]; then echo "$LAYEREVO_VERL_ENV/bin/python"; else command -v python3; fi)}
ROOT=${1:?Usage: run_verl_rl.sh /abs/path/to/verl_job_dir [Hydra overrides...]}
shift || true

cd "$REPO"
mkdir -p "$ROOT/checkpoints"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
VERL_SOURCE=${VERL_SOURCE:-$REPO/.external/verl}
if [[ -d "$VERL_SOURCE" ]]; then
  export PYTHONPATH="$REPO:$VERL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
fi

if ! "$PY" -c "import verl" >/dev/null 2>&1; then
  echo "ERROR: 'verl' is not installed or available at $VERL_SOURCE." >&2
  echo "Run: bash scripts/setup_verl.sh [--install]" >&2
  exit 1
fi

"$PY" -m layerevo.l3.prepare --config "$ROOT/config.json" --output "$ROOT" > "$ROOT/prepare.log"

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=1

"$PY" -m verl.trainer.main_ppo \
  --config-path "$ROOT" --config-name "train" "$@"

"$PY" - "$ROOT" <<'EXPORT'
from pathlib import Path
import json
import sys
from layerevo.l3.after_train import check_finished
from layerevo.l3.export_adapter import export_adapter

root = Path(sys.argv[1])
source = json.loads((root / 'config.json').read_text())
expected = source.get('stop_after_step', source.get('total_training_steps', 57))
check_finished(root, expected, {'ActiveState': 'inactive', 'Result': 'success', 'ExecMainStatus': '0'})
try:
    export_adapter(
        root / f'checkpoints/global_step_{expected}/actor',
        root / f'boundary_export_{expected}' if source.get('stop_after_step') else root / 'final_export',
        source['base_model'],
        exclude_modules=source.get('lora_exclude_modules', '.*visual.*'),
    )
except RuntimeError as error:
    if 'All LoRA B weights are zero' not in str(error) or source.get('initial_adapter'):
        raise
    (root / 'no_update.json').write_text(
        json.dumps({'step': expected, 'reason': 'No effective LoRA update; all B tensors remain zero'}) + '\n'
    )
EXPORT

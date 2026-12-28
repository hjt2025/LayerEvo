#!/usr/bin/env bash
# Single-node multi-GPU LayerEvo v5 GRPO launcher (VERL V1 + vLLM + FlashAttention 2).
# Calls recipe.verl.v5_prepare (never v4 prepare), runs verl.trainer.main_ppo, and exports LoRA.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
VERL_ENV=${VERL_ENV:-$HOME/.venvs/layerevo-verl}
ROOT=${1:?Usage: run_v5_single_node.sh /abs/path/to/verl_job_dir [Hydra overrides...]}
shift || true

cd "$REPO"
mkdir -p "$ROOT/checkpoints"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$REPO/.external/verl" ]]; then
    export PYTHONPATH="$REPO:$REPO/.external/verl${PYTHONPATH:+:$PYTHONPATH}"
fi

"$VERL_ENV/bin/python" -m recipe.verl.v5_prepare --config "$ROOT/config.json" --output "$ROOT" > "$ROOT/prepare.log"

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=1

"$VERL_ENV/bin/python" -m verl.trainer.main_ppo \
    --config-path "$ROOT" --config-name "train" "$@"

"$VERL_ENV/bin/python" - "$ROOT" <<'EXPORT'
from pathlib import Path
import json
import sys
from recipe.verl.after_train import check_finished
from recipe.verl.export_adapter import export_adapter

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

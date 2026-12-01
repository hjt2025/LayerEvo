#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PARENT_PYTHON=${PARENT_PYTHON:-$REPO/.venv/bin/python}
GRPO_ENV=${GRPO_ENV:-$HOME/.venvs/layerevo-grpo}
"$PARENT_PYTHON" -m venv "$GRPO_ENV"
# Reuse the installed CUDA stack without modifying the SFT/inference environment.
"$GRPO_ENV/bin/python" - "$PARENT_PYTHON" <<'PY'
import pathlib,subprocess,sys,sysconfig
parent_site=subprocess.check_output([sys.argv[1],'-c','import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip()
(pathlib.Path(sysconfig.get_paths()['purelib'])/'layerevo_parent_runtime.pth').write_text(parent_site+'\n')
PY
"$GRPO_ENV/bin/python" -m pip install -r "$REPO/recipe/trl/requirements.txt"
"$GRPO_ENV/bin/python" - <<'PY'
import importlib.metadata as m,json,torch
from trl import GRPOTrainer,GRPOConfig
from peft import LoraConfig
print(json.dumps({'packages':{p:m.version(p) for p in ['torch','transformers','trl','peft','accelerate','bitsandbytes','datasets']},'cuda_available':torch.cuda.is_available()},indent=2))
PY

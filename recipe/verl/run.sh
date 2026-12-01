#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
VERL_ENV=${VERL_ENV:-$HOME/.venvs/layerevo-verl}
CONFIG=${1:?Usage: run.sh /absolute/path/train.yaml [Hydra overrides]}
shift
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-enp3s0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-enp3s0} PYTHONUNBUFFERED=1
if [[ -x "$REPO/.toolchain/bin/x86_64-conda-linux-gnu-gcc" ]]; then
    export CC=${CC:-$REPO/.toolchain/bin/x86_64-conda-linux-gnu-gcc}
fi
export VLLM_USE_V1=1
cd "$REPO"
exec "$VERL_ENV/bin/python" -m verl.trainer.main_ppo \
    --config-path "$(dirname -- "$CONFIG")" --config-name "$(basename -- "$CONFIG" .yaml)" "$@"

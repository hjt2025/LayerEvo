#!/usr/bin/env bash
set -euo pipefail
VERL_ENV=${VERL_ENV:-$HOME/.venvs/layerevo-verl}
ROLE=${1:?Usage: ray_node.sh head|worker [head IP]}
HEAD_IP=${2:-219.223.187.24}
HEAD_PORT=${RAY_HEAD_PORT:-6391}
DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8266}
OBJECT_PORT=${RAY_OBJECT_PORT:-8391}
NODE_PORT=${RAY_NODE_PORT:-8392}
WORKER_MIN=${RAY_WORKER_MIN:-24100}
WORKER_MAX=${RAY_WORKER_MAX:-24199}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-enp3s0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-enp3s0}
export PYTHONPATH="/home/tsinghua/LayerEvo${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$ROLE" == head ]]; then
    exec "$VERL_ENV/bin/ray" start --head --node-ip-address="$HEAD_IP" --port="$HEAD_PORT" \
        --dashboard-host=127.0.0.1 --dashboard-port="$DASHBOARD_PORT" --num-gpus=1 --num-cpus=8 \
        --object-manager-port="$OBJECT_PORT" --node-manager-port="$NODE_PORT" \
        --min-worker-port="$WORKER_MIN" --max-worker-port="$WORKER_MAX" --disable-usage-stats --block
elif [[ "$ROLE" == worker ]]; then
    exec "$VERL_ENV/bin/ray" start --address="$HEAD_IP:$HEAD_PORT" --num-gpus=1 --num-cpus=8 \
        --object-manager-port="$OBJECT_PORT" --node-manager-port="$NODE_PORT" \
        --min-worker-port="$WORKER_MIN" --max-worker-port="$WORKER_MAX" --disable-usage-stats --block
else
    echo 'Role must be head or worker' >&2
    exit 2
fi

#!/usr/bin/env bash
set -euo pipefail
cd /home/tsinghua/LayerEvo
exec /home/tsinghua/.venvs/layerevo-grpo/bin/python -m benchmarks.spreadsheetbench.grpo.train "$@"

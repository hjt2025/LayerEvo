#!/usr/bin/env bash
set -euo pipefail
cd /home/tsinghua/LayerEvo
exec 7>/tmp/layerevo-qwenflash5-train-evaluate.lock
flock -n 7 || exit 4
state() {
 .venv/bin/python - "$1" "$2" <<'STATE'
import json,sys
from pathlib import Path
Path('runs/spreadsheetbench_qwenflash_roundbudget_strict5/training_status.json').write_text(json.dumps({'stage':sys.argv[1],'arm':sys.argv[2]},indent=2)+'\n')
STATE
}
for arm in from_zero after_l1x3; do
 state training "$arm"
 /bin/bash "benchmarks/spreadsheetbench/train_qwenflash5_${arm}.sh"
done
for arm in from_zero after_l1x3; do
 state evaluating "$arm"
 /bin/bash "benchmarks/spreadsheetbench/run_qwenflash5_${arm}.sh"
done
state complete both

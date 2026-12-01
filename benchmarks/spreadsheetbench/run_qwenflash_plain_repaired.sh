#!/usr/bin/env bash
set -euo pipefail
cd /home/tsinghua/LayerEvo
exec 7>/tmp/layerevo-qwenflash-plain-repaired.lock
flock -n 7 || exit 4
ROOT=/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014
mkdir -p "$ROOT"
state() {
 .venv/bin/python - "$ROOT" "$1" "$2" <<'STATE'
import json,sys
from pathlib import Path
(Path(sys.argv[1])/'pipeline_status.json').write_text(json.dumps({'stage':sys.argv[2],'arm':sys.argv[3]},indent=2)+'\n')
STATE
}
state teacher both
.venv/bin/python -m benchmarks.spreadsheetbench.run_qwenflash_distillation --prepare-only --repaired-only --root "$ROOT"
for arm in from_zero after_l1x3; do
 state training "$arm"
 bash "benchmarks/spreadsheetbench/train_qwenflash_plain_repaired_${arm}.sh"
done
state evaluating both
bash benchmarks/spreadsheetbench/run_qwenflash_plain_repaired_evaluate.sh
state complete both

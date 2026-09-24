#!/usr/bin/env bash
# Recalculate one SpreadsheetBench run's workbooks and score it.
#
# The code-exec container writes workbooks as root, so LibreOffice cannot edit
# them in place: they are recalculated on copies and moved back.  Recalculation
# is required before scoring because agents that write formulas produce files
# whose cached values only exist after a spreadsheet application opens them.
#
# usage: score_spreadsheetbench_run.sh <run-tag> [task-ids-json]
set -euo pipefail

RUN_TAG=${1:?usage: score_spreadsheetbench_run.sh <run-tag> [task-ids-json]}
SPLITS=${2:-/home/tsinghua/LayerEvo/runs/spreadsheetbench_deepseek_v2/splits.json}
BASE=/home/tsinghua/LayerEvo/.external/SpreadsheetBench
PY=/home/tsinghua/LayerEvo/.venv/bin/python
SRC=$BASE/data/sample_data_200/outputs/multi_react_exec_$RUN_TAG

IDS=$($PY -c "import json;d=json.load(open('$SPLITS'));print(','.join(map(str,d['evolve'])))")

WORK=$(mktemp -d /tmp/sb_recalc.XXXXXX)
mkdir -p "$WORK/recalc" "$WORK/originals"
cp "$SRC"/*.xlsx "$WORK/recalc/"

cd "$BASE/evaluation"
$PY open_spreadsheet.py --dir_path "$WORK/recalc" | tail -1
mv "$SRC"/*.xlsx "$WORK/originals/"
cp "$WORK/recalc"/*.xlsx "$SRC/"
$PY evaluation.py --model DeepSeek-V4.1-Flash --setting react_exec --dataset sample_data_200 \
  --run-tag "$RUN_TAG" --task-ids "$IDS" | tail -1

echo "eval written: $BASE/outputs/eval_react_exec_$RUN_TAG.json"
echo "pre-recalc copies kept in: $WORK/originals"

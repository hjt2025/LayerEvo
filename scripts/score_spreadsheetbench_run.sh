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
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SPLITS=${2:-$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json}
# Dataset layout differs between releases; these default to
# SpreadsheetBench-Verified (one init/golden case per problem).
DATASET=${DATASET:-spreadsheetbench_verified_400}
GOLDEN_NAME=${GOLDEN_NAME:-'{idx}_{id}_golden.xlsx,golden.xlsx'}
TEST_CASES=${TEST_CASES:-1}
BASE=$REPO/.external/SpreadsheetBench
PY=$REPO/.venv/bin/python
SRC=$BASE/data/$DATASET/outputs/multi_react_exec_$RUN_TAG

IDS=$($PY -c "import json;d=json.load(open('$SPLITS'));print(','.join(map(str,d['evolve'])))")

WORK=$(mktemp -d /tmp/sb_recalc.XXXXXX)
mkdir -p "$WORK/recalc" "$WORK/originals"
# Only regular files: an agent occasionally creates a *directory* named like its
# output workbook, and a glob copy would abort the whole scoring pass on it.
find "$SRC" -maxdepth 1 -name '*.xlsx' -type f -exec cp {} "$WORK/recalc/" \;

cd "$BASE/evaluation"
$PY open_spreadsheet.py --dir_path "$WORK/recalc" | tail -1
find "$SRC" -maxdepth 1 -name '*.xlsx' -type f -exec mv {} "$WORK/originals/" \;
find "$WORK/recalc" -maxdepth 1 -name '*.xlsx' -type f -exec cp {} "$SRC/" \;
# Ground truth lives beside the dataset (data/<dataset>_gt) rather than inside it,
# because the dataset directory is what the agent container mounts.
GOLDEN_ROOT=""
[ -d "$BASE/data/${DATASET}_gt" ] && GOLDEN_ROOT="$BASE/data/${DATASET}_gt"
$PY evaluation.py --model "${MODEL:-qwen3.5-4b}" --setting react_exec --dataset "$DATASET" \
  --golden-root "$GOLDEN_ROOT" \
  --golden-name "$GOLDEN_NAME" --test-cases "$TEST_CASES" \
  --run-tag "$RUN_TAG" --task-ids "$IDS" | tail -1

echo "eval written: $BASE/outputs/eval_react_exec_$RUN_TAG.json"
echo "pre-recalc copies kept in: $WORK/originals"

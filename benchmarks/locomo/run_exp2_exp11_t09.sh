#!/usr/bin/env bash
# LoCoMo analogues of SpreadsheetBench #2 and #11; both sample at temperature 0.9.
set -Eeuo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PYTHON="$REPO/.venv/bin/python"
DATA="$REPO/runs/locomo_1540_seed2026_grouped"
ROOT="$DATA/experiments/exp2_exp11_t09"
BASELINE="$ROOT/baseline_train_t09.jsonl"
mkdir -p "$ROOT"
cd "$REPO"
export OPENAI_API_BASE=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=dummy
export LITELLM_LOG=ERROR

phase() { echo "[$(date -Is)] $*" | tee -a "$ROOT/status.log"; }
trap 'phase "FAILED at line $LINENO (exit $?)"' ERR

phase "roll 154 evolution questions at QA temperature 0.9"
"$PYTHON" -u benchmarks/locomo/run_eval.py \
  --compressor light-memory --direct-qa --model openai/qwen3.5-4b \
  --data-path "$DATA/evolution.json" --output "$BASELINE" --resume \
  --persist-dir "$ROOT/memory_train" --top-k 5 --retrieval-context-chars 50000 \
  --qa-max-tokens 256 --qa-temperature 0.9 --half-life 9999 --no-org --workers 4 \
  > "$ROOT/baseline_train.log" 2>&1
"$PYTHON" - "$BASELINE" <<'PY'
import sys
from pathlib import Path
from benchmarks.locomo.evolve import _rows
_rows(Path(sys.argv[1]), 154)
PY

for arm in exp2_frozen exp11_roll_epoch; do
  if [[ $arm == exp2_frozen ]]; then mode=frozen_baseline; else mode=roll_per_epoch; fi
  phase "$arm evolution: $mode, 3 epochs x 3 batches x 16, L1 only"
  mkdir -p "$ROOT/$arm"
  "$PYTHON" -u benchmarks/locomo/evolve.py \
    --train "$DATA/evolution.json" --baseline "$BASELINE" \
    --outdir "$ROOT/$arm/evolution" --memory-dir "$ROOT/memory_train" \
    --epochs 3 --max-batches 3 --batch-size 16 --trajectory-mode "$mode" \
    --layer-schedule L1,L1,L1 --seed-base 6000 --temperature 0.9 \
    --qa-temperature 0.9 --workers 4 \
    > "$ROOT/$arm/evolution.log" 2>&1
  phase "$arm evolution complete"
done

# Both rule sets are frozen before the held-out JSON is opened.
for arm in exp2_frozen exp11_roll_epoch; do
  phase "$arm held-out evaluation: 1386 questions at QA temperature 0.9"
  reuse=()
  if [[ $arm == exp11_roll_epoch ]]; then
    reuse=(--baseline-results "$ROOT/exp2_frozen/heldout/baseline.jsonl")
  fi
  "$PYTHON" -u benchmarks/locomo/run_heldout.py \
    --heldout "$DATA/heldout.json" --evolution-dir "$ROOT/$arm/evolution" \
    --outdir "$ROOT/$arm/heldout" --qa-temperature 0.9 --workers 4 \
    "${reuse[@]}" > "$ROOT/$arm/heldout.log" 2>&1
  "$PYTHON" benchmarks/locomo/score_official.py --result-dir "$ROOT/$arm/heldout" \
    > "$ROOT/$arm/official_score.log" 2>&1
  phase "$arm complete"
done
phase "ALL_COMPLETE"

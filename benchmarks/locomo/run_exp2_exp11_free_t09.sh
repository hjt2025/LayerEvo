#!/usr/bin/env bash
# Re-run the #2 and #11 LoCoMo trajectory protocols with model-routed L1/L2/L3.
set -Eeuo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PYTHON="$REPO/.venv/bin/python"
DATA="$REPO/runs/locomo_1540_seed2026_grouped"
PRIOR="$DATA/experiments/exp2_exp11_t09"
ROOT="$DATA/experiments/exp2_exp11_free_t09"
BASELINE="$PRIOR/baseline_train_t09.jsonl"
HELDOUT_BASELINE="$PRIOR/exp2_frozen/heldout/baseline.jsonl"
mkdir -p "$ROOT"
cd "$REPO"
export OPENAI_API_BASE=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=dummy
export LITELLM_LOG=ERROR

phase() { echo "[$(date -Is)] $*" | tee -a "$ROOT/status.log"; }
trap 'phase "FAILED at line $LINENO (exit $?)"' ERR

"$PYTHON" - "$BASELINE" "$HELDOUT_BASELINE" <<'PY'
import sys
from pathlib import Path
from benchmarks.locomo.evolve import _rows
_rows(Path(sys.argv[1]), 154)
_rows(Path(sys.argv[2]), 1386)
PY

for arm in exp2_frozen exp11_roll_epoch; do
  if [[ $arm == exp2_frozen ]]; then mode=frozen_baseline; else mode=roll_per_epoch; fi
  phase "$arm evolution: $mode, model-routed L1/L2/L3, 3 epochs x 3 batches x 16"
  mkdir -p "$ROOT/$arm"
  "$PYTHON" -u benchmarks/locomo/evolve.py \
    --train "$DATA/evolution.json" --baseline "$BASELINE" \
    --outdir "$ROOT/$arm/evolution" --memory-dir "$ROOT/memory_train" \
    --epochs 3 --max-batches 3 --batch-size 16 --trajectory-mode "$mode" \
    --seed-base 6000 --temperature 0.9 --qa-temperature 0.9 --workers 4 \
    --l3-trainer "$REPO/scripts/locomo_l3_train_and_serve.sh" \
    --l3-base-model "$REPO/.models/Qwen3.5-4B" \
    > "$ROOT/$arm/evolution.log" 2>&1
  phase "$arm evolution complete"
done

serve_arm_adapter() {
  local arm=$1 adapter
  adapter=$("$PYTHON" - "$ROOT/$arm/evolution/rules.json" <<'PY'
import json, sys
from pathlib import Path
rules=json.loads(Path(sys.argv[1]).read_text())
print(next((rule["patch"]["adapter"] for rule in reversed(rules)
            if rule["layer"] == "L3"), ""))
PY
)
  [[ -z $adapter ]] && return 0
  phase "$arm serving final L3 adapter"
  for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do
    kill "$pid" 2>/dev/null || true
  done
  for _ in $(seq 1 60); do
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) ]] && break
    sleep 2
  done
  "$REPO/scripts/start_vllm_qwen.sh" "$REPO/.models/Qwen3.5-4B" qwen3.5-4b \
    --enable-lora --max-lora-rank 8 --lora-modules "locomo-l3=$adapter" \
    >> "$ROOT/$arm/serve.log" 2>&1
  "$PYTHON" - <<'PY'
from openai import OpenAI
client=OpenAI(base_url="http://127.0.0.1:8000/v1",api_key="EMPTY")
assert "locomo-l3" in {item.id for item in client.models.list().data}
PY
}

# Both evolutions are complete before any held-out candidate is scored.
for arm in exp2_frozen exp11_roll_epoch; do
  serve_arm_adapter "$arm"
  phase "$arm held-out evaluation: 1386 questions at QA temperature 0.9"
  "$PYTHON" -u benchmarks/locomo/run_heldout.py \
    --heldout "$DATA/heldout.json" --evolution-dir "$ROOT/$arm/evolution" \
    --outdir "$ROOT/$arm/heldout" --qa-temperature 0.9 --workers 4 \
    --baseline-results "$HELDOUT_BASELINE" \
    > "$ROOT/$arm/heldout.log" 2>&1
  "$PYTHON" benchmarks/locomo/score_official.py --result-dir "$ROOT/$arm/heldout" \
    > "$ROOT/$arm/official_score.log" 2>&1
  phase "$arm complete"
done
phase "ALL_COMPLETE"

#!/usr/bin/env bash
# Train one L3 action on full-history 8096-token Qwen trajectories, then test it.
set -euo pipefail

REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ARM=$REPO/runs/spreadsheetbench_fixed_l3_8096
TEST_SPLITS=$REPO/runs/spreadsheetbench_fixed_l3_4096/test_splits.json
L1_RESULT=$REPO/runs/spreadsheetbench_fixed_l1_only_heldout.json
TUNNEL_PID=
REMOTE_SERVING_REPLACED=0

cleanup() {
  local status=$?
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
  if [ "$REMOTE_SERVING_REPLACED" -eq 1 ]; then
    ssh "$REMOTE" 'bash -s' <<'REMOTE_RESTORE' || true
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules locomo-l3=/home/tsinghua/LayerEvo/runs/locomo_1540_seed2026_grouped/l3_smoke/batch_adapter
REMOTE_RESTORE
  fi
  exit "$status"
}
trap cleanup EXIT

cd "$REPO"
# L1-only testing and training share the same remote GPU. The test finishes
# before this script stops the remote inference server for QLoRA.
until [ -f "$L1_RESULT" ]; do
  if ! pgrep -f '[r]un_l1_only_heldout.sh' >/dev/null; then
    echo "L1-only evaluation stopped without a result" >&2
    exit 1
  fi
  sleep 60
done
echo "L1-only held-out test complete"

$REPO/.venv/bin/python - "$ARM/data/train.jsonl" "$ARM/data" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
for limit in (7168, 6912, 6656, 6144, 5632):
    selected = [row for row in rows if row["tokens"]["total"] <= limit]
    if not selected:
        continue
    directory = Path(sys.argv[2])
    (directory / f"train_{limit}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    longest = max(selected, key=lambda row: row["tokens"]["total"])
    (directory / f"smoke_{limit}.jsonl").write_text(json.dumps(longest, ensure_ascii=False) + "\n")
    print("memory smoke candidate", limit, len(selected), longest["task_id"], longest["tokens"])
PY

ssh "$REMOTE" 'mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_8096/data /home/tsinghua/LayerEvo/benchmarks/spreadsheetbench'
scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" \
  "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
scp "$ARM"/data/train_{7168,6912,6656,6144,5632}.jsonl \
  "$ARM"/data/smoke_{7168,6912,6656,6144,5632}.jsonl \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_8096/data/"

REMOTE_SERVING_REPLACED=1
ssh "$REMOTE" 'bash -s' <<'REMOTE_TRAIN'
set -euo pipefail
cd /home/tsinghua/LayerEvo
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
  sleep 2
done
TRAIN_PY=/home/tsinghua/.venvs/layerevo-train/bin/python
ARM=runs/spreadsheetbench_fixed_l3_8096
SELECTED_LENGTH=
for length in 7168 6912 6656 6144 5632; do
  rm -rf "$ARM/smoke_adapter"
  if "$TRAIN_PY" -m benchmarks.spreadsheetbench.train_lora \
    --train "$ARM/data/smoke_${length}.jsonl" --base-model .models/Qwen3.5-4B \
    --output "$ARM/smoke_adapter" --max-length "$length" --max-steps 1 --grad-accum 1 \
    > "$ARM/smoke_${length}.log" 2>&1; then
    SELECTED_LENGTH=$length
    break
  fi
  echo "$length-token memory smoke failed; trying a shorter window"
done
[ -n "$SELECTED_LENGTH" ] || { echo "no candidate window fits GPU" >&2; exit 1; }
echo "$SELECTED_LENGTH" > "$ARM/selected_length.txt"
echo "$SELECTED_LENGTH-token window memory smoke passed"
if [ ! -f "$ARM/adapter/training_manifest.json" ]; then
  "$TRAIN_PY" -m benchmarks.spreadsheetbench.train_lora \
    --train "$ARM/data/train_${SELECTED_LENGTH}.jsonl" --base-model .models/Qwen3.5-4B \
    --output "$ARM/adapter" --max-length "$SELECTED_LENGTH" --epochs 1 --grad-accum 4 \
    > "$ARM/train.log" 2>&1
fi
echo "8096 window LoRA training complete"
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules sb-fixed-l3-8096=/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_8096/adapter
REMOTE_TRAIN

scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_8096/selected_length.txt" \
  "$ARM/selected_length.txt"

ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18003:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
$REPO/.venv/bin/python - <<'PY'
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:18003/v1", api_key="EMPTY")
assert "sb-fixed-l3-8096" in {model.id for model in client.models.list().data}
PY

SPLITS="$TEST_SPLITS" MODEL=sb-fixed-l3-8096 BASE_URL=http://127.0.0.1:18003/v1 \
  CONCURRENCY=12 "$REPO/scripts/run_spreadsheetbench_agent.sh" q-fixed-8096-l3-test

$REPO/.venv/bin/python - "$REPO" "$ARM" "$L1_RESULT" <<'PY'
import json, sys
from pathlib import Path
repo, arm, l1_result = map(Path, sys.argv[1:])
base = repo / ".external/SpreadsheetBench/outputs"
scores = {}
for name, tag in (("baseline", "q-fixed-4096-base-test"),
                  ("L3_4096", "q-fixed-4096-l3-test"),
                  ("L3_8096", "q-fixed-8096-l3-test")):
    rows = json.loads((base / f"eval_react_exec_{tag}.json").read_text())
    scores[name] = {"tasks": len(rows),
                    "hard_passes": sum(int(row.get("hard_restriction", 0)) for row in rows)}
scores["L1_only"] = json.loads(l1_result.read_text())
result = {"split": "SpreadsheetBench-Verified 200 heldout", "scores": scores,
          "data": json.loads((arm / "data/manifest.json").read_text()),
          "trained_max_length": int((arm / "selected_length.txt").read_text())}
(arm / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False))
PY

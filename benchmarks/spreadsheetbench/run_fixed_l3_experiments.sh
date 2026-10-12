#!/usr/bin/env bash
# Complete the fixed L3 and L1→L3 SpreadsheetBench comparison in the background.
set -euo pipefail

REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
L1_RULES=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v22_qwen35_l1only_t09/epoch1/batch3/strategy.md
L3=$REPO/runs/spreadsheetbench_fixed_l3_4096
L1L3=$REPO/runs/spreadsheetbench_fixed_l1l3_4096
BASE=$REPO/.external/SpreadsheetBench
L1_TAG=q-fixed-l1l3-4096-evolve-v3
REFLECT_ARGS=(--verify-success-standalone --repair-workers 4
  --reflection-provider openai --reflection-model qwen3.5-4b
  --reflection-base-url http://127.0.0.1:18001/v1)
TUNNEL_PID=
INFERENCE_TUNNEL_PID=
REMOTE_SERVING_REPLACED=0

restore_service() {
  local status=$?
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
  if [ -n "$INFERENCE_TUNNEL_PID" ]; then kill "$INFERENCE_TUNNEL_PID" 2>/dev/null || true; fi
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
trap restore_service EXIT

cd "$REPO"
mkdir -p "$L3" "$L1L3"
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18001:127.0.0.1:8000 "$REMOTE" &
INFERENCE_TUNNEL_PID=$!
sleep 3
kill -0 "$INFERENCE_TUNNEL_PID"
$REPO/.venv/bin/python - <<'PY'
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:18001/v1", api_key="EMPTY")
assert "qwen3.5-4b" in {model.id for model in client.models.list().data}
PY
# The L1 epoch is the previously generated, fixed seven-rule artifact. Its
# evolution roll is running under that rule set and is the L3 training source.
missing_runner_checks=0
until [ -f "$BASE/outputs/eval_react_exec_${L1_TAG}.json" ]; do
  if ! pgrep -f "[r]un_spreadsheetbench_agent.sh ${L1_TAG}" >/dev/null; then
    missing_runner_checks=$((missing_runner_checks + 1))
    if [ "$missing_runner_checks" -ge 5 ]; then
      echo "L1 evolution roll stopped without an evaluation" >&2
      exit 1
    fi
  else
    missing_runner_checks=0
  fi
  sleep 15
done
echo "L1 evolution roll complete"

$REPO/.venv/bin/python -m benchmarks.spreadsheetbench.build_sft \
  --conversations "$BASE/inference/outputs/conv_multi_react_exec_${L1_TAG}.jsonl" \
  --evaluation "$BASE/outputs/eval_react_exec_${L1_TAG}.json" \
  --splits "$SPLITS" --output-dir "$L1L3/data" --allow-missing-unusable \
  "${REFLECT_ARGS[@]}" > "$L1L3/repair.log" 2>&1

# The L3-only branch's reflection builder was started separately. Its manifest
# becomes final only after every eligible failed evolution task was attempted.
until $REPO/.venv/bin/python - "$L3/data/manifest.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
raise SystemExit(0 if p.exists() and json.loads(p.read_text()).get(
    "all_eligible_failures_processed") else 1)
PY
do
  if ! pgrep -f '[b]uild_sft.*conv_multi_react_exec_q-base-evolve' >/dev/null; then
    echo "L3-only repair builder stopped before completing the evolution set" >&2
    exit 1
  fi
  sleep 60
done
echo "Both verified training sets are ready"
kill "$INFERENCE_TUNNEL_PID" 2>/dev/null || true
INFERENCE_TUNNEL_PID=

ssh "$REMOTE" 'mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_4096/data /home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l1l3_4096/data /home/tsinghua/LayerEvo/benchmarks/spreadsheetbench'
scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" \
  "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
scp "$L3/data/train.jsonl" \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_4096/data/train.jsonl"
scp "$L1L3/data/train.jsonl" \
  "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l1l3_4096/data/train.jsonl"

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
for arm in spreadsheetbench_fixed_l3_4096 spreadsheetbench_fixed_l1l3_4096; do
  if [ -f "runs/$arm/adapter/training_manifest.json" ]; then
    echo "reusing completed adapter: $arm"
    continue
  fi
  "$TRAIN_PY" -m benchmarks.spreadsheetbench.train_lora \
    --train "runs/$arm/data/train.jsonl" --base-model .models/Qwen3.5-4B \
    --output "runs/$arm/adapter" --max-length 4096 --epochs 1 --grad-accum 4 \
    > "runs/$arm/train.log" 2>&1
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
  /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
  --enable-lora --max-lora-rank 8 \
  --lora-modules \
  sb-fixed-l3=/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l3_4096/adapter \
  sb-fixed-l1l3=/home/tsinghua/LayerEvo/runs/spreadsheetbench_fixed_l1l3_4096/adapter
REMOTE_TRAIN

ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18000:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
$REPO/.venv/bin/python - <<'PY'
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:18000/v1", api_key="EMPTY")
names = {model.id for model in client.models.list().data}
assert {"qwen3.5-4b", "sb-fixed-l3", "sb-fixed-l1l3"} <= names, names
PY

$REPO/.venv/bin/python - "$SPLITS" "$L3/test_splits.json" <<'PY'
import json, sys
from pathlib import Path
split = json.loads(Path(sys.argv[1]).read_text())
split["evolve"] = list(split["test"])
split["stage_role"] = "heldout_test"
Path(sys.argv[2]).write_text(json.dumps(split, indent=2) + "\n")
PY

SPLITS="$L3/test_splits.json" MODEL=qwen3.5-4b BASE_URL=http://127.0.0.1:18000/v1 \
  CONCURRENCY=12 "$REPO/scripts/run_spreadsheetbench_agent.sh" q-fixed-4096-base-test
SPLITS="$L3/test_splits.json" MODEL=sb-fixed-l3 BASE_URL=http://127.0.0.1:18000/v1 \
  CONCURRENCY=12 "$REPO/scripts/run_spreadsheetbench_agent.sh" q-fixed-4096-l3-test
SPLITS="$L3/test_splits.json" MODEL=sb-fixed-l1l3 BASE_URL=http://127.0.0.1:18000/v1 \
  CONCURRENCY=12 "$REPO/scripts/run_spreadsheetbench_agent.sh" q-fixed-4096-l1l3-test \
  --strategy-file "$L1_RULES"

$REPO/.venv/bin/python - "$L3" "$L1L3" "$BASE" "$L1_RULES" <<'PY'
import json, sys
from pathlib import Path
l3, l1l3, base, rules = map(Path, sys.argv[1:])
result = {"protocol": "SpreadsheetBench-Verified 200 evolution / 200 heldout",
          "context_length": 4096, "l1_rules": str(rules), "arms": {}}
for name, tag, data in (("baseline", "q-fixed-4096-base-test", None),
                        ("L3", "q-fixed-4096-l3-test", l3),
                        ("L1_L3", "q-fixed-4096-l1l3-test", l1l3)):
    rows = json.loads((base / "outputs" / f"eval_react_exec_{tag}.json").read_text())
    arm = {"tasks": len(rows), "hard_passes": sum(int(x.get("hard_restriction", 0)) for x in rows),
           "soft_passes": sum(sum(x.get("test_case_results", [])) for x in rows)}
    if data:
        arm["data"] = json.loads((data / "data" / "manifest.json").read_text())
    result["arms"][name] = arm
(l3 / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False))
PY

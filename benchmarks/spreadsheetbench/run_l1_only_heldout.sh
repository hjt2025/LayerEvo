#!/usr/bin/env bash
set -euo pipefail

REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
SPLITS=$REPO/runs/spreadsheetbench_fixed_l3_4096/test_splits.json
STRATEGY=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v22_qwen35_l1only_t09/epoch1/batch3/strategy.md
TAG=q-fixed-one-l1-test
TUNNEL_PID=
cleanup() {
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

cd "$REPO"
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18002:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"

SPLITS="$SPLITS" MODEL=qwen3.5-4b BASE_URL=http://127.0.0.1:18002/v1 \
  CONCURRENCY=12 "$REPO/scripts/run_spreadsheetbench_agent.sh" "$TAG" \
  --strategy-file "$STRATEGY"

$REPO/.venv/bin/python - "$REPO" "$TAG" <<'PY'
import json, sys
from pathlib import Path
repo, tag = Path(sys.argv[1]), sys.argv[2]
path = repo / ".external/SpreadsheetBench/outputs" / f"eval_react_exec_{tag}.json"
rows = json.loads(path.read_text())
result = {"tag": tag, "tasks": len(rows),
          "hard_passes": sum(int(row.get("hard_restriction", 0)) for row in rows),
          "soft_passes": sum(sum(row.get("test_case_results", [])) for row in rows)}
out = repo / "runs/spreadsheetbench_fixed_l1_only_heldout.json"
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
PY

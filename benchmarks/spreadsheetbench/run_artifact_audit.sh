#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_artifact_audit_20261011
BASE=$REPO/.external/SpreadsheetBench
EVOLVE_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/splits.json
TEST_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/analysis_v19_qwen35_roll_t09/test_splits.json
FULL_SPLITS=$REPO/runs/spreadsheetbench_deepseek_v3_verified/full912_minus_evolve.json
TUNNEL_PID=
REMOTE_CHANGED=0
MOUNT_CHANGED=0
cd "$REPO"
mkdir -p "$ROOT"
exec 8>/tmp/layerevo-artifact-audit.lock
flock -n 8 || exit 4
SOURCE_STRATEGY=$REPO/runs/spreadsheetbench_exp11_first_l1_then_l3_t1/strategy.md
STRATEGY=$ROOT/strategy.md
test -s "$SOURCE_STRATEGY"
if [ ! -s "$STRATEGY" ]; then cp "$SOURCE_STRATEGY" "$STRATEGY"; fi
echo 'waiting for current final-only evaluation before artifact audit'
while [ ! -s "$REPO/runs/spreadsheetbench_exp11_first_l1_l3_final_only_t1/epoch1/full_result.json" ] || \
 systemctl --user is-active --quiet layerevo-exp11-first-l1-l3-final-t1.service; do sleep 30; done
cleanup() {
 local status=$?
 if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null || true; fi
 if [ "$MOUNT_CHANGED" -eq 1 ]; then
  docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
  docker cp "$ROOT/api_config_before.json" layerevo-spreadsheetbench-api:/app/config.json || true
  docker restart layerevo-spreadsheetbench-api >/dev/null || true
 fi
 if [ "$REMOTE_CHANGED" -eq 1 ]; then
  ssh "$REMOTE" 'bash -s' <<'RESTORE' || true
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b \
 --enable-lora --max-lora-rank 8 \
 --lora-modules locomo-l3=/home/tsinghua/LayerEvo/runs/locomo_1540_seed2026_grouped/l3_smoke/batch_adapter
RESTORE
 fi
 exit "$status"
}
trap cleanup EXIT
mount_dataset() {
 exec 9>/tmp/layerevo-sb-runner.lock
 flock -n 9 || exit 4
 "$REPO/.venv/bin/python" - "$ROOT/api_config.json" "$BASE/data/$DATASET" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'volumes_path': sys.argv[2]}) + '\n')
PY
 MOUNT_CHANGED=1
 docker ps -aq --filter 'name=conv-spreadsheetbench-deepseek' | xargs -r docker rm -f >/dev/null 2>&1 || true
 docker cp "$ROOT/api_config.json" layerevo-spreadsheetbench-api:/app/config.json
 docker restart layerevo-spreadsheetbench-api >/dev/null
 flock -u 9
 exec 9>&-
}


if [ ! -f "$ROOT/api_config_before.json" ]; then
 docker cp layerevo-spreadsheetbench-api:/app/config.json "$ROOT/api_config_before.json"
fi
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18019:127.0.0.1:8000 "$REMOTE" &
TUNNEL_PID=$!
sleep 3
kill -0 "$TUNNEL_PID"
export BASE_URL=http://127.0.0.1:18019/v1 CONCURRENCY=24 DISABLE_THINKING=1
export MAX_SERVICE_ERRORS_PCT=0 MAX_SERVICE_REPAIR_CYCLES=5

serve_base() {
 REMOTE_CHANGED=1
 ssh "$REMOTE" 'bash -s' <<'SERVE'
set -euo pipefail
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b
SERVE
}

run_suite() {
 local suite=$1 model=$2 tag=$3 temperature=$4
 export MODEL=$model
 if [ "$suite" = full ]; then
  export DATASET=all_data_912_v0.1 INPUT_NAME='{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_answer.xlsx' TEST_CASES=3 SPLITS=$FULL_SPLITS
 else
  export DATASET=spreadsheetbench_verified_400 INPUT_NAME='{idx}_{id}_init.xlsx,initial.xlsx,{idx}_{id}_input.xlsx'
  export GOLDEN_NAME='{idx}_{id}_golden.xlsx,golden.xlsx' TEST_CASES=1
  if [ "$suite" = evolve ]; then export SPLITS=$EVOLVE_SPLITS; else export SPLITS=$TEST_SPLITS; fi
 fi
 if [ ! -s "$BASE/outputs/eval_react_exec_${tag}.json" ]; then
  mount_dataset
  "$REPO/scripts/run_spreadsheetbench_agent.sh" "$tag" --strategy-file "$STRATEGY" --temperature "$temperature"
 fi
}

score_suite() {
 local tag=$1 output=$2 phase=$3
 "$REPO/.venv/bin/python" - "$BASE/outputs/eval_react_exec_${tag}.json" "$SPLITS" "$output" "$phase" "$STRATEGY" <<'PYSCORE'
import json, sys, hashlib
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
expected = set(map(str, json.loads(Path(sys.argv[2]).read_text())['evolve']))
assert len(rows) == len(expected) and {str(r['id']) for r in rows} == expected
cases = sum(len(r['test_case_results']) for r in rows)
assert (len(rows), cases) in ((200, 200), (712, 2131))
hard = sum(int(r['hard_restriction']) for r in rows)
soft = sum(sum(r['test_case_results']) for r in rows)
result = {'tasks': len(rows), 'hard_passes': hard, 'hard_rate': hard / len(rows),
          'soft_passes': soft, 'cases': cases, 'soft_rate': soft / cases,
          'temperature': 1.0, 'thinking': False, 'concurrency': 24,
          'phase': sys.argv[4], 'supervise_intermediate_actions': False, 'l1_source': '#11 original evolution temperature 0.2, epoch1/batch3',
          'l1_strategy': sys.argv[5], 'strategy_sha256': hashlib.sha256(Path(sys.argv[5]).read_bytes()).hexdigest(),
          'input_isolation': 'private copy of readonly pristine source', 'heldout_used_for_training': False}
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PYSCORE
}

serve_final_adapter() {
 REMOTE_CHANGED=1
 ssh "$REMOTE" 'bash -s' <<'SERVE'
set -euo pipefail
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
/home/tsinghua/LayerEvo/scripts/start_vllm_qwen.sh \
 /home/tsinghua/LayerEvo/.models/Qwen3.5-4B qwen3.5-4b --enable-lora --max-lora-rank 8 \
 --lora-modules exp11-first-l1-l3-final-e1=/home/tsinghua/LayerEvo/runs/spreadsheetbench_exp11_first_l1_l3_final_only_t1/epoch1/adapter_7168
SERVE
}
for arm in baseline final_only; do
 if [ -s "$ROOT/$arm/vrf_result.json" ] && [ -s "$ROOT/$arm/full_result.json" ]; then continue; fi
 if [ "$arm" = baseline ]; then
  model=qwen3.5-4b; prefix=q-exp11-first-l1; serve_base
 else
  model=exp11-first-l1-l3-final-e1; prefix=q-exp11-first-l1-l3-final-e1; serve_final_adapter
 fi
 for suite in vrf full; do
  tag=${prefix}-${suite}-t1
  if [ -s "$ROOT/$arm/${suite}_result.json" ]; then continue; fi
  "$REPO/.venv/bin/python" - "$REPO" "$tag" "$ROOT/$arm/$suite" "$suite" <<'CLEAN'
import ast,json,sys,shutil
from pathlib import Path
repo=Path(sys.argv[1]);tag=sys.argv[2];root=Path(sys.argv[3]);suite=sys.argv[4]
root.mkdir(parents=True,exist_ok=True)
base=repo/'.external/SpreadsheetBench'
conv=base/f'inference/outputs/conv_multi_react_exec_{tag}.jsonl'
score=base/f'outputs/eval_react_exec_{tag}.json'
marker=root/'audit_ids.json'
if not marker.exists():
 rows=[json.loads(l) for l in conv.open() if l.strip()]
 scored=json.loads(score.read_text());passed={str(r['id']) for r in scored if r['hard_restriction'] or any(r['test_case_results'])}
 read_calls={'print','str','len','list','range','enumerate','iter_rows','iter_cols','values','keys','items','tuple','dict','append','extend','join','split','strip','lower','upper','get','head','to_string','isinstance','any','all','sum','max','min','sorted','reversed','set','cell','parse','load_workbook','read_excel','ExcelFile','int','float','bool','round','zip','abs','count','replace','iter','next'}
 def cannot_write(row):
  try:tree=ast.parse(row.get('solution',''))
  except SyntaxError:return True
  for n in ast.walk(tree):
   if isinstance(n,ast.Call):
    name=n.func.id if isinstance(n.func,ast.Name) else n.func.attr if isinstance(n.func,ast.Attribute) else ''
    if name not in read_calls:return False
  return True
 bad=[str(r['id']) for r in rows if str(r['id']) in passed and cannot_write(r)]
 shutil.copy2(conv,root/'conversations_before.jsonl');shutil.copy2(score,root/'evaluation_before.json')
 data='spreadsheetbench_verified_400' if suite=='vrf' else 'all_data_912_v0.1'
 output=base/f'data/{data}/outputs/multi_react_exec_{tag}'
 for task in bad:
  for i in (1,2,3):
   p=output/f'{i}_{task}_output.xlsx'
   if p.is_file():shutil.copy2(p,root/p.name)
 conv.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows if str(r['id']) not in bad))
 # The inference runner clears each pending task's outputs before its first action.
 score.unlink()
 marker.write_text(json.dumps({'rerun_ids':bad,'reason':'successful artifact without a file-writing final action','no_training':True},indent=2)+'\n')
 print('artifact audit rerun IDs',bad,flush=True)
CLEAN
  run_suite "$suite" "$model" "$tag" 1.0
  score_suite "$tag" "$ROOT/$arm/${suite}_result.json" "artifact_audit_$arm"
 done
 done
"$REPO/.venv/bin/python" - "$ROOT" <<'RECORD'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);baseline={role:json.loads((root/'baseline'/f'{role}_result.json').read_text()) for role in ('vrf','full')};candidate={role:json.loads((root/'final_only'/f'{role}_result.json').read_text()) for role in ('vrf','full')}
record={'baseline':baseline,'candidate':candidate,'original_reference':{'vrf':22,'soft':288,'hard':83},'no_training':True,'artifact_audit_complete':True}
(root/'result.json').write_text(json.dumps(record,indent=2)+'\n')
repo=Path('/home/tsinghua/LayerEvo')
for arm,target in [('baseline','spreadsheetbench_exp11_first_l1_then_l3_t1/l1'),('final_only','spreadsheetbench_exp11_first_l1_l3_final_only_t1/epoch1')]:
 for role in ('vrf','full'):
  p=repo/'runs'/target/f'{role}_result.json'
  shutil_target=root/arm/f'{role}_result.json'
  record=json.loads(shutil_target.read_text());record['artifact_audit']=str(root/arm/role/'audit_ids.json')
  p.write_text(json.dumps(record,indent=2)+'\n')
RECORD
"$REPO/.venv/bin/python" "$REPO/runs/export_results.py"
echo 'artifact audit complete'

#!/usr/bin/env bash
set -euo pipefail
REPO=/home/tsinghua/LayerEvo
REMOTE=tsinghua@219.223.185.205
ROOT=$REPO/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3
cd "$REPO"
exec 8>/tmp/layerevo-qwenflash-plain-repaired-after_l1x3.lock
flock 8
scp "$REPO/benchmarks/spreadsheetbench/train_lora.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/train_lora.py"
scp "$REPO/benchmarks/spreadsheetbench/supervision.py" "$REMOTE:/home/tsinghua/LayerEvo/benchmarks/spreadsheetbench/supervision.py"
ssh "$REMOTE" 'mkdir -p /home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3/data'
scp "$ROOT/data/train_8192.jsonl" "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3/data/"
scp "$ROOT/data_ready.json" "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3/data_ready.json"
for branch in b02; do
 read learning_rate effective_batch < <("$REPO/.venv/bin/python" - "$ROOT/branches.json" "$branch" <<'CFG'
import json,sys
c=next(x for x in json.load(open(sys.argv[1])) if x['id']==sys.argv[2]);print(c['lr'],c['effective_batch'])
CFG
 )
 REMOTE_CHANGED=1
 ssh "$REMOTE" bash -s -- "$branch" "$learning_rate" "$effective_batch" <<'TRAIN'
set -euo pipefail
cd /home/tsinghua/LayerEvo
branch=$1
learning_rate=$2
effective_batch=$3
arm=runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3/branch$branch
mkdir -p "$arm"
max_length=$(python3 - "$arm/../data_ready.json" <<'LENGTH'
import json,sys
print(json.load(open(sys.argv[1]))['max_length'])
LENGTH
)
offload_flags=()
if [ "$max_length" -gt 65536 ]; then offload_flags=(--activation-offload); fi
for pid in $(ps -eo pid,args | awk '/[v]llm serve/ {print $1}'); do kill "$pid" 2>/dev/null || true; done
for _ in $(seq 1 30); do
 [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
 sleep 2
done
if [ ! -s "$arm/adapter/training_manifest.json" ]; then
 if [ -d "$arm/adapter" ]; then mv "$arm/adapter" "$arm/incomplete_adapter_$(date +%s)"; fi
 /home/tsinghua/.venvs/layerevo-train/bin/python -m benchmarks.spreadsheetbench.train_lora \
  --train runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3/data/train_8192.jsonl \
  --base-model .models/Qwen3.5-4B --output "$arm/adapter" --max-length "$max_length" \
  --epochs 3 --batch-size 2 --grad-accum "$((effective_batch / 2))" --rank 16 --quantization nf4 \
  --max-batch-tokens 16384 --require-all-records --save-each-epoch "${offload_flags[@]}" \
  --learning-rate "$learning_rate" --lora-dropout 0 --warmup-ratio 0.05 --lr-scheduler cosine \
  > "$arm/train.log" 2>&1
fi
for epoch in 1 2 3; do test -s "$arm/adapter/epoch${epoch}/checkpoint_manifest.json"; done
TRAIN
 for epoch in 1 2 3; do
  mkdir -p "$ROOT/epoch${branch}e${epoch}"
  scp "$REMOTE:/home/tsinghua/LayerEvo/runs/spreadsheetbench_qwenflash_plain_repairedonly_20261014/after_l1x3/branch${branch}/adapter/epoch${epoch}/checkpoint_manifest.json" "$ROOT/epoch${branch}e${epoch}/checkpoint_manifest.json"
 done
done

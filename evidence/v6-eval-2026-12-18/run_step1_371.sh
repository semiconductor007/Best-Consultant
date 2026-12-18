#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/root/autodl-tmp/finservice-hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
export FINSERVE_TX_MODE=rules

PY=/root/finservice-py311/bin/python
MPY=/root/csconv-paper-metrics-20261206/env/bin/python
WORK=/root/autodl-tmp/v6-eval-1218
CODE=$WORK/code
OUT=$WORK/eval-course371
CORPUS=/root/csconv-paper-metrics-20261206/CSConv.json
CUST=/root/autodl-tmp/finservice-full-dec04/customers.jsonl
IDS=$WORK/course371_ids.json
ADAPTER=/root/autodl-tmp/v6-work/runs/dpo-v2
PAPER=/root/csconv-paper-metrics-20261206

trap 'echo $? > "$WORK/step1.exit"' EXIT
mkdir -p "$OUT/csconv/traces"

"$PY" -B - << 'PY'
import json, pathlib, shutil
ids = set(json.loads(pathlib.Path("/root/autodl-tmp/v6-eval-1218/course371_ids.json").read_text())["case_ids"])
src = pathlib.Path("/root/autodl-tmp/v6-work/eval-dpo-v2/csconv/traces")
dst = pathlib.Path("/root/autodl-tmp/v6-eval-1218/eval-course371/csconv/traces")
copied = 0
for f in sorted(src.glob("*.json")):
    if f.stem in ids and not (dst / f.name).exists():
        shutil.copy2(f, dst / f.name)
        copied += 1
print(f"Pre-seeded {copied} overlapping traces from eval-dpo-v2", flush=True)
PY

echo "=== [1/2] Running CSConv course-371 replay (V6 DPO-v2 + 3 business fixes) ==="
date -Is
cd "$CODE"
"$PY" -Bu -m evaluation.v6_eval \
  --base Qwen/Qwen3-14B \
  --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
  --adapter "$ADAPTER" \
  --four-bit \
  --device cuda:0 \
  --history-turns 12 \
  --gen-mode strategy \
  --csconv-corpus "$CORPUS" \
  --csconv-customers "$CUST" \
  --ids-file "$IDS" \
  --out "$OUT"

echo "=== [2/2] Computing 6 paper metrics (ACC/BLEU/ROUGE-L/BERTScore/BLEURT) ==="
date -Is
"$MPY" -Bu evaluation/csconv_paper/metrics.py \
  --data "$CORPUS" \
  --predictions "$OUT/csconv/aligned.jsonl" \
  --out "$OUT/paper_metrics.json" \
  --mode paper \
  --allow-partial \
  --model-root "$PAPER/models" \
  --cache "$OUT/cache.sqlite" \
  --threads 8

echo "=== STEP 1 COMPLETE ==="
date -Is
cat "$OUT/csconv/summary.json"
cat "$OUT/paper_metrics.json"

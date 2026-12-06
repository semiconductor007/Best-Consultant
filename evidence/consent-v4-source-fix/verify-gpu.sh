#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
job=$PWD
frozen=/root/autodl-tmp/consent-dec05-v4-20261206
export HF_HOME=/root/autodl-tmp/finservice-hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/root/finservice-py311/bin/python
for day in dec05 dec06; do
 if [[ $day == dec05 ]]; then
   digest=0ef657906e5968c9ea70e5277a4901f39cc3c1094616c9467d25edfa7de72fda
   extra=()
 else
   digest=f1b8c2f5414e27884a53eb2c9c5fef7796664218e5a2e5bbe45f285845729ca3
   extra=(--ordinary-exact)
 fi
 "$PY" -IB "$job/runner-evidence.py" --variant v4-sourcefix --service "$job/service" --common "$frozen/common" --service-manifest "$job/fixed-source.json" --suite-manifest "$frozen/meta/suites.json" --out "$job/results/$day" --adapter /root/autodl-tmp/finservice/runs/14b-sft --blind "$frozen/holdout-$day.json" --blind-sha "$digest" "${extra[@]}"
done

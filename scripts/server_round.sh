#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  14b) repo=Qwen/Qwen3-14B; rev=40c069824f4251a91eefaf281ebe4c544efd3e18 ;;
  8b) repo=Qwen/Qwen3-8B; rev=b968826d9c46dd6066d109eabc6255188de91218 ;;
  *) echo "用法：bash scripts/server_round.sh {14b|8b} {probe|dev|train|dev-fit|web}"; exit 2 ;;
esac
name="$1"
stage="${2:-}"
model=(--base "$repo" --revision "$rev" --device cuda:0 --four-bit)
case "$stage" in
  probe) python -m training.profile "${model[@]}" --data runs/data-qwen3 --train-step --out "runs/$name-probe.json" ;;
  dev) python -m evaluation.run "${model[@]}" --history-turns 12 --out "runs/$name-dev-base" ;;
  train) python -m training.fit "${model[@]}" --data runs/data-qwen3 --model-id "$repo" --checkpoint-every 55 --out "runs/$name-sft" ;;
  dev-fit) python -m evaluation.run "${model[@]}" --adapter "runs/$name-sft" --out "runs/$name-dev-fit" ;;
  web) python -m finserve.web "${model[@]}" --adapter "runs/$name-sft" ;;
  *) echo "阶段必须是 probe / dev / train / dev-fit / web"; exit 2 ;;
esac

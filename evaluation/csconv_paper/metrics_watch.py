"""Warm CPU score caches from committed replay files and finalize only a complete V4 run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tools = Path(__file__).resolve().parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads))
    with (out / "metrics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = {}
        while True:
            n = sum(1 for _ in args.replay.glob("P*.json"))
            summary = args.replay / "summary.json"
            final = summary.is_file() and json.loads(summary.read_text()).get("complete") is True
            if n:
                available = ["lexical"]
                if (args.model_root / "bert-base-chinese/model.safetensors").is_file():
                    available.append("bert")
                if (args.model_root / "BLEURT-20/pytorch_model.bin").is_file():
                    available.append("bleurt")
                complete = final and len(available) == 3
                due = [m for m in available if m not in last or n-last[m] >= args.every]
                if due or complete:
                    full_aligned = final
                    aligned = out / ("aligned.jsonl" if full_aligned else "aligned-in-progress.jsonl")
                    cmd = [sys.executable, str(tools / "align_service.py"), "--corpus", str(args.corpus),
                           "--customers", str(args.customers), "--replay", str(args.replay), "--output", str(aligned)]
                    if not full_aligned:
                        cmd.append("--partial")
                    subprocess.run(cmd, check=True, env=env)
                    common = [sys.executable, str(tools / "metrics.py"), "--data", str(args.corpus),
                              "--predictions", str(aligned), "--model-root", str(args.model_root), "--mode", "service",
                              "--threads", str(args.threads), "--batch-size", str(args.batch_size), "--device", "cpu"]
                    if not full_aligned:
                        common.append("--allow-partial")
                    if complete:
                        subprocess.run(common + ["--out", str(out / "final.json")], check=True, env=env)
                        return
                    for metric in due:
                        subprocess.run(common + ["--out", str(out / f"progress-{metric}.json"), "--metrics", metric],
                                       check=True, env=env)
                        last[metric] = n
            time.sleep(args.interval)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "customers", "replay", "model-root", "output"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--every", type=int, default=35, help="refresh after this many newly committed dialogues")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    if min(args.interval, args.every, args.threads, args.batch_size) < 1:
        p.error("all numerical settings must be positive")
    run(args)

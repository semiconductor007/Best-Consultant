"""Stream completed V4 dialogues to two isolated, unaided, subscription-backed Codex reviewers."""
import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

from judge import (DIMENSIONS, SEED, SOURCE_SHA, corpus, dialogue_history, digest, encoded,
                   jsonl, read_jsonl, read_predictions, summarize, write_once)
from judge_redact import LocalMasker


HERE = Path(__file__).resolve().parent
RATERS = ("A", "B")
MODEL = "gpt-6.2-astra"
BATCH = 6


def schema():
    scores = {key: {"type": "integer", "minimum": 0, "maximum": 100} for key in DIMENSIONS}
    scores["id"] = {"type": "string"}
    item = dict(type="object", additionalProperties=False, properties=scores, required=list(scores))
    return dict(type="object", properties={"ratings": {"type": "array", "items": item}},
                required=["ratings"], additionalProperties=False)


def utc():
    return datetime.now(timezone.utc).isoformat()


def review(rows, label, out):
    # Each call gets a fresh empty CWD, one blind batch, its rubric and JSON schema.
    rows = rows.copy()
    random.Random("CSC:" + label + ":" + rows[0]["id"]).shuffle(rows)
    ids = {r["id"] for r in rows}
    prompt = (HERE / "judge_prompt.md").read_text() + "\n" + jsonl(rows).decode()
    start = utc()
    with tempfile.TemporaryDirectory(prefix="csc-eval-") as tmp:
        tmp = Path(tmp)
        (tmp / "format.json").write_bytes(encoded(schema()))
        cmd = [
            "codex", "-a", "never", "--disable", "shell_tool", "--disable", "unified_exec",
            "--disable", "multi_agent", "--disable", "apps", "--disable", "plugins", "-c",
            'web_search="disabled"', "-c", 'model_reasoning_effort="low"', "exec", "--ignore-user-config",
            "--ignore-rules", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-m", MODEL,
            "--json", "--output-schema", "format.json", "-o", "response.json", "-"
        ]
        env = {k: v for k, v in os.environ.items() if k not in
               {"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_THREAD_ID", "CODEX_SESSION_ID"}}
        run = subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=tmp, env=env, timeout=270)
        events = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
        event_types = [r["item"]["type"] for r in events if r.get("item")]
        errors = [str(r.get("message") or r.get("error"))[:250] for r in events
                  if r.get("type") in ("error", "turn.failed")]
        if run.returncode or not (tmp / "response.json").is_file():
            raise RuntimeError(f"judging CLI exited {run.returncode}: {errors or run.stderr[-220:]}")
        if any(k not in ("agent_message", "reasoning") for k in event_types):
            raise RuntimeError(f"judging session attempted a tool: {event_types}")
        if not any(r.get("type") == "turn.completed" for r in events):
            raise RuntimeError("missing completion record")
        result = json.loads((tmp / "response.json").read_text())["ratings"]
        if {r["id"] for r in result} != ids or len(result) != len(ids):
            raise ValueError("model returned incomplete or duplicated IDs")
        for r in result:
            if set(r) != {"id", *DIMENSIONS} or any(type(r[k]) != int or not 0 <= r[k] <= 100 for k in DIMENSIONS):
                raise ValueError("invalid judge output")
        evidence = {"reviewer": label, "model": MODEL, "reasoning_effort": "low", "auth": "ChatGPT",
                    "cli": subprocess.check_output(["codex", "--version"], text=True).strip(),
                    "prompt_sha256": digest(prompt.encode()), "started": start, "ended": utc(),
                    "session_id": next(r["thread_id"] for r in events if r.get("type") == "thread.started"),
                    "usage": next(r.get("usage") for r in events if r.get("type") == "turn.completed"),
                    "item_types": event_types, "ratings": result}
        write_once(out, encoded(evidence) + b"\n")


def collect_packets(args, dialogues, customers, masker, cache, final):
    source = args.final if final else args.predictions
    predictions = read_predictions(source, dialogues, "rolling")
    new = []
    for di in dict.fromkeys(di for di, ti in predictions):
        indices = [ti for ti, t in enumerate(dialogues[di]["dialogue"]) if t["speaker"] == "客服" and ti]
        if not all((di, ti) in predictions for ti in indices):
            continue
        replies = digest(encoded([predictions[di, ti] for ti in indices]))
        if di in cache:
            if cache[di]["replies_sha256"] != replies:
                raise ValueError(f"Already rated dialogue changed: {di}")
            continue
        history, counts = dialogue_history(di, dialogues[di]["dialogue"], predictions, "rolling")
        safe = masker.mask(history, customers[f"P{di + 1:03d}"])
        row = dict(id="d-" + digest(encoded([SEED, di, safe]))[:18], history=safe)
        item = dict(dialog_index=di, replies_sha256=replies, row=row, counts=dict(counts))
        write_once(args.out / "private-packets" / f"{di:04}.json", encoded(item) + b"\n")
        cache[di] = item
        new.append(di)
    if final and len(cache) != len(dialogues):
        raise ValueError(f"Declared final file covers {len(cache)} of {len(dialogues)} dialogues")
    return new


def finalize(args, cache, batches):
    rng = random.Random(SEED)
    order = rng.sample(range(len(cache)), len(cache))
    packets = jsonl(cache[di]["row"] for di in order)
    write_once(args.out / "blind.jsonl", packets)
    totals = {}
    for entry in cache.values():
        for k, v in entry["counts"].items():
            totals[k] = totals.get(k, 0) + v
    manifest = dict(mode="rolling", source_sha256=SOURCE_SHA, predictions_sha256=digest(args.final.read_bytes()),
                    seed=SEED, dialogues=len(cache), blind_sha256=digest(packets), counts=totals,
                    reviewers="two separate ephemeral Codex GPT-6.2-Astra ChatGPT sessions per batch",
                    rubric_sha256=digest((HERE / "judge_prompt.md").read_bytes()),
                    map=[{"id": cache[di]["row"]["id"], "dialog_index": di} for di in order])
    write_once(args.out / "private-manifest.json", encoded(manifest) + b"\n")
    raters = []
    for label in RATERS:
        scores = {}
        for key in batches:
            result = json.loads((args.out / label / f"{key}.json").read_bytes())
            for r in result["ratings"]:
                if r["id"] in scores:
                    raise ValueError("duplicate reviewed dialogue")
                scores[r["id"]] = r
        target = args.out / f"ratings-{label}.jsonl"
        write_once(target, jsonl(scores[cache[di]["row"]["id"]] for di in order))
        raters.append((f"Codex-{label}", target))
    summarize(argparse.Namespace(blind=args.out / "blind.jsonl", kind="subagent", rater=raters,
                                 out=args.out / "summary.json"))


def run(args):
    dialogues = corpus(args.source)
    customers = {row["id"]: row["customers"] for row in read_jsonl(args.customers)}
    masker = LocalMasker(args.ner)
    cache = {int(p.stem): json.loads(p.read_bytes()) for p in (args.out / "private-packets").glob("*.json")}
    batches = {p.stem: json.loads(p.read_bytes()) for p in (args.out / "batches").glob("*.json")}
    assigned = {di for group in batches.values() for di in group}
    pending, next_retry, attempts = {}, {}, {}
    last_scan = 0
    final = False
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            if time.monotonic() - last_scan >= 20 and (args.predictions.exists() or args.final.exists()):
                final = args.final.exists()
                collect_packets(args, dialogues, customers, masker, cache, final)
                waiting = [di for di in cache if di not in assigned]
                while len(waiting) >= BATCH or (final and waiting):
                    group, waiting = waiting[:BATCH], waiting[BATCH:]
                    key = f"batch-{len(batches) + 1:04}"
                    write_once(args.out / "batches" / f"{key}.json", encoded(group) + b"\n")
                    batches[key] = group
                    assigned.update(group)
                last_scan = time.monotonic()
            for key, group in batches.items():
                for label in RATERS:
                    out = args.out / label / f"{key}.json"
                    job = (key, label)
                    if (not out.exists() and len(pending) < args.workers and job not in pending.values()
                            and time.monotonic() >= next_retry.get(job, 0)):
                        rows = [cache[di]["row"] for di in group]
                        pending[pool.submit(review, rows, label, out)] = job
            for f in [f for f in pending if f.done()]:
                key, label = job = pending.pop(f)
                try:
                    f.result()
                    logging.info("blind-review-complete %s %s", key, label)
                except Exception as exc:
                    attempts[job] = attempts.get(job, 0) + 1
                    logging.warning("retry %s %s attempt=%s %s", key, label, attempts[job], str(exc)[:400])
                    next_retry[job] = time.monotonic() + min(600, 20 * 2 ** min(5, attempts[job]-1))
            done = {label: len(list((args.out / label).glob("batch-*.json"))) for label in RATERS}
            if final and not pending and all(n == len(batches) for n in done.values()):
                finalize(args, cache, batches)
                logging.info("complete %s", len(cache))
                return
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "customers", "predictions", "final", "ner", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.workers <= 8:
        p.error("workers must be 1–8")
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with (args.out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

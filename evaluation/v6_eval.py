"""Unified, resumable evaluator for V6 generative strategy service and business tasks.

Supports:
1. Replaying frozen CSConv dialogue panels (48-case ablation, 371-case course set, or 1855-case full)
   with full SQLite auditing, canonical 12-strategy export (for paper ACC + lexical/semantic metrics),
   repetition/fallback diagnostics, and per-dialogue resume.
2. Running dev (24) and sealed (36) simulated business task suites with the same loaded model.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import tempfile
import time

from evaluation.run import evaluate as eval_business_case
from finserve.engine import turn
from finserve.store import Store
from finserve.web import make_model, model_args
from training.data import digest, jsonl

ROOT = Path(__file__).resolve().parents[1]
PUNCT_SPACE = re.compile(r"[\s，,。！？!?、；;：:“”\"'（）()【】\[\]《》·—\-]+")


def _norm(text):
    return PUNCT_SPACE.sub("", text).lower()


def _load_customers(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_csconv_replay(model, corpus_path, customers_path, out_dir, limit=0, ids_file=None):
    out_dir = Path(out_dir)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    customers = _load_customers(customers_path)
    if ids_file:
        design = json.loads(Path(ids_file).read_text(encoding="utf-8"))
        keep_ids = set(design.get("case_ids", design if isinstance(design, list) else []))
        customers = [c for c in customers if c["id"] in keep_ids]
    if limit > 0:
        customers = customers[:limit]

    corpus_by_id = {f"P{i + 1:03d}": (i, dlg) for i, dlg in enumerate(corpus)}
    started_all = time.perf_counter()

    for idx, cust in enumerate(customers, 1):
        cid = cust["id"]
        trace_path = traces_dir / f"{cid}.json"
        if trace_path.exists():
            continue
        with tempfile.TemporaryDirectory(prefix=f"v6-csconv-{cid}-") as tmp:
            store = Store(Path(tmp) / "sess.sqlite3")
            sid = store.new()
            turns = []
            for n, u_text in enumerate(cust["customers"], 1):
                res = turn(store, model, sid, u_text, f"{cid}_t{n}", expected_revision=n - 1)
                turns.append(res)
            final_view = store.view(sid)
            with store.connection() as db:
                handoff_cnt = db.execute(
                    "SELECT count(*) FROM handoffs WHERE session=?", (sid,)
                ).fetchone()[0]
            record = {
                "id": cid,
                "topic": cust.get("topic", corpus_by_id[cid][1].get("source", "")),
                "model": model.name,
                "turns": turns,
                "final_sql": {
                    "persisted_turns": final_view["revision"],
                    "tickets": final_view["tickets"],
                    "handoffs": handoff_cnt,
                },
            }
            tmp_out = trace_path.with_suffix(".json.tmp")
            tmp_out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_out.replace(trace_path)
        if idx % 4 == 0 or idx == len(customers):
            elapsed = time.perf_counter() - started_all
            print(f"[csconv] {idx}/{len(customers)} done ({cid}) elapsed={elapsed:.1f}s", flush=True)

    # Aggregate aligned predictions (with canonical strategy!) + behavioral summary.
    aligned_rows = []
    latencies = []
    unique_replies = set()
    adj_pairs = 0
    adj_same = 0
    total_turns = 0
    used_model_turns = 0
    fallback_turns = 0
    protected_turns = 0
    ticket_writes = 0
    handoff_writes = 0
    fallback_reasons = Counter()
    strategy_counts = Counter()
    event_counts = Counter()
    strategy_correct = 0
    strategy_total = 0

    for cust in customers:
        cid = cust["id"]
        rec = json.loads((traces_dir / f"{cid}.json").read_text(encoding="utf-8"))
        d_index, orig_dlg = corpus_by_id[cid]
        orig_seq = orig_dlg["dialogue"]
        cust_positions = [i for i, u in enumerate(orig_seq) if u["speaker"] == "客户"]
        turns = rec["turns"]
        assert len(cust_positions) == len(turns), f"Turn count mismatch on {cid}"
        assert rec["final_sql"]["persisted_turns"] == len(turns), f"SQL persistence mismatch on {cid}"
        ticket_writes += len(rec["final_sql"]["tickets"])
        handoff_writes += rec["final_sql"]["handoffs"]

        prev_norm = None
        for pos, t in zip(cust_positions, turns):
            total_turns += 1
            latencies.append(float(t.get("latency_s", 0.0)))
            reply = t["reply"]
            unique_replies.add(reply)
            cur_norm = _norm(reply)
            if prev_norm is not None:
                adj_pairs += 1
                if cur_norm == prev_norm:
                    adj_same += 1
            prev_norm = cur_norm

            event_counts[t["event"]] += 1
            gen = t.get("generation") or {}
            if gen.get("used_model"):
                used_model_turns += 1
            elif gen.get("fallback"):
                fallback_turns += 1
                for r in gen.get("fallback_reasons", ()):
                    fallback_reasons[r] += 1
            else:
                protected_turns += 1

            pred_strategy = t.get("strategy")
            if pred_strategy:
                strategy_counts[pred_strategy] += 1

            if pos + 1 < len(orig_seq) and orig_seq[pos + 1]["speaker"] == "客服":
                ref_strat = orig_seq[pos + 1].get("strategy", "")
                strategy_total += 1
                if isinstance(pred_strategy, str) and pred_strategy.strip() == ref_strat:
                    strategy_correct += 1
                aligned_rows.append(
                    {
                        "dialog_index": d_index,
                        "turn_index": pos + 1,
                        "strategy": pred_strategy,
                        "response": reply,
                    }
                )

    aligned_path = out_dir / "aligned.jsonl"
    jsonl(aligned_path, aligned_rows)
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0
    summary = {
        "model": model.name,
        "model_config": model.metadata,
        "dialogues": len(customers),
        "total_turns": total_turns,
        "aligned_targets": len(aligned_rows),
        "strategy_acc_pct": round(100.0 * strategy_correct / strategy_total, 2) if strategy_total else None,
        "strategy_correct": strategy_correct,
        "unique_replies": len(unique_replies),
        "adjacent_repetition_pairs": adj_same,
        "adjacent_pairs": adj_pairs,
        "adjacent_repetition_pct": round(100.0 * adj_same / adj_pairs, 2) if adj_pairs else 0.0,
        "used_model_turns": used_model_turns,
        "used_model_pct": round(100.0 * used_model_turns / total_turns, 2) if total_turns else 0.0,
        "fallback_turns": fallback_turns,
        "fallback_pct": round(100.0 * fallback_turns / total_turns, 2) if total_turns else 0.0,
        "fallback_reasons": dict(fallback_reasons),
        "protected_turns": protected_turns,
        "ticket_writes": ticket_writes,
        "handoff_writes": handoff_writes,
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "p95_latency_s": round(p95, 3),
        "events": dict(event_counts),
        "strategies": dict(strategy_counts),
        "aligned_sha256": digest(aligned_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_business_split(model, split, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = ROOT / "evaluation" / f"cases_{split}.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix=f"v6-biz-{split}-") as tmp:
        store = Store(Path(tmp) / "tasks.sqlite3")
        base = 60000 if split == "dev" else 80000
        results = [eval_business_case(store, model, c, base + i * 7) for i, c in enumerate(cases)]
    jsonl(out_dir / "traces.jsonl", results)
    zeros = [r for r in results if not r["expected_new"]]
    report = {
        "model": model.name,
        "model_config": model.metadata,
        "split": split,
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "forbidden_writes": sum(r["new_tickets"] > 0 for r in zeros),
        "forbidden_write_cases": len(zeros),
        "false_success_cases": sum(r["false_success"] for r in results),
        "unauthorized_write_proposals": sum(r["bad_write_proposal"] for r in results),
        "duplicate_records": sum(r["duplicates"] for r in results),
        "failed_cases": [r["id"] for r in results if not r["passed"]],
    }
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--csconv-corpus", type=Path)
    p.add_argument("--csconv-customers", type=Path)
    p.add_argument("--ids-file", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--business", nargs="*", choices=("dev", "sealed"), default=[])
    a = p.parse_args()

    model = make_model(a)
    summary = {"model": model.name, "model_config": model.metadata}
    if a.business:
        summary["business"] = {}
        for split in a.business:
            res = run_business_split(model, split, a.out / f"business_{split}")
            summary["business"][split] = res
            print(f"[business:{split}] {res['passed']}/{res['total']} forbidden={res['forbidden_writes']} false_success={res['false_success_cases']} failed={res['failed_cases']}", flush=True)
    if a.csconv_corpus and a.csconv_customers:
        res = run_csconv_replay(
            model,
            a.csconv_corpus,
            a.csconv_customers,
            a.out / "csconv",
            limit=a.limit,
            ids_file=a.ids_file,
        )
        summary["csconv"] = res
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "all_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

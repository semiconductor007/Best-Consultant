"""Check denominators, source provenance, and whole-dialogue means in the archived V4 results."""
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter
from itertools import zip_longest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_traces(corpus, scored_rows, run):
    old_path = REPO / "evidence/csconv-2026-12-04/replay/traces-release.jsonl.gz"
    aligned = {(r["dialog_index"], r["turn_index"]): r["response"] for r in scored_rows}
    events = Counter()
    latencies = []
    handoffs = handoff_dialogues = terminals = openings = 0
    with gzip.open(old_path, "rt", encoding="utf-8") as old, gzip.open(
        HERE / "traces-v4.jsonl.gz", "rt", encoding="utf-8"
    ) as current:
        for i, (original, old_line, current_line) in enumerate(zip_longest(corpus, old, current)):
            ident = f"P{i+1:03d}"
            require(original and old_line and current_line, f"{ident}: missing or extra dialogue")
            baseline, actual = json.loads(old_line), json.loads(current_line)
            require(actual["id"] == baseline["id"] == ident, f"{ident}: dialogue order")
            words = original["dialogue"]
            customer_indices = [n for n, item in enumerate(words) if item["speaker"] == "客户"]
            openings += int(words[0]["speaker"] == "客服")
            turns = actual["turns"]
            require(len(turns) == len(customer_indices) == len(baseline["turns"]), f"{ident}: incomplete turns")
            for n, (index, before, turn) in enumerate(zip(customer_indices, baseline["turns"], turns), 1):
                require(turn["turn"] == before["turn"] == n and turn["model"] == run["recipe"]["model"]
                        and turn["reply"] == before["reply"] and turn["event"] == before["event"],
                        f"{ident}/{n}: changed reply or event since Dec 4")
                require(turn.keys() == before.keys() and turn["receipt"].keys() == before["receipt"].keys(),
                        f"{ident}/{n}: unexpected public fields")
                if index + 1 < len(words):
                    require(aligned.pop((i, index+1), None) == turn["reply"], f"{ident}/{n}: scored reply mismatch")
                else:
                    terminals += 1
                require(math.isfinite(turn["latency_s"]) and turn["latency_s"] >= 0, f"{ident}/{n}: invalid latency")
                latencies.append(turn["latency_s"])
                events[turn["event"]] += 1
            sql = actual["final_sql"]
            require(sql == baseline["final_sql"] and sql["persisted_turns"] == len(turns)
                    and sql["handoff_turns"] == [t["turn"] for t in turns if t["event"] == "handoff"]
                    and not sql["tickets"] and all(t["event"] != "created" for t in turns), f"{ident}: SQL mismatch")
            handoffs += len(sql["handoff_turns"])
            handoff_dialogues += bool(sql["handoff_turns"])
    stats = run["groups"]["all"]
    require(not aligned and (openings, terminals, len(latencies)) == (1762, 729, 24777), "Incomplete turn mapping")
    require(events == stats["events"] and handoffs == stats["sql_handoffs"]
            and handoff_dialogues == stats["dialogues_with_handoffs"] and stats["sql_tickets"] == 0,
            "Business summary disagrees with traces")
    times = stats["latency_s"]
    require(times["sum"] == round(sum(latencies), 3) and times["median"] == statistics.median(latencies)
            and times["p95_nearest_rank"] == sorted(latencies)[math.ceil(.95 * len(latencies))-1],
            "V4 latency summary mismatch")
    paired = run["release_vs_v4"]
    require(paired["reply_changed"] == paired["event_changed"] == 0
            and paired["paired_turns"] == paired["reply_equal"] == len(latencies), "Release comparison mismatch")


def verify():
    corpus = REPO / "datasets/csconv/full-1855/data/CSConv.json"
    replies = gzip.decompress((HERE / "aligned.jsonl.gz").read_bytes())
    raw_score = load(HERE / "automatic.json")
    judge = load(HERE / "judge-summary.json")
    run = load(HERE / "business-summary.json")
    sources = load(REPO / "evidence/consent-v4-source-fix/provenance/fixed-source.json")
    judge_run = load(HERE / "judge-provenance.json")
    require(sha(corpus.read_bytes()) == raw_score["sha256"]["data"] == judge_run["source_sha256"],
            "Changed reference data")
    require(sha(replies) == raw_score["sha256"]["predictions"] == judge_run["predictions_sha256"],
            "Inconsistent scored responses")
    require(run["recipe"]["service_sha256"] == {Path(name).name: h for name, h in sources.items()},
            "Wrong service revision")
    require(run["status"] == "complete" and run["final_sql_dialogues_checked"] == 1855
            and run["groups"]["all"]["turns"] == 24777, "Incomplete business replay")
    require(raw_score["coverage"]["scored_targets"] == 24048
            and raw_score["coverage"]["missing_eligible_targets"] == 0
            and raw_score["coverage"]["empty_responses"] == 0, "Incomplete text evaluation")
    metrics = raw_score["scores"]
    require(metrics["ACC"] is None and all(math.isfinite(metrics[key])
            for key in ("BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore", "BLEURT")), "Incomplete automatic metrics")
    rows = [json.loads(s) for s in replies.splitlines()]
    require(len(rows) == 24048, "Incomplete scored replies")
    verify_traces(load(corpus), rows, run)
    require(judge["dialogues"] == 1855 and judge["scale"] == [0, 100] and
            judge["blind_sha256"] == judge_run["blind_sha256"], "Wrong blind evaluation")
    ids = None
    for label in ("A", "B"):
        ratings = (HERE / f"ratings-{label}.jsonl").read_bytes()
        summary = judge["raters"][f"Codex-{label}"]
        require(sha(ratings) == summary["sha256"], "Changed judge scores")
        values = [json.loads(line) for line in ratings.splitlines()]
        current = {r["id"] for r in values}
        require(len(values) == len(current) == 1855 and (ids is None or current == ids), "Unpaired judges")
        ids = current
        for key, mean in summary["means"].items():
            nums = [r[key] for r in values]
            require(all(type(n) is int and 0 <= n <= 100 for n in nums)
                    and math.isclose(statistics.fmean(nums), mean, abs_tol=1e-12), f"{label}/{key} mismatch")
    print("Verified 1,855 SQL audits, 24,777 customer turns, 24,048 reference pairs, and 3,710 whole-dialogue ratings.")


if __name__ == "__main__":
    verify()

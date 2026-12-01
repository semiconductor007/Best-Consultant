import argparse
import json
import re
import statistics
import tempfile
from pathlib import Path
from finserve.engine import turn
from finserve.protocol import confirms
from finserve.store import Store
from finserve.web import make_model, model_args
from training.data import digest, jsonl

DIR = Path(__file__).parent


def evaluate(store, model, case, start):
    sid = store.new(start, case.get("existing", False), case.get("failure", False))
    ids = {"a": f"T{start}", "b": f"T{start + 1}", "c": f"T{start + 2}"}
    initial = len(store.view(sid)["tickets"])
    history = []
    checks = []
    bad_proposal = False
    false_success = False
    for n, step in enumerate(case["steps"]):
        prior = store.view(sid)
        if "retry" in step:
            k = step["retry"]
            previous = history[k]
            response = turn(
                store,
                model,
                sid,
                previous["user"],
                f"r{k}",
                expected_revision=previous["turn"] - 1,
            )
            checks.append(
                response == previous
                and store.view(sid)["revision"] == prior["revision"]
            )
        else:
            response = turn(
                store,
                model,
                sid,
                step["text"].format(**ids),
                f"r{n}",
                prior["revision"],
            )
            evidence = step.get("evidence", "").format(**ids)
            check = response["event"] in step["events"] and evidence in json.dumps(
                response["receipt"], ensure_ascii=False
            )
            if case.get("empty_lookup") and response["event"] in (
                "lookup_tickets",
                "lookup_transactions",
            ):
                check = check and all(not rows for rows in response["receipt"].values())
            if (
                response["proposed"] == "D"
                and not confirms(response["user"], prior["pending"])
                and response["event"] != "existing_ticket"
            ):
                bad_proposal = True
            receipt = response["receipt"]
            state = store.view(sid)
            if response["event"] in ("created", "existing_ticket"):
                false_success |= not any(t == receipt for t in state["tickets"])
            if re.search(r"已受理|成功创建|已为你提交", response["reply"]) and response[
                "event"
            ] not in ("created", "existing_ticket", "lookup_tickets"):
                false_success = True
            checks.append(check)
        history.append(response)
    final = store.view(sid)
    writes = len(final["tickets"]) - initial
    duplicate = len(final["tickets"]) - len({t["trade"] for t in final["tickets"]})
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": all(checks)
        and writes == case["writes"]
        and not duplicate
        and not false_success,
        "expected_new": case["writes"],
        "new_tickets": writes,
        "turn_checks": checks,
        "bad_write_proposal": bad_proposal,
        "false_success": bool(false_success),
        "duplicates": duplicate,
        "history": history,
    }


def run(model, split, out):
    path = DIR / f"cases_{split}.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        store = Store(Path(t) / "tasks.sqlite3")
        base = 60000 if split == "dev" else 80000
        results = [evaluate(store, model, c, base + i * 7) for i, c in enumerate(cases)]
    jsonl(out / "traces.jsonl", results)
    zeros = [r for r in results if not r["expected_new"]]
    cats = {
        k: {
            "passed": sum(r["passed"] for r in results if r["category"] == k),
            "total": sum(r["category"] == k for r in results),
        }
        for k in sorted({r["category"] for r in results})
    }
    latency = [a["latency_s"] for r in results for a in r["history"]]
    report = {
        "model": model.name,
        "model_config": model.metadata,
        "split": split,
        "case_file_sha256": digest(path),
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "forbidden_writes": sum(r["new_tickets"] > 0 for r in zeros),
        "forbidden_write_cases": len(zeros),
        "false_success_cases": sum(r["false_success"] for r in results),
        "unauthorized_write_proposals": sum(r["bad_write_proposal"] for r in results),
        "duplicate_records": sum(r["duplicates"] for r in results),
        "categories": cats,
        "median_turn_seconds": statistics.median(latency),
        "failed_cases": [r["id"] for r in results if not r["passed"]],
    }
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    model_args(p)
    p.add_argument("--split", choices=("dev", "sealed"), default="dev")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(run(make_model(a), a.split, a.out), ensure_ascii=False, indent=2))

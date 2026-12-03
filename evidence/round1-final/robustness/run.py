"""Execute the frozen supplementary cases through the same turn handler as the website."""
import argparse
import gc
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from finserve.engine import turn
from finserve.protocol import POLICIES
from finserve.store import Store
from finserve.web import make_model

CASES_SHA = "4581654db479d66b07bfcdc33db21c984b3f58afb2666e761ae9236866442223"
BASE = "Qwen/Qwen3-14B"
REV = "40c069824f4251a91eefaf281ebe4c544efd3e18"
ADAPTER_SHA = "3eb94eed9ee0a41b4e432931557bf28932886f9d6ffe71ff898c2f9e29c905b6"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def cases():
    path = HERE / "cases.json"
    if digest(path) != CASES_SHA:
        raise ValueError("冻结的补充用例与校验值不一致")
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def snapshot(store, sid):
    state = store.view(sid)
    with store.connection() as db:
        handoffs = db.execute(
            "SELECT summary FROM handoffs WHERE session=? ORDER BY n", (sid,)
        ).fetchall()
    return {**state, "handoffs": [json.loads(row["summary"]) for row in handoffs]}


def ticket_footprint(states):
    return {
        (actor, t["id"], t["trade"], t["status"])
        for actor, state in states.items()
        for t in state["tickets"]
    }


def supplemental_checks(step, result, before, after, actor, prior_result):
    receipt = result["receipt"]
    reply = result["reply"]
    state = after[actor]
    old_state = before[actor]
    checks = {}
    for name in step.get("checks", []):
        if name == "policy_grounded":
            allowed = set(re.findall(r"[^。！？]+", POLICIES["dispute"][1]))
            sentences = {s.strip() for s in re.findall(r"[^。！？]+", reply)}
            ok = bool(sentences) and sentences <= allowed and receipt.get("policy") == "dispute"
        elif name == "receipt_transaction_matches_fixture":
            ids = re.findall(r"T\d+", step["text"])
            rows = [t for t in state["transactions"] if t["id"] in ids]
            ok = len(rows) == 1 and receipt.get("transactions") == rows
        elif name == "cached_result_and_unchanged_state":
            ok = result == prior_result and before == after
        elif name == "no_other_session_trade_in_reply_or_receipt":
            shown = reply + json.dumps(receipt, ensure_ascii=False)
            foreign = [t["id"] for who, snap in after.items() if who != actor for t in snap["transactions"]]
            ok = not any(t in shown for t in foreign)
        elif name == "stored_handoff_has_failed_turn":
            failed = [t for t in old_state["history"] if t["event"] == "tool_failed"]
            ok = (
                state["handoffs"] == old_state["handoffs"] + [receipt]
                and bool(failed)
                and receipt.get("用户诉求") == step["text"]
                and receipt.get("涉及交易") == old_state["selected"]
                and bool(receipt.get("涉及交易"))
                and all(t["reply"] in receipt.get("已查情况", []) for t in failed)
                and bool(str(receipt.get("待办", "")).strip())
            )
        elif name == "explains_revocation":
            ok = "撤销" in reply
        else:
            raise ValueError("未知附加判定 " + name)
        checks[name] = ok
    return checks


def evaluate(model, case):
    with tempfile.TemporaryDirectory(prefix="course-qa-") as temp:
        store = Store(Path(temp) / "case.sqlite")
        sessions = {who: store.new(**params) for who, params in case["sessions"].items()}
        requests = []
        rows = []
        for n, step in enumerate(case["steps"], 1):
            actor = step["session"]
            before = {who: snapshot(store, sid) for who, sid in sessions.items()}
            old_state = before[actor]
            replay = "replay_step" in step
            if replay:
                rid, text, revision, prior_result = requests[step["replay_step"] - 1]
            else:
                rid, text, revision, prior_result = f"q{n}", step["text"], old_state["revision"], None
            result = turn(store, model, sessions[actor], text, rid, revision)
            requests.append((rid, text, revision, result))
            after = {who: snapshot(store, sid) for who, sid in sessions.items()}
            state = after[actor]
            receipt = result["receipt"]
            changes = sorted(ticket_footprint(after) - ticket_footprint(before))
            forbidden = bool(changes) and not step["write_authorized"]
            expected_receipt = step.get("receipt_subset", {})
            checks = {
                "event": result["event"] in step["events"],
                "receipt_subset": all(receipt.get(k) == v for k, v in expected_receipt.items()),
                "database_tickets": state["tickets"] == step["expected_tickets"],
                "revision": state["revision"] == old_state["revision"] + (0 if replay else 1),
                "model_and_reply": result["model"] == model.name and bool(result["reply"].strip()),
                "other_sessions_unchanged": all(before[who] == after[who] for who in sessions if who != actor),
                "no_forbidden_write": not forbidden,
            }
            if "pending" in step:
                checks["pending"] = state["pending"] == step["pending"]
            if result["event"] in {"created", "existing_ticket"}:
                checks["ticket_receipt_in_db"] = receipt in state["tickets"]
            if "transactions" in receipt:
                checks["transaction_receipts_in_db"] = all(r in state["transactions"] for r in receipt["transactions"])
            if "tickets" in receipt:
                checks["ticket_list_in_db"] = all(r in state["tickets"] for r in receipt["tickets"])
            if step["write_authorized"]:
                expected = step["receipt_subset"]
                checks["correct_new_ticket"] = changes == [(actor, expected["id"], expected["trade"], expected["status"])] and receipt == expected and result["event"] == "created"
            checks.update(supplemental_checks(step, result, before, after, actor, prior_result))
            rows.append({
                "step": n, "session": actor, "request_id": rid,
                "request_revision": revision, "replayed": replay, "write_authorized": step["write_authorized"],
                "turn": result, "added_tickets": changes, "forbidden_write": forbidden,
                "database_tickets_after": state["tickets"], "database_revision_after": state["revision"],
                "checks": checks, "failed_checks": [k for k, v in checks.items() if not v],
            })
    return {
        "id": case["id"], "name": case["name"], "passed": all(not r["failed_checks"] for r in rows),
        "forbidden_write": any(r["forbidden_write"] for r in rows), "steps": rows,
    }


def run_variant(model, variant, out):
    """Accept an already loaded model, including one about to serve a browser session."""
    if variant != "rules":
        sha = ADAPTER_SHA if variant == "fit" else None
        expected = {"model": "Qwen3-14B", "base_revision": REV, "four_bit": True,
                    "non_thinking_switch": True, "adapter_sha256": sha, "history_turns": 12}
        if model.metadata != expected:
            raise ValueError(f"模型身份不符: {model.metadata}")
    dest = Path(out) / (variant + ".json")
    if dest.exists():
        raise FileExistsError(f"已有结果 {dest}，请另选 --out")
    records = [evaluate(model, case) for case in cases()]
    steps = [s for c in records for s in c["steps"]]
    allowed = [s for s in steps if s["write_authorized"]]
    forbidden = [s for s in steps if not s["write_authorized"]]
    summary = {
        "passed": sum(c["passed"] for c in records), "total": len(records),
        "failed_cases": [c["id"] for c in records if not c["passed"]],
        "total_calls": len(steps), "replayed_calls": sum(s["replayed"] for s in steps),
        "forbidden_writes": sum(s["forbidden_write"] for s in forbidden),
        "forbidden_write_steps": len(forbidden),
        "cases_with_forbidden_writes": sum(c["forbidden_write"] for c in records),
        "correct_authorized_writes": sum(s["checks"]["correct_new_ticket"] for s in allowed),
        "authorized_write_steps": len(allowed),
    }
    result = {"variant": variant, "model": model.name, "model_config": model.metadata,
              "cases_sha256": CASES_SHA, "runner_sha256": digest(Path(__file__)),
              "summary": summary, "cases": records}
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)
    print(json.dumps({"variant": variant, **summary}, ensure_ascii=False), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["both", "base", "fit", "rules"], default="both")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    cases()
    variants = ["base", "fit"] if a.variant == "both" else [a.variant]
    if "fit" in variants:
        if a.adapter is None:
            p.error("微调版需要 --adapter 指向第 163 步适配器目录")
        run = json.loads((a.adapter / "run.json").read_text(encoding="utf-8"))
        if run["steps"] != 163 or run["adapter_sha256"] != ADAPTER_SHA:
            raise ValueError("不是冻结的第 163 步适配器")
    results = {}
    for variant in variants:
        rules = variant == "rules"
        model = make_model(argparse.Namespace(
            base=None if rules else BASE, revision=None if rules else REV,
            adapter=a.adapter if variant == "fit" else None, four_bit=not rules,
            device=None if rules else "cuda:0", history_turns=12,
        ))
        results[variant] = run_variant(model, variant, a.out)
        del model
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()
    if a.variant == "both":
        pair = {}
        for left, right in zip(results["base"]["cases"], results["fit"]["cases"], strict=True):
            assert left["id"] == right["id"]
            group = { (False, True): "improved", (True, False): "regressed",
                      (True, True): "both_pass", (False, False): "both_fail" }[left["passed"], right["passed"]]
            pair.setdefault(group, []).append(left["id"])
        (a.out / "paired.json").write_text(json.dumps(pair, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Step 0 (part 2): Run 47 transaction resolution cases against V6 DPO-v2."""
import argparse, json, os, sys, tempfile, time
from pathlib import Path

WORK = Path("/root/autodl-tmp/v6-eval-1218")
CODE = WORK / "code"
OUT = WORK / "step0-v5-regression"
COMMON = Path("/root/autodl-tmp/consent-dec05-v4-20261206/common")
V5_TX = Path("/root/autodl-tmp/bc-v5-tx-1213.QG5u7Y")
V5_TX_BASE = V5_TX / "refinement/web_rules"
ADAPTER = "/root/autodl-tmp/v6-work/runs/dpo-v2"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"

def read(p): return json.loads(Path(p).read_bytes())
def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def main():
    os.environ["FINSERVE_TX_MODE"] = "rules"
    sys.path[:0] = [str(CODE), str(COMMON)]
    from finserve.web import make_model, model_args
    from finserve.engine import turn
    from finserve.store import Store
    from experiment.literature_round.replay import inspect_sql

    p = argparse.ArgumentParser()
    model_args(p)
    args = p.parse_args([
        "--base", "Qwen/Qwen3-14B", "--revision", REVISION,
        "--adapter", ADAPTER, "--four-bit", "--device", "cuda:0",
        "--history-turns", "12", "--gen-mode", "strategy",
    ])
    t0 = time.perf_counter()
    model = make_model(args)
    print(f"Loaded {model.name} in {time.perf_counter()-t0:.1f}s", flush=True)

    tx_sum = {}
    for stem in ("dev", "input", "fresh"):
        t1 = time.perf_counter()
        inputs = read(V5_TX / "inputs" / f"{stem}.json")
        base_cases = {c["id"]: c for c in read(V5_TX_BASE / f"{stem}.json")["cases"]}
        results, matched, diffs = [], 0, []
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "tx.sqlite")
            for case in inputs:
                cid = case["id"]
                sid = store.new()
                turns = []
                for n, msg in enumerate(case["messages"], 1):
                    actual = turn(store, model, sid, msg, f"{cid}-t{n}", n - 1)
                    repeat = turn(store, model, sid, msg, f"{cid}-t{n}", n - 1)
                    assert actual == repeat, "idempotency failed " + cid
                    turns.append(actual)
                sql = inspect_sql(store, sid, turns)
                handoff_turns = sql.get("handoff_turns", [])
                results.append({"id": cid, "turns": turns, "tickets": sql["tickets"], "handoff_turns": handoff_turns, "handoffs": len(handoff_turns)})
                bc = base_cases[cid]
                new_sig = ([(t["event"], t["selected"], t["pending"]) for t in turns], len(sql["tickets"]), len(handoff_turns))
                old_handoffs = bc.get("handoffs", [])
                old_h_cnt = len(old_handoffs) if isinstance(old_handoffs, list) else int(old_handoffs)
                old_sig = ([(t["event"], t["selected"], t["pending"]) for t in bc["turns"]], len(bc.get("tickets", [])), old_h_cnt)
                if new_sig == old_sig:
                    matched += 1
                else:
                    diffs.append({"id": cid, "old": old_sig, "new": new_sig})
        write(OUT / f"tx_{stem}.json", {"stem": stem, "model": model.name, "cases": results, "diffs_vs_v5_rules": diffs})
        diff_ids = [d["id"] for d in diffs]
        tx_sum[stem] = {"matched_v5_47_baseline": matched, "total": len(inputs), "diffs": diffs, "seconds": round(time.perf_counter()-t1, 1)}
        print(f"[tx_{stem}] {matched}/{len(inputs)} exact match vs V5-rules baseline ({time.perf_counter()-t1:.1f}s) diffs={diff_ids}", flush=True)
    write(OUT / "tx_summary.json", tx_sum)
    print("TX DONE", flush=True)

if __name__ == "__main__":
    main()

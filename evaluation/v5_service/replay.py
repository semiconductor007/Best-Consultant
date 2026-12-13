"""Targeted GPU replay. Only the two known regressions and the signed sixteen may enter."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


PREVIOUS = Path("/root/autodl-tmp/finservice-full-dec04")
FROZEN = Path("/root/autodl-tmp/consent-v4-verified-20261206.V0pQr7")
SUITES = Path("/root/autodl-tmp/consent-dec05-v4-20261206")
COMMON = SUITES / "common"
PROTOCOL = PREVIOUS / "protocol"
PANEL_SHA = "e18ae983b993cd52a808690a01d488f1ddd74c79494228d7e5e39b5034e5c456"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
ADAPTER = "3eb94eed9ee0a41b4e432931557bf28932886f9d6ffe71ff898c2f9e29c905b6"
DAYS = {"dec05": "0ef657906e5968c9ea70e5277a4901f39cc3c1094616c9467d25edfa7de72fda",
        "dec06": "f1b8c2f5414e27884a53eb2c9c5fef7796664218e5a2e5bbe45f285845729ca3"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def urgency(model, job, base, inspect_sql):
    from finserve.engine import turn
    from finserve.store import Store
    examples = []
    with tempfile.TemporaryDirectory() as temp:
        store = Store(Path(temp) / "test.sqlite")
        for case in read(job / "urgency-cases.json"):
            sid = store.new()
            turns = []
            for n, msg in enumerate(case["messages"], 1):
                actual = turn(store, model, sid, msg, f"t{n}", n-1)
                repeat = turn(store, model, sid, msg, f"t{n}", n-1)
                assert actual == repeat
                turns.append(actual)
            sql = inspect_sql(store, sid, turns)
            passed = (sql["handoff_turns"] == case["handoffs"] and not sql["tickets"] and
                      ("last_event" not in case or case["last_event"] == turns[-1]["event"]))
            examples.append(dict(id=case["id"], expected_handoffs=case["handoffs"],
                                 passed=passed, sql=sql, turns=turns))
    write(base / "urgency.json", examples)


def evaluate(job, arm):
    panel = job / "panel.json"
    assert sha(panel) == PANEL_SHA
    plan = read(panel)
    frozen = read(FROZEN / "results/dec06/provenance-complete.json")
    source = (job / "services" / arm).resolve()
    service = {f"finserve/{p.name}": sha(p) for p in (source / "finserve").glob("*.py")}
    assert service == read(job / "manifests" / (arm + ".json"))
    if arm == "retained":
        assert service == read(Path("/root/autodl-tmp/v5-ablation-dec06.8Z6kbd/manifests/g.json"))
    evaluation = read(PREVIOUS / "outputs/release/summary.json")
    assert sha(PROTOCOL / "public1855.py") == evaluation["evaluation_sha256"]
    for name, value in frozen["suite_sha256"].items():
        assert sha(COMMON / name) == value
    sys.path[:0] = [str(source), str(PROTOCOL), str(COMMON)]
    import public1855 as public
    from finserve.web import make_model
    from experiment.literature_round.replay import inspect_sql
    from experiment.intent_round.audit_check import run as handoff16

    custody = importlib.util.spec_from_file_location("consent_eval", FROZEN / "runner-evidence.py")
    scorer = importlib.util.module_from_spec(custody)
    custody.loader.exec_module(scorer)
    model = make_model(argparse.Namespace(base="Qwen/Qwen3-14B", revision=REVISION,
                       adapter="/root/autodl-tmp/finservice/runs/14b-sft", four_bit=True,
                       device="cuda:0", history_turns=12))
    assert model.metadata == frozen["model_config"] and model.metadata["adapter_sha256"] == ADAPTER
    assert str(model.model.device) == "cuda:0"
    base = job / "results" / arm
    base.mkdir(parents=True, exist_ok=True)
    signature = dict(model=model.name, model_config=model.metadata, service_variant=arm,
                     service_sha256=service, panel_sha256=PANEL_SHA, device=str(model.model.device),
                     sql_audit=True, runner_sha256=sha(Path(__file__)), urgency_sha256=sha(job / "urgency-cases.json"),
                     audit16_sha256=sha(COMMON / "experiment/intent_round/audit.json"))
    for tag in (["regressions"] if arm=="retained" else ["panel", "regressions"]):
        data = job / ("customers16.jsonl" if tag=="panel" else "regressions.jsonl")
        rows = public.customer_records(data)
        if tag=="panel":
            assert len(rows)==16 and [r["id"] for r in rows]==plan["case_ids"]
            assert sha(data)==plan["customers16_sha256"]
        else:
            assert [r["id"] for r in rows]==["P363","P1425"]
            assert sha(data)==read(job / "regression-hash.json")["sha256"]
        wanted = {r["id"] for r in rows}
        raw = PREVIOUS / "customers.jsonl"
        assert sha(raw)==plan["customer_sha256"]
        assert rows==[obj for line in raw.read_bytes().splitlines() if (obj:=json.loads(line))["id"] in wanted]
        dest=base / tag
        dest.mkdir(exist_ok=True)
        summary=public.replay_records(rows, dest, model, dict(signature,data=sha(data)), len(rows), inspect_session=inspect_sql)
        assert summary["complete"] and summary["completed_dialogues"]==len(rows)
        assert summary["completed_turns"]==sum(len(r["customers"]) for r in rows)
    if arm in {"retained","strategy"}:
        urgency(model, job, base, inspect_sql)
        handoff16(model, base / "handoff16")
    if arm=="strategy":
        for day,digest in DAYS.items():
            path = SUITES / f"holdout-{day}.json"
            assert sha(path)==digest
            scorer.replay_panel(model, scorer.pair_cases(read(path)), base / (day+".json"))
        scorer.replay_panel(model, [("ordinary-lookup-exact", ["麻烦帮我查一下 T1001 的扣款明细","请替我对 T1001 提交核查申请"], None)],
                            base / "ordinary.json", expect_ordinary=True)
    assert service=={f"finserve/{p.name}":sha(p) for p in (source / "finserve").glob("*.py")}
    imports = scorer.module_map(source)
    assert all(service["finserve/"+Path(v["file"]).name]==v["sha256"] for v in imports.values())
    write(base / "complete.json", dict(signature, imports={k:v["sha256"] for k,v in imports.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",type=Path)
    parser.add_argument("arm",choices=["retained","guard","strategy"])
    args=parser.parse_args()
    with (args.job/"gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        evaluate(args.job.resolve(),args.arm)

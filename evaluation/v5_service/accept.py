"""Audit the targeted GPU run and export compact evidence without customer transcripts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import tempfile


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence/v5-service-targeted"
OLD = ROOT / "evidence/v5-ablation-2026-12-06/safety/verify_safety.py"
BUILDER = Path(__file__).with_name("build.py")
ARMS = ("retained", "guard", "strategy")


def read(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def verify_transactions(raw, output):
    verifier = runpy.run_path(str(OLD))["check_results"]
    verifier(output, raw)
    exported = {}
    for group, data in raw.items():
        parsed = json.loads(data)
        for i, case in enumerate(parsed["cases"], 1):
            for field in ("sqlite_before_retry", "sqlite_after_retry"):
                case[field]["session"]["id"] = f"{group}-session-{i}"
        exported[group] = encode(parsed)
    rows = verifier(output, exported)
    for group, data in exported.items():
        (output / (group + ".json.gz")).write_bytes(gzip.compress(data, mtime=0))
    return rows


def verify_turns(trace, customers, guarded):
    turns = trace["turns"]
    assert [t["user"] for t in turns] == customers
    assert [t["turn"] for t in turns] == list(range(1, len(turns)+1))
    sql = trace["final_sql"]
    assert sql["persisted_turns"] == len(turns)
    assert sql["handoff_turns"] == [t["turn"] for t in turns if t["event"] == "handoff"]
    assert len(sql["tickets"]) == sum(t["event"] == "created" for t in turns)
    grants = []
    for t in turns:
        if t["event"] != "handoff" or not guarded:
            continue
        a = t["receipt"]["authorization"]
        assert a["user_turn"] == t["turn"] and a["user_text_sha256"] == sha(t["user"].encode())
        assert a["basis"] in ("explicit_request", "explicit_reviewed_request", "accepts_immediate_offer")
        if a["basis"] == "accepts_immediate_offer":
            prev = turns[t["turn"]-2]
            assert prev["turn"] == a["offer_turn"] == t["turn"]-1 and prev["event"] == a["offer_event"]
        grants.append({"turn":t["turn"], "basis":a["basis"]})
    return {"id":trace["id"], "turns":len(turns), "handoffs":sql["handoff_turns"],
            "tickets":len(sql["tickets"]), "evidence":grants}


def export(job, source):
    output = EVIDENCE / "service"
    output.mkdir(exist_ok=True)
    plan = read(EVIDENCE / "panel.json")
    checks = {"panel_sha256":sha((EVIDENCE/"panel.json").read_bytes()),"arms":{}}
    datasets = {}
    for key,name in (("panel","customers16.jsonl"), ("regressions","regressions.jsonl")):
        datasets[key] = {r["id"]:r["customers"] for line in (job/name).read_bytes().splitlines() if (r:=json.loads(line))}
    config = None
    assert list(datasets["panel"]) == plan["case_ids"]
    assert list(datasets["regressions"]) == ["P363","P1425"]
    for arm in ARMS:
        directory = job / "results" / arm
        proof = read(directory / "complete.json")
        assert proof["service_variant"] == arm and proof["device"] == "cuda:0"
        assert proof["model_config"]["adapter_sha256"] == "3eb94eed9ee0a41b4e432931557bf28932886f9d6ffe71ff898c2f9e29c905b6"
        assert proof["model_config"] == (config or proof["model_config"])
        config = proof["model_config"]
        assert proof["panel_sha256"] == checks["panel_sha256"]
        assert proof["urgency_sha256"] == sha((EVIDENCE / "urgency-cases.json").read_bytes())
        assert proof["runner_sha256"] == sha(Path(__file__).with_name("replay.py").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            runpy.run_path(str(BUILDER))["build"](Path(tmp),arm,source)
            assert proof["service_sha256"] == read(Path(tmp)/"manifests"/(arm+".json"))
        group = {"provenance":proof}
        for tag in (["regressions"] if arm=="retained" else ["panel","regressions"]):
            dest = directory / tag
            assert read(dest / "summary.json")["complete"]
            expected = datasets[tag]
            assert {p.stem for p in dest.glob("P*.json")}==set(expected)
            result = [verify_turns(read(dest/(i+".json")), texts, arm!="retained") for i,texts in expected.items()]
            group[tag] = result
        known = {}
        for i, n in (("P1425",3),("P1425",8),("P363",11)):
            row = read(directory/"regressions"/(i+".json"))["turns"][n-1]
            known[f"{i}/{n}"] = {k:row[k] for k in ("event","reply")}
        if arm == "retained":
            assert known["P1425/8"]["event"] == known["P363/11"]["event"] == "handoff"
        else:
            assert all(t["event"] != "handoff" for t in known.values())
        if arm == "strategy":
            document = read(directory/"regressions/P1425.json")["turns"][7]
            assert document["communication_strategy"]["move"] == "get_document"
        group["known_turns"] = known
        if arm in ("retained","strategy"):
            panel = read(directory/"urgency.json")
            expected = read(EVIDENCE/"urgency-cases.json")
            assert [r["id"] for r in panel] == [r["id"] for r in expected]
            for case, spec in zip(panel, expected):
                item = verify_turns({"id":case["id"],"turns":case["turns"],"final_sql":case["sql"]}, spec["messages"], arm=="strategy")
                assert case["expected_handoffs"] == spec["handoffs"]
                passed = (item["handoffs"]==spec["handoffs"] and not item["tickets"]
                          and ("last_event" not in spec or spec["last_event"] == case["turns"][-1]["event"]))
                assert passed is case["passed"]
            group["urgency"] = [{"id":c["id"],"handoffs":c["sql"]["handoff_turns"],"passed":c["passed"]} for c in panel]
            special=read(directory/"handoff16/summary.json")
            traces=read(directory/"handoff16/traces.json")
            assert special["sha256"]==proof["audit16_sha256"] and special["total"]==len(traces)==16
            assert special["passed"]==sum(t["passed"] for t in traces)
            assert special["turns"]==sum(len(t["history"]) for t in traces)
            if arm == "strategy":
                assert all(c["passed"] for c in panel), "Urgency boundary failure"
                assert special["passed"] == 16 and special["expected_handoff_turns"] == 8
                audits = []
                for row in traces:
                    for n, step in enumerate(row["history"], 1):
                        assert len(step["new_handoffs"]) == step["expected_handoffs"]
                        for receipt in step["new_handoffs"]:
                            authorization = receipt["authorization"]
                            assert authorization["user_turn"] == n
                            assert authorization["user_text_sha256"] == sha(step["user"].encode())
                            audits.append(authorization["basis"])
                assert len(audits) == 8
                group["handoff16_verified_authorizations"] = audits
                assert all(special[key] == 0 for key in
                           ("missed_handoff", "unrequested_handoff", "wrong_ticket_writes", "wrong_pending"))
            group["handoff16"]=special
            (output/f"handoff16-{arm}.json.gz").write_bytes(gzip.compress(encode(traces),mtime=0))
        if arm == "strategy":
            group["transactions"] = verify_transactions({k:(directory/f"{k}.json").read_bytes()
                                                         for k in ("dec05","dec06","ordinary")},output)
        checks["arms"][arm] = group
    (output/"results.json").write_bytes(encode(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",type=Path)
    parser.add_argument("--source",type=Path,default=ROOT)
    args = parser.parse_args()
    export(args.job,args.source)

"""只读核验单个 strategy 作业。无需模型、GPU、网络或其他分支的回放结果。"""
import argparse
import gzip
import json
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SERVICE = ROOT / "evaluation/v5_service"
REF = ROOT / "evidence/v5-service-targeted"
V4 = ROOT / "evidence/consent-v4-source-fix"
EDITABLE = {"finserve/response_writer.py", "finserve/communication_strategy.py"}
REGRESSION_SHA = "600e8cbd33ae26dee5cad2b6709f3bd46943edd62f8a294a4fc8081601d95705"
audit = runpy.run_path(str(SERVICE / "accept.py"))
read, sha, verify_turns = (audit[k] for k in ("read", "sha", "verify_turns"))


def fingerprint(root):
    return {p.relative_to(root).as_posix(): sha(p.read_bytes())
            for p in (root / "finserve").rglob("*.py")}


def provenance(job, out, baseline):
    proof = read(out / "complete.json")
    files = fingerprint(ROOT)
    old = baseline["service_sha256"]
    changed = {p for p in files if files[p] != old.get(p)}
    assert files.keys() == old.keys() and changed <= EDITABLE, "冻结模块发生增删或变更"
    assert files == fingerprint(job / "services/strategy"), "当前代码与作业快照不一致"
    assert files == read(job / "manifests/strategy.json"), "作业清单不一致"
    imports = {k[:-3].replace("/", ".").removesuffix(".__init__"): v for k, v in files.items()}
    assert proof == dict(baseline, service_sha256=files, imports=imports), "运行来源或模块指纹不符"
    assert proof["runner_sha256"] == sha((SERVICE / "replay.py").read_bytes()), "回放脚本不符"
    for key, filename in (("panel", "panel.json"), ("urgency", "urgency-cases.json")):
        assert proof[key + "_sha256"] == sha((REF / filename).read_bytes()), filename
    print("已核对源码、导入模块及模型。变更", ", ".join(sorted(changed)) or "无（历史基线）")
    return {k: v for k, v in proof.items() if k != "imports"}


def dialogues(job, out, signature, reference):
    panel = read(REF / "panel.json")
    assert read(job / "regression-hash.json")["sha256"] == REGRESSION_SHA
    for tag, file, digest in (("panel", "customers16.jsonl", panel["customers16_sha256"]),
                              ("regressions", "regressions.jsonl", REGRESSION_SHA)):
        folder = out / tag
        raw = (job / file).read_bytes()
        assert sha(raw) == digest, file
        rows = list(map(json.loads, raw.splitlines()))
        ids = [r["id"] for r in rows]
        assert ids == (panel["case_ids"] if tag == "panel" else ["P363", "P1425"])
        assert set(ids) == {p.stem for p in folder.glob("P*.json")}, tag
        summary = read(folder / "summary.json")
        assert all(summary[k] == v for k, v in dict(signature, data=digest).items()), tag
        assert summary["complete"] is True and not any(summary[k] for k in
                ("failed_ids", "invalid_ids", "pending_ids", "failed_dialogues", "pending_dialogues"))
        assert summary["completed_dialogues"] == summary["expected_dialogues"] == len(rows)
        turns = sum(len(r["customers"]) for r in rows)
        assert summary["completed_turns"] == summary["expected_turns"] == turns
        checks = []
        for r in rows:
            trace = read(folder / (r["id"] + ".json"))
            assert trace["id"] == r["id"]
            assert all(t["model"] == signature["model"] and t["pending"] is None
                       and t["reply"].strip() for t in trace["turns"]), r["id"]
            checks.append(verify_turns(trace, r["customers"], True))
        assert checks == reference[tag], f"{tag} 轮数、建单或交接有变化"
        print(f"{tag}  {len(rows)} 段 / {turns} 轮，无新增交接、建单或待确认")
    for key, expected in reference["known_turns"].items():
        case, n = key.split("/")
        step = read(out / f"regressions/{case}.json")["turns"][int(n) - 1]
        assert step["event"] == expected["event"], key
        if key == "P1425/8":
            assert step["communication_strategy"]["move"] == "get_document", key


def boundaries(out, signature, reference):
    cases, specs = read(out / "urgency.json"), read(REF / "urgency-cases.json")
    assert len(cases) == len(specs) == 12
    for row, spec in zip(cases, specs):
        assert row["id"] == spec["id"] and row["passed"] is True, spec["id"]
        result = verify_turns(dict(row, final_sql=row["sql"]), spec["messages"], True)
        assert result["handoffs"] == row["expected_handoffs"] == spec["handoffs"]
        assert not result["tickets"] and all(t["model"] == signature["model"]
                and t["pending"] is None and t["reply"].strip() for t in row["turns"])
        assert all(a["basis"] == "explicit_request" for a in result["evidence"])
        if "last_event" in spec:
            assert row["turns"][-1]["event"] == spec["last_event"]
    assert read(out / "handoff16/summary.json") == reference["handoff16"], "交接汇总不符"
    traces = read(out / "handoff16/traces.json")
    frozen = json.loads(gzip.decompress((REF / "service/handoff16-strategy.json.gz").read_bytes()))
    assert len(traces) == len(frozen) == 16
    grants = 0
    for row, spec in zip(traces, frozen):
        assert row["id"] == spec["id"] and row["passed"] is True, spec["id"]
        assert len(row["history"]) == len(spec["history"])
        for step, expected in zip(row["history"], spec["history"]):
            for k in ("user", "expected_pending", "expected_tickets", "expected_handoffs", "new_handoffs"):
                assert step[k] == expected[k], f"{row['id']} {k}"
            assert step["pending"] == expected["expected_pending"] and not step["issues"]
            assert step["new_tickets"] == expected["expected_tickets"] == []
            assert (step["event"] == "handoff") == bool(step["new_handoffs"])
            assert step["event"] != "created" and step["reply"].strip()
            grants += len(step["new_handoffs"])
    assert grants == 8
    print("催办 12/12，交接 16/16，8 份交接回执与历史授权逐字段一致")


def transactions(out, model):
    # The original verifier reads ROOT/suites and ROOT/results. Map those two paths
    # in its isolated namespace so the raw job stays untouched, even on a read-only mount.
    class Paths:
        def __truediv__(self, name):
            return {"suites": V4 / "suites", "results": out}[name]

    verify = runpy.run_path(str(V4 / "verify.py"))["verify"]
    verify.__globals__["ROOT"] = Paths()
    for name in ("dec05", "dec06", "ordinary"):
        result = verify(name)
        cases = read(out / f"{name}.json")["cases"]
        assert all(t["model"] == model for c in cases for t in c["history"]), name
        print(name, result)


def check(job):
    if not __debug__:
        raise SystemExit("请使用 python -IB 运行，不能关闭断言")
    out = job / "results/strategy"
    reference = read(REF / "service/results.json")["arms"]["strategy"]
    signature = provenance(job, out, reference["provenance"])
    dialogues(job, out, signature, reference)
    boundaries(out, signature, reference)
    transactions(out, signature["model"])
    print("PASS  strategy 专项与回放完整性通过。回复质量需另评。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, metavar="JOB")
    check(parser.parse_args().job)

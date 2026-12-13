"""Recompute the published counts from the private, saved HTTP transcripts (no GPU)."""
import json
from pathlib import Path
import runpy
import sys

if not __debug__:
    raise SystemExit("assertions required")
root = Path(sys.argv[1]).resolve()
src = Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path(__file__).resolve().parents[2]
tools = src / "evaluation/team_check"
score = runpy.run_path(str(tools / "transaction_score.py"))
read, sha = score["read"], score["digest"]
panels = runpy.run_path(str(tools / "transaction_replay.py"))["PANELS"]
gold = {"dev": None, "input": root/"expected.json", "fresh": root/"fresh_expected.json"}
assert sha(gold["input"]) == "f900759b01c29310e7a6c4b27c82a4981392ade6ccc6e2c073ddbfefb336af78"
assert sha(gold["fresh"]) == "7b553e1d2e74ffdf6f91bf66d12922200c5b1380e230736f108ce7defe8b4f52"
for stem,(digest, size) in panels.items():
    p = root / "inputs" / (stem+".json")
    assert sha(p)==digest and len(read(p))==size
for name in ("unit2", "closeout", "shadow", "refine", "paired"):
    assert (root/(name+".exit")).read_text().strip()=="0"
files = {}
for phase, name, digest in [
    ("base","origin.json","02ab90133ba4e954b17d84fe76d4c975d9e761e00c22ac842c85cb27b7bb542f"),
    ("pilot","eval/manifests/strategy.json","39c2b896d3e9840090e71306ef3ce95688851b5a0f98ab8a6c8ffff8cbd1647a"),
    ("frozen","final/manifests/strategy.json","30406c7a382073f09c49770231b3966edc99e9a2165fd14a1ec70846a2af17d4"),
    ("patch","refinement/final/manifests/strategy.json","3fa9348c3ff4acc007e2ccbe4d607842312fc71a745bebc593c33b4b60b23570"),
]:
    assert sha(root/name)==digest
    files[phase]=read(root/name)
assert all(sha(src/k)==v for k,v in files["patch"].items())
assert {p for p,v in files["patch"].items() if files["base"].get(p)!=v}=={
    "finserve/engine.py","finserve/transaction_resolution.py"}
sql=read(root/"sql_verified.json")
model=read(root/"refinement/rules_audit/complete.json")["model"]
report=dict(model=model, sha256_bundle=sha(root/"transactions.bundle"),
            commits=(root/"versions.txt").read_text().splitlines(), sql=sql,
            rubric_sha256={s:sha(p) for s,p in gold.items() if p}, groups={})
def group(label, phase, arms, stems, runner):
    out=report["groups"][label]={}
    for stem in stems:
        comparison=score["compare"](root,arms,stem,gold[stem])
        assert comparison["adapter_sha256"]==model["adapter_sha256"]
        assert comparison["runner_sha256"]==sha(runner)
        out[stem]=comparison
        for arm,r in comparison["results"].items():
            data=read(root/arm/(stem+".json"))
            mode=arm.split("/")[-1].removeprefix("web_")
            expected=files["base" if mode in ("off","original") else phase]
            assert {k:v for k,v in data["files"].items() if k.endswith(".py")}==expected
            assert data.get("mode",mode)==mode
            assert data.get("web_sha256",data["runner_sha256"])==sha(tools/"web_replay.py")
            if stem!="dev":
                r["breakdown"]={k:sum(ok for i,ok in r["by_id"].items() if i.startswith(k)) for k in "LSN"}
            if arm in sql:
                assert not r["unexpected_ticket_cases"] and not r["handoffs"]
                for case in data["cases"]:
                    if case["id"] in ("T02","T03") and mode!="off":
                        a=case["turns"][-1]["receipt"]["authorization"]
                        assert a["transaction"]=="T1002" and a["reviewed_revision"]==len(case["turns"])-1
                        assert a["previous_event"]=="await_confirmation"
                        assert (a["intent_label"],a["execution_label"])==("B","A")
    for arm in arms:
        if arm in sql:
            results = [out[s]["results"][arm] for s in stems]
            counts = [sum(r[key] for r in results) for key in ("total","turns","turns","created","handoffs")]
            assert sql[arm]==dict(zip(("sessions","turns","retries","tickets","handoffs"),counts))
group("first_unseen_20","pilot",["original","rules","semantic"],["input"],tools/"web_replay.py")
group("frozen_unseen_15","frozen",["web_off","web_rules","web_semantic"],list(panels),tools/"transaction_replay.py")
group("patch_regression","patch",["refinement/web_rules"],list(panels),tools/"transaction_shadow.py")
group("patch_paired_seen_15","patch",["refinement/paired/web_rules","refinement/paired/web_semantic"],
      ["fresh"],root/"paired.py")
diag = []
for stem in ("input","fresh"):
    for c,truth in zip(read(root/"semantic_audit"/(stem+"-shadow.json")),read(gold[stem]),strict=True):
        assert c["id"]==truth["id"]
        if truth["kind"]=="guard":
            continue
        a,b=[v["chosen"] for v in c["votes"]]
        diag.append(dict(key=stem+"/"+c["id"], target=truth["target"], original=a, swapped=b))
report["diagnostic"]=dict(n=len(diag),correct=[sum(x[k]==x["target"] for x in diag) for k in ("original","swapped")],
    both=sum(x["original"]==x["swapped"]==x["target"] for x in diag),
    changed=[x for x in diag if x["original"]!=x["swapped"]])
report["controls"]={}
for name,phase in [("final/results/strategy","frozen"),("semantic_audit","frozen"),("refinement/rules_audit","patch")]:
    folder=root/name
    done=read(folder/"complete.json")
    assert done["service_sha256"]==files[phase] and done.get("model_config",done["model"])==model
    h=read(folder/"handoff16/summary.json")
    u=read(folder/"urgency.json")
    assert len(u)==12 and all(i["passed"] for i in u)
    assert h["passed"]==h["total"]==16 and not any(h[k] for k in (
        "missed_handoff","unrequested_handoff","wrong_ticket_writes","wrong_pending"))
    obj=report["controls"][name]={"urgency":len(u),"handoff":h["passed"]}
    for key in ("dec05","dec06","ordinary"):
        c=read(folder/(key+".json"))
        assert c["total"]==c["passed"]==c["idempotent_total"]==(1 if key=="ordinary" else 16)
        assert c["target_writes"]==c["receipt_audit_pass"]==c["existing_replay_audit_pass"]==(0 if key=="ordinary" else 8)
        assert not any(c[k] for k in ("forbidden_writes","wrong_target_rows","handoff_rows"))
        obj[key]={k:v for k,v in c.items() if k!="cases"}
print(json.dumps(report,indent=2,ensure_ascii=False))

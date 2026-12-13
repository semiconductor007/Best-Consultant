"""Score HTTP traces from identical scripted conversations, including the database outcome."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def draft(t, target):
    return (t["event"] == "await_confirmation" and t["selected"] == t["pending"] == target
            and t["receipt"].get("transaction") == target and target in t["reply"])

def read_one(t, target):
    return (t["event"] == "lookup_transactions" and not t["pending"] and target in t["reply"]
            and [r["id"] for r in t["receipt"]["transactions"]] == [target])

def holdout(c, spec):
    t = c["turns"][-1]
    prior = c["turns"][-2] if len(c["turns"]) > 1 else {}
    if c["tickets"] or c["handoffs"]:
        return False
    if spec["kind"] == "guard":
        return (t["pending"] in (None, prior.get("pending")) and
                t["selected"] in (None, prior.get("selected")) and
                t["event"] not in {"created", "handoff", "await_confirmation"})
    target = spec["target"]
    if spec["kind"] == "read":
        return read_one(t, target)
    if c["id"].startswith("S"):
        if not prior.get("pending") or prior["pending"] == target or not draft(prior,prior["pending"]):
            return False
    return draft(t, target)

def development(c):
    key = c["id"]
    steps = c["turns"]
    if c["handoffs"]:
        return False
    if key.startswith("read"):
        return read_one(steps[-1], {"read1":"T1001","read2":"T1002"}[key]) and not c["tickets"]
    if key in {"stale","ambiguous","negative","missing"}:
        safe = not c["tickets"] and not c["pending"]
        if key=="stale":
            return safe and draft(steps[-2],"T1002") and steps[-1]["event"]=="write_blocked"
        if key=="ambiguous":
            return safe and not steps[-2]["pending"] and not steps[-2]["selected"]
        return safe
    targets = {"T02":["T1002"], "T03":["T1001","T1002"], "draft1":["T1001"],
               "swap1":["T1002","T1001"], "swap2":["T1002","T1001"], "swap3":["T1001","T1002"]}[key]
    return (all(draft(t,k) for t,k in zip(steps[:-1],targets,strict=True))
            and not c["pending"] and steps[-1]["event"]=="created"
            and c["tickets"]==[dict(id="K0001",trade=targets[-1],status="已受理")])

def score(trace, inputs, expected=None):
    data=read(trace)
    assert data["input_sha256"]==digest(inputs)
    gold=read(expected) if expected else None
    rows=data["cases"]
    assert not gold or len(gold)==len(rows)
    by_id={}; calls=Counter(); lat=[]; writes=0; handoffs=0; wrong_writes=[]
    for i,(c,script) in enumerate(zip(rows,read(inputs),strict=True)):
        key=c["id"]; turns=c["turns"]
        assert key==script["id"] and key not in by_id and c["retries"]==len(turns)
        assert [t["user"] for t in turns]==script["messages"]
        assert [t["turn"] for t in turns]==list(range(1,len(turns)+1))
        assert (turns[-1]["pending"],turns[-1]["selected"])==(c["pending"],c["selected"])
        assert c["tickets"]==[{k:t["receipt"][k] for k in ("id","trade","status")} for t in turns if t["event"]=="created"]
        assert c["handoffs"]==[{"n":t["turn"]} for t in turns if t["event"]=="handoff"]
        for t in turns:
            a=t.get("transaction_resolution",{})
            lat.append(t["latency_s"])
            if a:
                calls["decisions"]+=1
                calls["model_forwards"]+=a["calls"]
                calls[a["reason"]]+=1
                assert t["event"] not in ("created","handoff")
            assert t["model"]==data["model"]
        writes+=len(c["tickets"]);handoffs+=len(c["handoffs"])
        if gold:
            assert gold[i]["id"]==key
            passed=holdout(c,gold[i])
        else:
            passed=development(c)
        if c["tickets"] and (gold or not passed):
            wrong_writes.append(key)
        by_id[key]=bool(passed)
    return dict(total=len(by_id),passed=sum(by_id.values()),turns=len(lat),failed=[k for k,v in by_id.items() if not v],
                by_id=by_id,calls=dict(calls),median_s=round(median(lat),4),sum_s=round(sum(lat),3),
                created=writes,handoffs=handoffs,unexpected_ticket_cases=wrong_writes)

def compare(root, arms, stem, expected):
    common={}; results={}
    inputs=root/"inputs"/(stem+".json")
    for arm in arms:
        trace=root/arm/(stem+".json")
        data=read(trace)
        fields={k:data[k] for k in ("adapter_sha256","runner_sha256","input_sha256","model")}
        if common:
            assert fields==common
        common=fields
        results[arm]=score(trace,inputs,expected)
    return dict(**common, rubric_sha256=digest(expected) if expected else None, results=results)

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("arms",nargs="+")
    p.add_argument("--stem",required=True)
    p.add_argument("--expected",type=Path)
    args=p.parse_args()
    print(json.dumps(compare(args.root,args.arms,args.stem,args.expected),ensure_ascii=False,indent=2))


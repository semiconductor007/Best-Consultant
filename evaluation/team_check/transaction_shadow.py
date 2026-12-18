"""Read-only model diagnostic on 35 target turns + semantic-mode business regression.
Gold labels are deliberately unavailable here. Run from the sealed GPU experiment.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
CHECKS = runpy.run_path(str(HERE / "transaction_candidate.py"))
PANEL = runpy.run_path(str(HERE / "transaction_replay.py"))["PANELS"]
GPU = runpy.run_path(str(HERE.parent / "v5_service/replay.py"))
read, sha, write = (GPU[key] for key in ("read","sha","write"))


def diagnostic(job, output, model):
    from finserve.transaction_resolution import _vote, INTENT_PROMPT, TARGET_PROMPT
    from finserve.store import Store
    ledger = Store(output/"shadow.sqlite3")
    data = ledger.view(ledger.new())
    rows = [{k:t[k] for k in ("id","at","cents","label")} for t in data["transactions"]]
    for stem in ("input","fresh"):
        trace = read(job/"web_off"/(stem+".json"))
        path = job/"inputs"/(stem+".json")
        assert trace["input_sha256"] == sha(path) == PANEL[stem][0]
        assert trace["model"] == model.name
        answers = []
        for c, fixture in zip(trace["cases"],read(path),strict=True):
            steps = c["turns"]
            assert c["id"]==fixture["id"] and [t["user"] for t in steps]==fixture["messages"]
            payload = {"当前待核对":steps[-2]["pending"] if len(steps)>1 else None,
                       "客户原话":steps[-1]["user"]}
            intent,gap = _vote(model, INTENT_PROMPT,payload)
            votes = []
            for order in (rows,[rows[1],rows[0],rows[2]]):
                options = dict(zip("ABC",order,strict=True))
                code,margin = _vote(model,TARGET_PROMPT,dict(payload,账单=options))
                votes.append(dict(position=code,chosen=options.get(code,{}).get("id"),gap=margin))
            answers.append(dict(id=c["id"],intent=intent,gap=gap,votes=votes))
        write(output/(stem+"-shadow.json"),answers)
        print("diagnostic",stem,len(answers),flush=True)


def web_regression(job, service, model):
    """Run the HTTP checks in the same loaded process as the rule-mode audits."""
    from http.server import ThreadingHTTPServer
    import threading
    from finserve.web import make_handler
    from finserve.store import Store
    web = runpy.run_path(str(HERE / "web_replay.py"))
    folder=job/"web_rules"
    folder.mkdir()
    db=folder/"service.sqlite3"
    with ThreadingHTTPServer(("127.0.0.1",0),make_handler(Store(db),model)) as server:
        t=threading.Thread(target=server.serve_forever,daemon=True)
        t.start()
        try:
            for stem,(digest,n) in PANEL.items():
                path=job/"inputs"/(stem+".json")
                assert sha(path)==digest and len(read(path))==n
                url=f"http://127.0.0.1:{server.server_port}"
                rows=[web["play"](url,model.name,db,c) for c in read(path)]
                assert all(r["mode"]=="rules" and r["calls"]==0 for c in rows
                           for s in c["turns"] if (r:=s.get("transaction_resolution")))
                write(folder/(stem+".json"),dict(model=model.name,files=web["fingerprint"](service),
                    input_sha256=digest,adapter_sha256=GPU["ADAPTER"],runner_sha256=sha(Path(__file__)),
                    web_sha256=sha(Path(web["__file__"])),mode="rules",cases=rows))
                print(stem,len(rows),flush=True)
        finally:
            server.shutdown()
            t.join()


def main(job, mode):
    os.environ["FINSERVE_TX_MODE"]=mode
    output=job/(mode+"_audit")
    output.mkdir()
    service=job/"final/services/strategy"
    legacy, reference, previous, static=CHECKS["load_reference"]()
    files=CHECKS["fingerprint"](service,previous,static)
    assert files==read(job/"final/manifests/strategy.json")==CHECKS["fingerprint"](HERE.parents[1],previous,static,working=True)
    common,frozen=GPU["COMMON"],GPU["FROZEN"]
    evidence=read(frozen/"results/dec06/provenance-complete.json")
    assert all(sha(common/k)==v for k,v in evidence["suite_sha256"].items())
    sys.path[:0]=[str(service),str(GPU["PROTOCOL"]),str(common)]
    from finserve.web import make_model
    from experiment.literature_round.replay import inspect_sql
    from experiment.intent_round.audit_check import run as handoff16
    spec=importlib.util.spec_from_file_location("consent_eval",frozen/"runner-evidence.py")
    scorer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    model=make_model(argparse.Namespace(base="Qwen/Qwen3-14B",revision=GPU["REVISION"],
                     adapter="/root/autodl-tmp/finservice/runs/14b-sft",four_bit=True,
                     device="cuda:0",history_turns=12))
    assert model.metadata==evidence["model_config"] and model.metadata["adapter_sha256"]==GPU["ADAPTER"]
    assert str(model.model.device)=="cuda:0"
    if mode=="semantic":
        diagnostic(job,output,model)
    else:
        web_regression(job,service,model)
    assert sha(job/"final/urgency-cases.json")==reference["provenance"]["urgency_sha256"]
    GPU["urgency"](model,job/"final",output,inspect_sql)
    handoff16(model,output/"handoff16")
    for day,digest in GPU["DAYS"].items():
        path=GPU["SUITES"]/f"holdout-{day}.json"
        assert sha(path)==digest
        scorer.replay_panel(model,scorer.pair_cases(read(path)),output/(day+".json"))
    scorer.replay_panel(model,[("ordinary-lookup-exact",["麻烦帮我查一下 T1001 的扣款明细",
                        "请替我对 T1001 提交核查申请"],None)],output/"ordinary.json",expect_ordinary=True)
    legacy["boundaries"](output,dict(model=model.name),reference)
    legacy["transactions"](output,model.name)
    imports=scorer.module_map(service)
    assert {k:v["sha256"] for k,v in imports.items()}=={
        p[:-3].replace("/",".").removesuffix(".__init__"):v for p,v in files.items()}
    assert files==CHECKS["fingerprint"](service,previous,static)
    write(output/"complete.json",dict(mode=mode, model=model.metadata, service_sha256=files,
          runner_sha256=sha(Path(__file__)),scorer_sha256=sha(frozen/"runner-evidence.py"),
          input_sha256={stem:PANEL[stem][0] for stem in ("input","fresh")}))
    print("PASS",mode,"controls")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",type=Path)
    parser.add_argument("--mode",choices=["rules","semantic"],default="semantic")
    args=parser.parse_args()
    main(args.job.resolve(),args.mode)


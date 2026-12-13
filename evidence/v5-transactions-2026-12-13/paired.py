"""Compare both transaction modes with the same loaded model on the 15 now-seen cases."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import threading
from http.server import ThreadingHTTPServer

job = Path(__file__).resolve().parent
tools = job / "release_src/evaluation/team_check"
replay = runpy.run_path(str(tools / "transaction_replay.py"))
web = replay["WEB"]
sha = web["sha"]
root = job / "refinement"
service = root / "final/services/strategy"
fixture = job / "inputs/fresh.json"
digest, size = replay["PANELS"]["fresh"]
cases = json.loads(fixture.read_bytes())
assert __debug__ and sha(fixture) == digest and len(cases) == size == 15
files = web["fingerprint"](service)
manifest = json.loads((root / "final/manifests/strategy.json").read_bytes())
assert {k:v for k,v in files.items() if k.endswith(".py")} == manifest
sys.path.insert(0, str(service))
from finserve.web import make_model, make_handler
from finserve.store import Store

model = make_model(argparse.Namespace(base="Qwen/Qwen3-14B",revision=web["REVISION"],
      adapter=sys.argv[1],four_bit=True,device="cuda:0",history_turns=12))
assert str(model.model.device)=="cuda:0"
assert model.metadata == json.loads((root/"rules_audit/complete.json").read_bytes())["model"]
for mode in ("semantic", "rules"):
    os.environ["FINSERVE_TX_MODE"]=mode
    folder = root / "paired" / ("web_" + mode)
    folder.mkdir(parents=True)
    db = folder / "service.sqlite3"
    with ThreadingHTTPServer(("127.0.0.1",0),make_handler(Store(db),model)) as server:
        worker = threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            url=f"http://127.0.0.1:{server.server_port}"
            rows = [web["play"](url,model.name,db,c) for c in cases]
        finally:
            server.shutdown()
            worker.join()
    audits=[s["transaction_resolution"] for c in rows for s in c["turns"] if "transaction_resolution" in s]
    assert audits and all(a["mode"]==mode for a in audits)
    assert bool(sum(a["calls"] for a in audits))==(mode=="semantic")
    assert web["fingerprint"](service) == files
    payload=dict(model=model.name,files=files,mode=mode,adapter_sha256=web["ADAPTER"],
                 runner_sha256=sha(Path(__file__)),web_sha256=sha(Path(web["__file__"])),
                 input_sha256=digest,cases=rows)
    (folder/"fresh.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    print("PASS replay",mode,len(rows),flush=True)

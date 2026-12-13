"""Replay only the three hashed transaction scripts. One isolated web/SQLite process per arm."""
import argparse
import json
import os
from pathlib import Path
import runpy

WEB = runpy.run_path(str(Path(__file__).with_name("web_replay.py")))
SHA = WEB["sha"]
PANELS = {
    "dev": ("66f82efc6237eecc1a91211aca15693d8f85537fa02e52c2c0759dc8df859336",12),
    "input": ("de3a24c1bf90bda0c5525357cc1561d7e0bb00c1ba8aa89dba8ebaeb181ecee5",20),
    "fresh": ("5da48e74448491b1f9ab0f6377345afe1c15bc1a9fd516ca7fbd13785760a454",15),
}

def run(root, source, output, arm, adapter):
    manifest = root / ("origin.json" if arm=="off" else "final/manifests/strategy.json")
    files = WEB["fingerprint"](source)
    assert {k:v for k,v in files.items() if k.endswith(".py")} == json.loads(manifest.read_bytes())
    groups = {}
    for name, (digest, n) in PANELS.items():
        f = root/"inputs"/(name+".json")
        assert SHA(f)==digest
        rows=json.loads(f.read_bytes())
        assert len(rows)==len({r["id"] for r in rows})==n
        assert all(1<=len(r["messages"])<=4 for r in rows)
        groups[name]=rows
    os.environ["FINSERVE_TX_MODE"]=arm
    output.mkdir(exist_ok=False)
    db = output / "service.sqlite3"
    with WEB["server"](source,db,adapter) as (url, model, config):
        for stem, rows in groups.items():
            results = [WEB["play"](url,model,db,c) for c in rows]
            assert files == WEB["fingerprint"](source)
            audits=[t["transaction_resolution"] for r in results for t in r["turns"]
                    if "transaction_resolution" in t]
            if arm == "off":
                assert not audits
            else:
                assert audits and all(a["mode"]==arm for a in audits)
                assert bool(sum(a["calls"] for a in audits))==(arm=="semantic")
            payload = dict(model=model, config=config, files=files, mode=arm,
                           input_sha256=PANELS[stem][0], adapter_sha256=WEB["ADAPTER"],
                           runner_sha256=SHA(Path(__file__)), web_sha256=SHA(Path(WEB["__file__"])),
                           cases=results)
            (output / f"{stem}.json").write_text(json.dumps(payload, ensure_ascii=False,indent=2)+"\n")
            print(stem,arm,model,len(results),sum(len(r["turns"]) for r in results), flush=True)

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=["off","rules","semantic"])
    p.add_argument("adapter",type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    source=root/("base" if args.arm=="off" else "final/services/strategy")
    run(root,source,root/("web_"+args.arm),args.arm,args.adapter.resolve())


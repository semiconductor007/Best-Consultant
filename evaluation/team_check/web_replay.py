"""Replay fixed, small customer scripts through the application's real HTTP endpoints."""
import argparse
from contextlib import contextmanager
import hashlib
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import re
import select
import sqlite3
import subprocess
import sys
from urllib.request import build_opener, HTTPCookieProcessor, ProxyHandler, Request


ADAPTER = "3eb94eed9ee0a41b4e432931557bf28932886f9d6ffe71ff898c2f9e29c905b6"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(service):
    return {str(p.relative_to(service)): sha(p) for p in sorted((service / "finserve").rglob("*"))
            if p.is_file() and (p.suffix == ".py" or "static" in p.parts)}


@contextmanager
def server(service, db, adapter):
    args = [sys.executable, "-B", "-u", "-m", "finserve.web",
            "--host", "127.0.0.1", "--port", "0", "--db", str(db)]
    name = "rules"
    if adapter:
        assert sha(adapter / "adapter_model.safetensors") == ADAPTER
        name = "Qwen3-14B+lora:" + ADAPTER[:12]
        args += ["--base", "Qwen/Qwen3-14B", "--revision", REVISION, "--adapter", str(adapter),
                 "--four-bit", "--device", "cuda:0", "--history-turns", "12"]
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONSAFEPATH"}}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    proc = subprocess.Popen(args, cwd=service, stdout=subprocess.PIPE, text=True, env=env)
    try:
        assert select.select([proc.stdout], [], [], 300)[0], "web startup timeout"
        line = proc.stdout.readline().strip()
        match = re.fullmatch(r"(http://127\.0\.0\.1:\d+)\s+model=" + re.escape(name), line)
        assert match, f"unexpected service {line!r}"
        yield match[1], name, args[4:]
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdout.close()


def play(url, name, db, case):
    jar = CookieJar()
    client = build_opener(ProxyHandler({}), HTTPCookieProcessor(jar))

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(url + "/api/" + path, data=data, headers={"Content-Type": "application/json"})
        with client.open(req, timeout=90) as response:
            return json.load(response)

    state = call("new", {})
    assert state["revision"] == 0 and state["model"] == name and not state["tickets"]
    sid = next(c.value for c in jar if c.name == "fin_session")
    turns = []
    for n, msg in enumerate(case["messages"], 1):
        body = {"text": msg, "requestId": f"q{n}", "revision": n - 1}
        answer = call("chat", body)
        assert answer == call("chat", body), "retry changed the result"
        state = call("state")
        turn = answer["turn"]
        turns.append(turn)
        assert state == answer["state"] and state["revision"] == n and state["history"] == turns
        assert turn["user"] == msg and turn["model"] == name and turn["reply"].strip()
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        def select_rows(fields, table, order):
            return [dict(r) for r in con.execute(
                f"SELECT {fields} FROM {table} WHERE session=? ORDER BY {order}", (sid,))]
        tickets = select_rows("id,trade,status", "tickets", "id")
        handoffs = select_rows("n", "handoffs", "n")
        stored = select_rows("result", "turns", "n")
        assert tickets == state["tickets"] and [json.loads(x["result"]) for x in stored] == turns
        assert [x["n"] for x in handoffs] == [x["turn"] for x in turns if x["event"] == "handoff"]
        assert len(tickets) == sum(t["event"] == "created" for t in turns)
    return dict(id=case["id"], turns=turns, tickets=tickets, handoffs=handoffs,
                pending=state["pending"], selected=state["selected"], retries=len(turns))


def run(service, inputs, out, adapter):
    groups = {}
    for path in inputs:
        cases = json.loads(path.read_bytes())
        assert path.stem not in groups and 1 <= len(cases) <= 24
        assert len({c["id"] for c in cases}) == len(cases)
        assert all(isinstance(c["messages"], list) and 1 <= len(c["messages"]) <= 20
                   and all(isinstance(x, str) and x.strip() for x in c["messages"]) for c in cases)
        groups[path.stem] = (sha(path), cases)
    assert sum(len(c) for _, c in groups.values()) <= 32
    files = fingerprint(service)
    out.mkdir(parents=True, exist_ok=False)
    db = out / "service.sqlite3"
    with server(service, db, adapter) as (url, name, config):
        for stem, (digest, cases) in groups.items():
            results = [play(url, name, db, c) for c in cases]
            assert files == fingerprint(service)
            payload = dict(model=name, config=config, files=files, input_sha256=digest,
                           adapter_sha256=ADAPTER if adapter else None,
                           runner_sha256=sha(Path(__file__)), cases=results)
            (out / f"{stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            print(stem, name, len(results), sum(len(r["turns"]) for r in results), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    run(args.service.resolve(), args.inputs, args.out.resolve(), args.adapter and args.adapter.resolve())


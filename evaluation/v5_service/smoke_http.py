"""Smoke-test python -m finserve.web using temporary loopback ports and SQLite only."""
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
import tempfile
from urllib.request import build_opener, HTTPCookieProcessor, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]


def check(value, message):
    if not value:
        raise AssertionError(message)


def launch(source, db, port):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONSAFEPATH"):
        env.pop(key, None)
    return subprocess.Popen([sys.executable, "-m", "finserve.web", "--host", "127.0.0.1",
                             "--port", str(port), "--db", str(db)], cwd=source, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@contextmanager
def server(source, db):
    proc = launch(source, db, 0)
    try:
        check(select.select([proc.stdout], [], [], 10)[0], "server did not announce an address")
        line = proc.stdout.readline().strip()
        match = re.fullmatch(r"(http://127\.0\.0\.1:(\d+))\s+model=rules", line)
        check(match and int(match[2]) != 0, f"unexpected startup line: {line!r}")
        yield match[1], int(match[2])
    finally:
        stop(proc)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    proc.stdout.close()
    proc.stderr.close()


def call(client, url, path, body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = Request(url + path, data=data, headers={"Content-Type": "application/json"} if data else {})
    with client.open(request, timeout=5) as response:
        raw = response.read().decode()
        return json.loads(raw) if path.startswith("/api/") else raw


def chat(client, url, message, key, revision):
    return call(client, url, "/api/chat", {"text": message, "requestId": key, "revision": revision})


def smoke(service):
    old = ROOT / "versions/v4-sourcefix"
    with tempfile.TemporaryDirectory(prefix="finserve-http-") as temp:
        db = Path(temp) / "service.sqlite"
        jar = CookieJar()
        client = build_opener(ProxyHandler({}), HTTPCookieProcessor(jar))
        with server(old, db) as (url, _):
            call(client, url, "/api/new", {})
            old_turn = chat(client, url, "请帮我查交易明细。", "legacy-read", 0)["turn"]
            check(old_turn["event"] == "lookup_transactions" and "communication_strategy" not in old_turn,
                  "invalid V4 fixture")
        with server(service, db) as (url, port):
            old_state = call(client, url, "/api/state")
            check(old_state["revision"] == 1 and old_state["history"] == [old_turn], "V4 session changed")
            resumed = chat(client, url, "请帮我查已有工单的进度。", "new-read", 1)
            check(resumed["state"]["revision"] == 2 and resumed["turn"]["event"] == "lookup_tickets",
                  "could not continue V4 session")
            state = call(client, url, "/api/new", {})
            check(state["revision"] == 0 and state["model"] == "rules" and not state["tickets"], "wrong new session")
            sid = next(c.value for c in jar if c.name == "fin_session")
            first = chat(client, url, "合同已经等了几天，请尽快帮我处理。", "contract", 0)["turn"]
            check(first["event"] not in ("offer_handoff", "handoff"), "unexpected escalation on urgency")
            with sqlite3.connect(db) as sql:
                check(sql.execute("SELECT count(*) FROM handoffs WHERE session=?", (sid,)).fetchone()[0] == 0,
                      "handoff written on urgency")
            request = "请现在给我转人工。"
            done = chat(client, url, request, "transfer", 1)
            audit = done["turn"]["receipt"]["authorization"]
            check(done["turn"]["event"] == "handoff" and audit["basis"] == "explicit_request" and
                  audit["user_turn"] == 2 and audit["user_text_sha256"] == hashlib.sha256(request.encode()).hexdigest(),
                  "incomplete consent evidence")
            check(chat(client, url, request, "transfer", 1) == done, "retry changed the original outcome")
            state = call(client, url, "/api/state")
            check(state["revision"] == 2 and state["history"] == [first, done["turn"]], "stored turns differ")
            for turn in state["history"]:
                check(isinstance(turn.get("communication_strategy"), dict), "missing structured strategy audit")
                check(not re.search(r"communication_strategy|authorization|user_text_sha256|\[(?:GT|IV|EM|RP|PR|PS|ID|RI|FR|AC|RC)\]|策略[：:]", turn["reply"]),
                      "internal label exposed in visible reply")
            check('id="messages"' in call(client, url, "/") and
                  re.search(r'bubble\("客服",\s*turn\.reply,\s*false\)', call(client, url, "/ui.js")),
                  "browser does not display the checked reply field")
            with sqlite3.connect(db) as sql:
                rows = sql.execute("SELECT n,summary FROM handoffs WHERE session=?", (sid,)).fetchall()
                check(len(rows) == 1 and rows[0][0] == 2 and json.loads(rows[0][1]) == done["turn"]["receipt"],
                      "handoff not recorded exactly once with matching receipt")
                check(sql.execute("SELECT count(*) FROM turns WHERE session=?", (sid,)).fetchone() == (2,) and
                      sql.execute("SELECT count(*) FROM tickets WHERE session=?", (sid,)).fetchone() == (0,),
                      "unexpected side effects")
            other = launch(service, Path(temp) / "unused.sqlite", port)
            try:
                _, error = other.communicate(timeout=10)
                check(other.returncode != 0 and "Address already in use" in error, "unexpected port collision result")
            finally:
                stop(other)
            check(call(client, url, "/api/state") == state, "incumbent server affected by collision")
    package = service / "finserve"
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))}
    return dict(passed=True, backend="rules", entrypoint="python -m finserve.web", service=service.name,
                source_sha256=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
                smoke_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                legacy_state_reopened=True, legacy_turn_continued=True, urgency_event=first["event"],
                explicit_consent_basis=audit["basis"], retried_identical=True, stored_turns=2, stored_handoffs=1,
                stored_tickets=0, ui_reply_and_audit_separated=True, port_collision_isolated=True,
                child_servers_stopped=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(smoke(args.service.resolve()), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding="utf8")
    print(result, end="")

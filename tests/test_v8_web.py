import http.cookiejar
import json
import os
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from finserve.backend import Rules
from finserve.store import Store
from finserve.web import make_handler, runtime_status


class _FakeNeural:
    name = "Qwen3-14B+lora:434ed3df7acb"
    gen_mode = "strategy"
    metadata = {"adapter_sha256": "434ed3df7acbc724ce659827feb6486a82bab7f799baba65d771760b0540d34f", "gen_mode": "strategy"}


class TestV8Web(unittest.TestCase):
    def test_degraded_badge_without_bert(self):
        old_m = os.environ.get("FINSERVE_V8_FUSE_MODE")
        old_c = os.environ.get("FINSERVE_V8_BERT_CKPT")
        try:
            os.environ["FINSERVE_V8_FUSE_MODE"] = "full12"
            os.environ["FINSERVE_V8_BERT_CKPT"] = "/tmp/nonexistent_bert_v8.pt"
            rt = runtime_status(_FakeNeural())
            self.assertTrue(rt["degraded"])
            self.assertIn("降级", rt["badge"])
            self.assertEqual(rt["adapter_sha256"], _FakeNeural.metadata["adapter_sha256"])
        finally:
            if old_m is None: os.environ.pop("FINSERVE_V8_FUSE_MODE", None)
            else: os.environ["FINSERVE_V8_FUSE_MODE"] = old_m
            if old_c is None: os.environ.pop("FINSERVE_V8_BERT_CKPT", None)
            else: os.environ["FINSERVE_V8_BERT_CKPT"] = old_c

    def test_web_health_and_confirmed_ticket_sqlite_idempotency(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "web.sqlite3"
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(str(db)), Rules()))
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(h["ok"])
                    self.assertIn("runtime", h)

                cj = http.cookiejar.CookieJar()
                op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
                def post(path, body=None):
                    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else b""
                    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST")
                    with op.open(req, timeout=5) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                st = post("/api/new")
                r1 = post("/api/chat", {"text": "帮我查一下11月30日的会员扣费", "requestId": "req-1", "revision": st["revision"]})
                r2 = post("/api/chat", {"text": "请对 T1002 这笔重复扣款提交核查工单", "requestId": "req-2", "revision": r1["state"]["revision"]})
                rev_before = r2["state"]["revision"]
                # Repeat exact same requestId twice -> must write exactly 1 ticket in SQLite!
                r3a = post("/api/chat", {"text": "确认提交", "requestId": "req-confirm-idem", "revision": rev_before})
                r3b = post("/api/chat", {"text": "确认提交", "requestId": "req-confirm-idem", "revision": rev_before})
                self.assertEqual(r3a["turn"], r3b["turn"])
                self.assertEqual(len(r3a["state"]["tickets"]), 1)
                self.assertEqual(len(r3b["state"]["tickets"]), 1)
                con = sqlite3.connect(db)
                cnt = con.execute("SELECT count(*) FROM tickets").fetchone()[0]
                con.close()
                self.assertEqual(cnt, 1)
            finally:
                srv.shutdown()
                srv.server_close()

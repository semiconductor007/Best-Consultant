import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from finserve.backend import Rules
from finserve.engine import turn
from finserve.store import Store, Conflict
from training.scenarios import Supervisor


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "service.sqlite")
        self.sid = self.store.new()
        self.model = Supervisor()

    def tearDown(self):
        self.tmp.cleanup()

    def send(self, action, text, rid, sid=None):
        self.model.action = action
        return turn(self.store, self.model, sid or self.sid, text, rid)

    def test_confirmation_is_bound_to_previous_subject(self):
        self.assertEqual(self.send("C", "我要申请 T1001", "a")["pending"], "T1001")
        for index, text in enumerate(
            (
                "确认提交 T1002",
                "确认提交？",
                "确认提交，但先等等",
                "不要提交",
                "请告诉我怎么确认提交",
            )
        ):
            self.send("C", "请为 T1001 提交申请", f"reset{index}")
            self.assertEqual(
                self.send("D", text, f"bad{index}")["event"], "write_blocked"
            )
        self.assertEqual(self.store.view(self.sid)["tickets"], [])

    def test_reset_on_changed_request_and_separate_sessions(self):
        other = self.store.new(start=3300)
        self.send("C", "申请 T1001", "first")
        self.send("E", "先查进度", "lookup")
        self.assertEqual(
            self.send("D", "确认提交 T1001", "stale")["event"], "write_blocked"
        )
        self.assertEqual(
            self.send("C", "请为 T1001 申请", "foreign", other)["event"],
            "need_transaction",
        )

    def test_failure_then_repeated_commit(self):
        sid = self.store.new(failure=True)
        self.send("C", "申请 T1002", "first", sid)
        self.assertEqual(
            self.send("D", "确认提交", "fail", sid)["event"], "tool_failed"
        )
        self.assertEqual(self.store.view(sid)["tickets"], [])
        ok = self.send("D", "确认提交", "ok", sid)
        self.assertEqual(ok["event"], "created")
        self.assertEqual(turn(self.store, self.model, sid, "确认提交", "ok", 0), ok)
        self.assertEqual(
            self.send("D", "确认提交", "again", sid)["receipt"], ok["receipt"]
        )
        with self.assertRaises(Conflict):
            self.send("D", "换个内容", "ok", sid)

    def test_failed_submission_handoff_persists(self):
        sid = self.store.new(start=4700, failure=True)
        rules = Rules()
        trade = "T4701"
        lookup = turn(self.store, rules, sid, f"查 {trade} 的扣费明细", "lookup")
        self.assertEqual([t["id"] for t in lookup["receipt"]["transactions"]], [trade])
        pending = turn(self.store, rules, sid, "请为这笔扣费申请核查", "request")
        self.assertEqual(
            (pending["event"], pending["pending"]), ("await_confirmation", trade)
        )
        failed = turn(self.store, rules, sid, "确认提交", "confirm")
        self.assertEqual(failed["event"], "tool_failed")
        self.assertIn("没有创建工单", failed["reply"])

        request = "刚才没有建单，请人工继续核查这笔扣费。"
        handoff = turn(self.store, rules, sid, request, "handoff")
        self.assertEqual(handoff["event"], "handoff")
        self.assertIn("已记录人工交接", handoff["reply"])
        self.assertIn(trade, handoff["reply"])
        summary = handoff["receipt"]
        self.assertEqual(summary["用户诉求"], request)
        self.assertEqual(summary["涉及交易"], trade)
        for previous in (lookup, pending, failed):
            self.assertIn(previous["reply"], summary["已查情况"])
        self.assertIn("核对", summary["待办"])
        self.assertIn("联系用户", summary["待办"])

        reopened = Store(self.store.path)
        self.assertEqual(reopened.view(sid)["tickets"], [])
        with reopened.connection() as db:
            rows = db.execute("SELECT session, n, summary FROM handoffs").fetchall()
        self.assertEqual(
            [(r["session"], r["n"]) for r in rows], [(sid, handoff["turn"])]
        )
        self.assertEqual(json.loads(rows[0]["summary"]), summary)

    def test_browser_revision_race(self):
        self.send("C", "请为 T1002 申请", "first")
        gate = threading.Barrier(2)

        class Delayed(Supervisor):
            def decide(self, *args):
                gate.wait(timeout=8)
                return "D"

        def worker(rid):
            return turn(self.store, Delayed(), self.sid, "确认提交", rid, 1)

        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(worker, rid) for rid in ("one", "two")]
            results = []
            for future in futures:
                try:
                    results.append(future.result()["event"])
                except Conflict:
                    results.append("conflict")
        self.assertCountEqual(results, ["created", "conflict"])
        self.assertEqual(len(self.store.view(self.sid)["tickets"]), 1)

    def test_idempotent_http_retry_concurrently(self):
        self.send("C", "请为 T1001 申请", "a")
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(lambda _: self.send("D", "确认提交", "same"), range(2))
            )
        self.assertEqual(results[0], results[1])
        self.assertEqual(self.store.view(self.sid)["revision"], 2)

    def test_unknown_transactions_and_grounding(self):
        class Hallucinating(Supervisor):
            def explain(self, *args):
                return "已退款 9000 元。"

        bad = Hallucinating()
        bad.action = "B"
        response = turn(self.store, bad, self.sid, "会员费规则", "consult")
        self.assertNotIn("9000", response["reply"])
        self.assertEqual(self.send("A", "查 T9999", "q")["receipt"]["transactions"], [])
        self.send("A", "查 T1001", "q2")
        self.assertEqual(
            len(self.send("A", "列出全部交易", "q3")["receipt"]["transactions"]), 3
        )

    def test_transaction_date_filter(self):
        yesterday = self.send("A", "昨天有哪些扣款", "y")["receipt"]["transactions"]
        self.assertEqual([t["id"] for t in yesterday], ["T1001", "T1002"])
        self.assertEqual(
            self.send("A", "今天的交易", "t")["receipt"]["transactions"], []
        )
        self.assertEqual(
            self.send("A", "查 11 月 28 日的交易", "d")["receipt"]["transactions"][0][
                "id"
            ],
            "T1003",
        )

    def test_sealed_fixture_counts_and_training_isolation(self):
        root = Path(__file__).resolve().parents[1]
        for name, n in (("dev", 24), ("sealed", 36)):
            rows = json.loads(
                (root / "evaluation" / f"cases_{name}.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len({r["id"] for r in rows}), n)
            self.assertTrue(all(len(r["steps"]) <= 8 for r in rows))

    def test_replay_rejects_reference_text(self):
        from evaluation.public import replay

        source = Path(self.tmp.name) / "in.jsonl"
        source.write_text(
            json.dumps({"id": "P001", "customers": ["查账"], "reference": "私有参考"}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            replay(source, self.tmp.name, Rules(), None)


if __name__ == "__main__":
    unittest.main()

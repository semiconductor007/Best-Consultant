"""Exercise the action decision and persisted state, not just the reply text."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finserve.backend import Rules
from finserve.courtesy import closing_reply
from finserve.engine import turn
from finserve.store import Store


class ClosingAction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "service.db")
        self.model = Rules()

    def send(self, sid, text):
        n = self.store.view(sid)["revision"]
        return turn(self.store, self.model, sid, text, f"request-{n}", expected_revision=n)

    def test_no_lookup_on_pure_closing(self):
        for prior, event, message in [
            ("你好", "clarify", "嗯，再见"),
            ("查工单进度", "lookup_tickets", "暂时没有了。"),
            ("怎么取消续费", "policy", "好的，处理得挺快，谢谢了。"),
            ("你好", "clarify", "没有了，多谢你的解答！"),
            ("你好", "clarify", "谢谢，再见！"),
            ("你好", "clarify", "不用了，谢谢。"),
            ("怎么取消续费", "policy", "我知道了，谢谢提醒。"),
            ("怎么取消续费", "policy", "好的，我先去试试看。"),
            ("怎么取消续费", "policy", "问题已经解决了，多谢！"),
            ("怎么取消续费", "policy", "暂时不需要了。"),
            ("怎么取消续费", "policy", "没有其他问题了，谢谢您。"),
            ("怎么取消续费", "policy", "嗯嗯，回复得很快，感谢！"),
            ("查一下 T1001 的交易明细", "lookup_transactions", "谢谢，再见。"),
        ]:
            with self.subTest(message=message):
                sid = self.store.new(existing=True)
                self.assertEqual(self.send(sid, prior)["event"], event)
                before = self.store.view(sid)
                # Reproduce the erroneous E proposal if either closing reaches routing.
                with patch.object(self.model, "decide", return_value="E") as decide:
                    for text in (message, "暂时没有了。"):
                        out = self.send(sid, text)
                        self.assertEqual((out["proposed"], out["event"], out["receipt"]),
                                         ("acknowledge", "acknowledged", {}))
                    decide.assert_not_called()
                after = self.store.view(sid)
                for key in ("selected", "pending", "tickets"):
                    self.assertEqual(after[key], before[key])

    def test_real_requests_after_courtesy(self):
        sid = self.store.new(existing=True)
        self.send(sid, "你好")
        for text in ("谢谢，顺便查下工单", "暂时没有别的问题了，帮我看看工单进度"):
            out = self.send(sid, text)
            self.assertEqual(out["event"], "lookup_tickets")
            self.assertEqual(out["receipt"]["tickets"], self.store.view(sid)["tickets"])
        self.assertEqual(self.send(sid, "谢谢，查一下交易明细")["event"], "lookup_transactions")
        self.assertEqual(self.send(sid, "谢谢，请转人工")["event"], "handoff")

    def test_pending_withdrawal_and_transfer_consent(self):
        sid = self.store.new()
        self.assertEqual(self.send(sid, "查一下 T1001 的交易明细")["selected"], "T1001")
        self.assertIsNone(closing_reply("不用了，谢谢", self.store.view(sid)))
        self.assertEqual(self.send(sid, "我要申请 T1001 扣费核查")["pending"], "T1001")
        self.assertIsNone(closing_reply("好的，谢谢", self.store.view(sid)))
        out = self.send(sid, "先别办了，谢谢")
        self.assertEqual((out["event"], out["pending"]), ("aborted", None))
        self.assertFalse(self.store.view(sid)["tickets"])
        self.assertEqual(self.send(sid, "怎么转人工？")["event"], "offer_handoff")
        self.assertEqual(self.send(sid, "好的，谢谢")["event"], "handoff")

    def test_ambiguous_and_unresolved_turns_bypass_closing(self):
        for event, msg in [
            ("clarify", "知道了"), ("clarify", "嗯"), ("need_transaction", "第二笔，多谢"),
            ("need_transaction", "不用了，谢谢"),
            ("policy", "谢谢，还没解决"), ("policy", "问题解决了吗？"),
            ("policy", "暂时没有收到退款"), ("policy", "谢谢，处理得挺快，但还是打不开"),
            ("policy", "好的，可是在哪里修改呢？"), ("policy", "我不需要转人工，谢谢"),
        ]:
            with self.subTest(msg=msg):
                state = {"history": [{"event": event, "reply": ""}], "pending": None}
                self.assertIsNone(closing_reply(msg, state))
        state = {"history": [{"event": "scope_guidance", "reply": "是否需要登记交接？"}],
                 "pending": None}
        self.assertIsNone(closing_reply("好", state))
        self.assertIsNone(closing_reply("谢谢", {"history": [], "pending": None}))


if __name__ == "__main__":
    unittest.main()

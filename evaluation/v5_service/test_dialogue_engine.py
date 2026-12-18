"""Read-only dialogue routing through the real turn, state and idempotency paths."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finserve.backend import Rules
from finserve.engine import by_displayed_time, turn
from finserve.store import Store


class DialogueEngine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "service.sqlite3")
        self.sid = self.store.new()
        self.model = Rules()

    def send(self, text, proposal):
        before = self.store.view(self.sid)
        rev = before["revision"]
        args = self.store, self.model, self.sid, text, f"q{rev}", rev
        with patch.object(self.model, "decide", return_value=proposal) as decide:
            first = turn(*args)
            self.assertEqual(turn(*args), first)
            self.assertEqual(decide.call_count, int(first["routing"]["rule"] != "courtesy"))
        self.assertEqual(self.store.view(self.sid)["history"], before["history"] + [first])
        return first

    def test_explicit_request_after_stopping(self):
        self.send("请说说会员续费规则。", "B")
        done = self.send("了解啦，今天就聊到这里，谢谢。", "E")
        self.assertEqual(done["event"], "acknowledged")
        self.assertIsNone(done["routing"]["proposal"])
        again = self.send("谢谢，另外能查下我的工单吗？", "E")
        self.assertEqual(again["receipt"], {"tickets": []})
        self.assertEqual(again["event"], "lookup_tickets")

    def test_no_unrequested_lookups(self):
        start = self.send("汇款页面加不上附件，我该如何处理？", "scope_banking")
        second = self.send("点了上传没弹出选择框。", "E")
        for row in (start, second):
            self.assertEqual(row["routing"]["rule"], "upload_support")
            self.assertEqual(row["event"], "clarify")
            self.assertEqual(row["receipt"], {})
        follow = self.send("上传问题先放一下，顺便帮我查一下工单。", "E")
        self.assertEqual(follow["event"], "lookup_tickets")

    def test_unattached_digit_is_not_a_ticket_lookup(self):
        self.send("之前的核查单有进度吗", "E")
        for msg in ("0", "５。", "1"):
            self.assertEqual(self.send("先这样吧，谢谢。", "E")["event"], "acknowledged")
            answer = self.send(msg, "E")
            self.assertEqual(answer["event"], "clarify")
            self.assertEqual(answer["routing"]["rule"], "digit_after_ack")
            self.assertEqual(answer["receipt"], {})
        self.send("再见", "E")
        self.assertEqual(self.send("帮我看一下 K0001 工单的进展", "E")["event"], "lookup_tickets")

    def test_digit_still_selects_after_display(self):
        self.send("先看昨天的会员费明细", "A")
        self.assertEqual(self.send("2", "A")["routing"]["rule"], "")

    def test_payment_support_is_not_an_account_application(self):
        first = self.send("付款后收款人没收到钱。", "scope_banking")
        self.assertEqual(first["dialogue_state"]["missing"], ["payer_status"])
        final = self.send("钱转出了，对方还是没收到。", "C")
        self.assertEqual(final["routing"]["proposal"], "C")
        self.assertEqual(final["communication_strategy"]["detail"], "transfer_proof")
        self.assertIsNone(final["pending"])
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_relative_display_does_not_reorder_conflicting_requests(self):
        pair = self.send("我想看看昨天的会员费交易明细", "A")["receipt"]["transactions"]
        state = self.store.view(self.sid)
        self.assertEqual(len(pair), 2)
        for text in ("时间靠前那笔和时间靠后那笔", "不是时间靠后那笔", "T1001，时间靠后那笔",
                     "我要申请核查时间靠后那一笔"):
            self.assertEqual(by_displayed_time(text, state, pair), pair)
        self.assertEqual(by_displayed_time("时间靠前那笔", state, pair), pair[:1])
        result = self.send("时间偏晚的那笔，是多少？", "A")
        self.assertEqual(result["receipt"]["transactions"], pair[1:])
        self.assertIsNone(result["pending"])
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_keep_only_reported_fields_on_correction(self):
        self.send("昨天扣了两次会员费。", "A")
        self.send("这两笔都是29.9元。", "A")
        current = self.send("说错了，日期是前天。", "A")["dialogue_state"]
        self.assertTrue(current["corrected"])
        facts = {f["key"]: f for f in current["facts"]}
        self.assertEqual(facts["amount_cents"]["value"], 2990)
        self.assertEqual(facts["date"]["turn"], 3)
        self.assertEqual(facts["date"]["value"], "two_days_ago")
        self.assertTrue(all(f["source"] == "customer" for f in current["facts"]))
        self.assertNotIn("T100", str(current))
        self.assertEqual(current["completed_actions"][0]["source"], "receipt")
        changed = self.send("换个问题，附件怎么上传？", "H")
        self.assertEqual(changed["dialogue_state"]["topic"], "upload")
        self.assertNotIn("amount_cents", str(changed["dialogue_state"]))

    def test_document_has_no_financial_write_path(self):
        first = self.send("已签的合同副本还没收到，请问从哪里获取？", "A")
        self.assertEqual(first["routing"]["rule"], "document_access")
        follow = self.send("邮箱和垃圾邮件我都找过了，帮我催一下合同。", "scope_complaints")
        self.assertEqual(follow["communication_strategy"]["move"], "get_document")
        self.assertNotIn("已催", follow["reply"])
        self.assertFalse(self.store.view(self.sid)["tickets"])
        self.assertEqual(self.send("合同上写了交易 T1001，请查明细", "A")["event"], "lookup_transactions")


if __name__ == "__main__":
    unittest.main()


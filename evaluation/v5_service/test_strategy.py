"""Read-only strategy selection and rendering, using hand-authored examples."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finserve.communication_strategy import STRATEGY_LABELS
from finserve.backend import Rules
from finserve.engine import turn
from finserve.response_writer import resolve_reply, write_reply
from finserve.store import Store


def previous(user, event="clarify", receipt=None, reply=""):
    return {"user": user, "event": event, "receipt": receipt or {}, "reply": reply}


class StrategyTests(unittest.TestCase):
    def resolve(self, text, event="clarify", receipt=None, history=(), **fields):
        state = {"history": list(history), "selected": None, "pending": None, **fields}
        result = {"event": event, "receipt": receipt or {}, "reply": "前序业务原文。"}
        before = copy.deepcopy((state, result))
        response, audit = resolve_reply(text, state, result)
        self.assertEqual(response, write_reply(text, state, result))
        self.assertEqual((state, result), before)
        self.assertEqual(set(audit), {"source", "strategy", "move", "detail"})
        if audit["source"] == "strategy":
            self.assertIn(audit["strategy"], STRATEGY_LABELS)
        else:
            self.assertIsNone(audit["strategy"])
        self.assertNotIn("策略", response)
        return response, audit

    def test_all_seven_moves(self):
        examples = [
            ("你好啊！", (), "GT", "greet"),
            ("我有个工单想问。", (), "PR", "business_question"),
            ("我的包裹待揽收三天了，能催件吗？", (), "PS", "track_delivery"),
            ("明天急用，麻烦把签约文件发一份。", (), "EM", "get_document"),
            ("电子回单指什么？", (), "ID", "define"),
            ("现在能打开了。", [previous("设置页一直报错。")], "FR", "check_recovery"),
            ("没别的问题了，再见！", (), "AC", "close"),
        ]
        self.assertEqual({row[2] for row in examples}, set(STRATEGY_LABELS))
        for text, history, code, move in examples:
            with self.subTest(text=text):
                reply, audit = self.resolve(text, history=history)
                self.assertEqual((audit["strategy"], audit["move"]), (code, move))
                self.assertTrue(reply)

    def test_document_and_delivery_have_no_write_or_delivery_promises(self):
        for text, expected in [
            ("我想下载协议副本。", "签发方"),
            ("需要把签署文件发到我的邮箱。", "是否已发送"),
            ("订单显示已签收，但包裹一直没收到。", "签收凭证"),
            ("包裹已发货，物流好几天没有更新。", "最近一次扫描"),
            ("包裹显示待揽收，应该找谁催？", "发件方"),
        ]:
            with self.subTest(text=text):
                reply, audit = self.resolve(text)
                self.assertIn(expected, reply)
                self.assertNotIn("已经发送", reply)
                self.assertNotIn("已为你", reply)
                self.assertNotIn("保证", reply)

    def test_explains_prior_single_term_and_handles_unknown_codes(self):
        reply, audit = self.resolve("这个是什么意思？", history=[previous("包裹显示待揽收。")])
        self.assertEqual(audit["detail"], "pickup")
        self.assertIn("承运方", reply)
        for text in ("这个是什么意思？", "赎回费是什么意思？"):
            with self.subTest(text=text):
                reply, audit = self.resolve(text)
                self.assertEqual(audit["move"], "clarify_term")
        reply, audit = self.resolve("这个是什么意思？", history=[previous("页面上显示错误码 XZZ501。")])
        self.assertEqual(audit["move"], "unknown_error_code")
        self.assertNotIn("XZZ501", reply)
        reply, audit = self.resolve("新名词是什么意思？", history=[previous("我拿到了运单号。")])
        self.assertEqual(audit["move"], "clarify_term")

    def test_uses_reported_steps_and_does_not_assume_a_hypothetical_attempt(self):
        history = [previous("打开设置时一直报错。")]
        reply, audit = self.resolve("我试过重启了，还是这样。", history=history)
        self.assertEqual(audit["move"], "after_attempt")
        self.assertIn("不用重复", reply)
        for text in ("如果重启了还报错呢？", "还没试过重启，页面报错。"):
            with self.subTest(text=text):
                reply, audit = self.resolve(text, history=history)
                self.assertNotIn("不用重复", reply)
        reply, audit = self.resolve("每次点击确认后就显示连接超时。")
        self.assertEqual(audit["detail"], "already_described")
        self.assertNotIn("？", reply)
        reply, audit = self.resolve("现在能打开了，不过还是报错。", history=history)
        self.assertNotEqual(audit["strategy"], "FR")

    def test_no_context_crosses_actions_or_topic_switch(self):
        for history in ([previous("我的包裹显示待揽收。", event="lookup_transactions")],
                        [previous("我在看分期费率。")]):
            reply, audit = self.resolve("这个是什么意思？", history=history)
            self.assertEqual(audit["move"], "clarify_term")
        reply, audit = self.resolve("另外，未知状态是什么意思？", history=[previous("页面连接超时。")])
        self.assertEqual(audit["move"], "clarify_term")

    def test_operational_and_sensitive_outputs_are_protected(self):
        for event, receipt in [
            ("await_confirmation", {"transaction":"T1001"}),
            ("created", {"id":"K0001", "trade":"T1001", "status":"已受理"}),
            ("handoff", {"用户诉求":"申请人工", "已查情况":[], "待办":"跟进"}),
            ("policy", {"policy":"credentials"}), ("policy", {"policy":"security"}),
            ("lookup_transactions", {"transactions":[]}), ("tool_failed", {}),
        ]:
            with self.subTest(event=event):
                reply, audit = self.resolve("很着急，什么意思啊？", event, receipt)
                self.assertEqual(reply, "前序业务原文。")
                self.assertEqual(audit["source"], "business_receipt")
        for event in ("created", "handoff", "lookup_transactions"):
            reply, audit = self.resolve("请给我办好。", event)
            self.assertEqual(audit["move"], "missing_receipt")
            self.assertIn("无法确认", reply)
        reply, audit = self.resolve("怎么尽快拿到合同？", pending="T1001")
        self.assertEqual(audit["source"], "business_receipt")
        reply, audit = self.resolve("我用了另一个手机号 00000000000，合同能发一份吗？")
        self.assertNotIn("00000000000", reply)
        self.assertNotIn("00000000000", json.dumps(audit))

    def test_model_route_and_state_through_normal_entry(self):
        class Model:
            name = "cpu-authored"
            def decide(self, history, pending, selected, text):
                return "C" if "T1001" in text else "H"

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "store.sqlite3")
            sid = store.new()
            result = turn(store, Model(), sid, "我想要一份签约文件。", "case1")
            self.assertEqual(result["event"], "clarify")
            self.assertIn("签发方", result["reply"])
            self.assertEqual(store.view(sid)["tickets"], [])
            second = turn(store, Model(), sid, "请为 T1001 申请核查", "case2")
            self.assertEqual(second["event"], "await_confirmation")
            self.assertEqual(turn(store, Model(), sid, "请为 T1001 申请核查", "case2"), second)
            self.assertEqual(store.view(sid)["tickets"], [])

    def test_first_turn_document_request_via_rules_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "store.sqlite3")
            for text in (
                "合同文件还没看到，今天能不能尽快给我？",
                "我一直没看到这份合同，哪里可以自己下载？",
                "要是拿不到怎么办？我现在就要这份合同！",
                "请提供本次签好的合同原件。",
            ):
                with self.subTest(text=text):
                    sid = store.new()
                    result = turn(store, Rules(), sid, text, "first")
                    self.assertIn(result["event"], {"policy", "clarify"})
                    self.assertEqual(result["communication_strategy"]["move"], "get_document")
                    self.assertIn("签发方", result["reply"])
                    self.assertIn("不能代为", result["reply"])
                    self.assertEqual(store.view(sid)["tickets"], [])
            reply, audit = self.resolve("合同文件我看过了，可以给我解释条款吗？", "policy", {"policy": "scope"})
            self.assertNotEqual(audit["move"], "get_document")
            for text in ("我要这份合同作废。", "我想要这份合同里的违约金算法。"):
                _, audit = self.resolve(text, "policy", {"policy": "scope"})
                self.assertNotEqual(audit["move"], "get_document")
            reply, audit = self.resolve("不要给我发合同，我只想问核查要多久。", "policy", {"policy": "processing_time"})
            self.assertEqual(audit["source"], "business_receipt")


if __name__ == "__main__":
    unittest.main()

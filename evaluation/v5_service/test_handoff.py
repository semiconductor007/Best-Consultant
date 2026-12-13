"""CPU checks of consent, persisted handoffs, idempotency and retained business state."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finserve.backend import Rules
from finserve.engine import turn
from finserve.handoff_review import HandoffReview, Vote
from finserve.scope import handoff_intent
from finserve.store import Store


class InsistentRouter(Rules):
    def decide(self, *args):
        return "G"

    def review_handoff(self, text, state, route):
        return HandoffReview(text, state["revision"], route, Vote("B", 1.0), Vote("A", 1.0))


class HandoffConsent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "service.db")
        self.model = InsistentRouter()

    def send(self, sid, msg, rid, model=None):
        return turn(self.store, model or self.model, sid, msg, rid)

    def rows(self, sid):
        with self.store.connection() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT summary FROM handoffs WHERE session=?", (sid,))]

    def test_unapproved_writes(self):
        for msg in ("快点帮我处理！", "已经催第三次了", "客服怎么还没处理？", "嗯", "我没说要转人工",
                    "请问可以转人工吗？", "如果明天还没消息，就转给专员", "别人叫我转人工",
                    "客服说“请转人工”", "转人工挺方便的", "我暂时不需要人工，请先帮我查交易明细",
                    "请转人工，但还是算了", "人工客服态度不好", "系统提示请转人工", "等有消息后安排专员处理",
                    "等资料齐全，再请转人工", "请转人工。开玩笑的。", "请转人工，这不是我的要求。"):
            with self.subTest(msg=msg):
                sid = self.store.new()
                out = self.send(sid, msg, "one")
                self.assertNotEqual(out["event"], "handoff")
                self.assertEqual(self.rows(sid), [])
        sid = self.store.new()
        for n, msg in enumerate(("请加快进度", "麻烦客服快点处理", "你能快点吗")):
            self.assertNotIn(self.send(sid, msg, str(n))["event"], {"handoff", "offer_handoff"})

    def test_current_personal_request(self):
        for msg in ("请转人工", "请安排一位主管接手", "想清楚了。给我转人工。",
                    "刚才没有建单，请人工继续核查这笔扣费。"):
            with self.subTest(msg=msg):
                sid = self.store.new()
                out = self.send(sid, msg, "a")
                self.assertEqual(out["event"], "handoff")
                audit = out["receipt"]["authorization"]
                self.assertIn(audit["basis"], {"explicit_request", "explicit_reviewed_request"})
                self.assertEqual(audit["user_text_sha256"], hashlib.sha256(msg.encode()).hexdigest())
                self.assertEqual(self.send(sid, msg, "a"), out)
                self.assertEqual(self.rows(sid), [out["receipt"]])
                self.assertNotIn("authorization", out["reply"])

    def test_offer_must_be_current_and_visible(self):
        sid = self.store.new()
        invite = self.send(sid, "转人工的流程是什么？", "offer")
        self.assertEqual(invite["event"], "offer_handoff")
        out = self.send(sid, "可以，谢谢", "yes")
        audit = out["receipt"]["authorization"]
        self.assertEqual((out["event"], audit["basis"], audit["user_turn"], audit["offer_turn"]),
                         ("handoff", "accepts_immediate_offer", 2, 1))
        self.assertEqual(audit["offer_reply_sha256"], hashlib.sha256(invite["reply"].encode()).hexdigest())
        sid = self.store.new()
        self.send(sid, "怎么转人工？", "first")
        out = self.send(sid, "嗯。", "weak")
        self.assertEqual(out["event"], "acknowledged")
        self.assertNotEqual(self.send(sid, "可以", "late")["event"], "handoff")
        self.assertEqual(self.rows(sid), [])
        stale = {"event": "offer_handoff", "receipt": {"policy":"handoff_consent"}, "reply": "我会核对页面。"}
        self.assertIsNone(handoff_intent("好", [stale]))
        sid = self.store.new()
        out = self.send(sid, "这件事请安排一位负责人接手", "named", Rules())
        self.assertEqual(out["event"], "handoff")

    def test_continue_business(self):
        sid = self.store.new()
        lookup = self.send(sid, "不用转人工，请帮我查交易明细", "read")
        self.assertEqual(lookup["event"], "lookup_transactions")
        pending = self.send(sid, "我要申请 T1001 扣费核查", "prepare", Rules())
        self.assertEqual(pending["event"], "await_confirmation")
        self.assertEqual(self.send(sid, "麻烦快一点", "urge")["pending"], "T1001")
        self.assertEqual(self.rows(sid), [])

    def test_delegated_recipient_and_vocative(self):
        accept = ("麻烦你联系一位值班人员来接手。", "请接一名负责人跟我沟通。", "我想跟一位真人客服谈一谈。",
                  "退款申请先不要提交，请安排一位主管亲自处理。",
                  "我希望由经办人来接管，请正式登记交接。",
                  "朋友以前提过要找客服。现在给我接一位专员。")
        decline = ("客服，麻烦快点把合同给我。", "请客服尽快把合同发给我。", "工作人员说会发合同。",
                   "人工客服，快帮我把合同发过来。", "请客服帮我处理。", "跟客服聊。",
                   "合同的事还没办妥，请你快点处理。", "请联系主管接手。算啦，收回刚才的要求。",
                   "如果退款没有进展，请安排一位专员来接手。", "有人说‘请给我接专员’，我只是在转述。",
                   "把文件交给印章管理员。", "请尽快发我电子合同，没有要你转接。")
        for group, expected in ((accept, True), (decline, False)):
            for text in group:
                with self.subTest(text=text):
                    sid = self.store.new()
                    # Urgency/mentions cannot cross the boundary even with maximum model votes.
                    result = self.send(sid, text, "one", Rules() if expected else self.model)
                    self.assertEqual(result["event"] == "handoff", expected)
                    self.assertEqual(len(self.rows(sid)), int(expected))


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from finserve.engine import turn
from finserve.protocol import preauth_read, trade_candidates
from finserve.store import Store


class Router:
    name = "test"
    action = "A"

    def decide(self, *args):
        return self.action


class PreauthLookupTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / "test.db")
        self.sid = self.store.new(start=7651)
        self.model = Router()

    def ask(self, action, text):
        self.model.action = action
        return turn(self.store, self.model, self.sid, text, "r" + str(self.store.view(self.sid)["revision"]))

    def check_read(self, proposal, text, expected):
        out = self.ask(proposal, text)
        self.assertEqual(out["event"], "lookup_transactions")
        self.assertEqual([r["id"] for r in out["receipt"]["transactions"]], expected)
        self.assertIsNone(out["pending"])

    def test_read_after_real_confirmation(self):
        self.check_read("A", "我想查昨天的会员扣费明细", ["T7651", "T7652"])
        self.assertEqual(self.ask("C", "第二笔我不认识，想申请核查，先让我确认一下。")["pending"], "T7652")
        self.assertEqual(self.ask("D", "确认提交 T7652")["event"], "created")
        before = self.store.view(self.sid)["tickets"]
        self.check_read("A", "我想看看我已经撤销的预授权", ["T7653"])
        self.check_read("E", "查看我已经撤销的预授权", ["T7653"])
        self.assertEqual(self.store.view(self.sid)["tickets"], before)

    def test_alternate_queries_without_selection(self):
        for proposal, text in [("C", "查看我已经撤销的预授权"), ("H", "查一下已撤销的预授权"),
                               ("E", "给我看看已经取消的预授权"), ("B", "查一下预授权的交易"),
                               ("A", "查一下预授权9.9元"), ("A", "查我已撤销的那笔预授权")]:
            with self.subTest(text=text):
                self.sid = self.store.new(start=7651)
                self.check_read(proposal, text, ["T7653"])

    def test_constraints_are_intersected(self):
        for text in ["查看昨天已撤销的预授权", "查我29.90元的已撤销预授权", "查T7652的预授权",
                     "查看没有撤销的预授权", "查第一笔T7653的已撤销预授权"]:
            with self.subTest(text=text):
                self.check_read("A", "查看 T7652 明细", ["T7652"])
                self.check_read("A", text, [])

    def test_multiple_statuses_and_missing_type(self):
        rows = self.store.view(self.sid)["transactions"]
        rows.append(dict(rows[-1], id="T9810", label="未撤销预授权"))
        def ids(text, items=rows):
            return [r["id"] for r in trade_candidates(text, items, "T7652", [])]
        self.assertEqual(ids("查一下我已经撤销的预授权"), ["T7653"])
        self.assertEqual(ids("查一下还没撤销的预授权"), ["T9810"])
        self.assertEqual(ids("查所有预授权"), ["T7653", "T9810"])
        self.assertEqual(ids("查看我的预授权是否已撤销"), ["T7653", "T9810"])
        rows.append(dict(rows[-1], id="T9811", label="预授权"))
        self.assertEqual(ids("查一下已经撤销的预授权"), ["T7653"])
        self.assertEqual(ids("查一下预授权", rows[:2]), [])

    def test_no_new_write_or_stale_authorization(self):
        self.assertEqual(self.ask("C", "申请核查 T7652")["pending"], "T7652")
        self.check_read("D", "我想看看我已经撤销的预授权", ["T7653"])
        self.ask("D", "确认提交 T7652")
        self.ask("C", "我要申请核查已撤销的预授权")
        self.ask("D", "确认提交 T7653")
        self.assertEqual(self.store.view(self.sid)["tickets"], [])

    def test_preserve_follow_up_and_other_routes(self):
        self.check_read("A", "查 T7652 明细", ["T7652"])
        self.check_read("A", "再看一下这笔", ["T7652"])
        for text in ["预授权撤销后还能申请核查吗", "如何查看预授权", "查一下预授权的工单进度",
                     "请帮我取消预授权", "查一下已撤销预授权退款要多久", "不要查我的预授权",
                     "我想看看预授权的规则", "查一下 K0001 预授权", "帮我转人工查看预授权"]:
            with self.subTest(text=text):
                self.assertFalse(preauth_read(text))

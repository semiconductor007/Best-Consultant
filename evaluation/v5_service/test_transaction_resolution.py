"""Integration and adversarial examples for the transaction resolver, without GPU weights."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finserve.backend import Rules
from finserve.engine import turn
from finserve.store import Store
from finserve.transaction_resolution import INTENT_PROMPT, TARGET_PROMPT


def scores(winner, gap=4.0):
    return {letter:(gap if winner==letter else 0.0) for letter in "ABCDEFGH"}


class ResolverTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store=Store(Path(tmp.name)/"service.db")
        self.sid=self.store.new(start=5280)
        self.model=Rules()
        env=patch.dict(os.environ,FINSERVE_TX_MODE="rules")
        env.start()
        self.addCleanup(env.stop)

    def send(self,text,route):
        state=self.store.view(self.sid)
        revision=state["revision"]
        args=(self.store,self.model,self.sid,text,f"r{revision}",revision)
        with patch.object(self.model,"decide",return_value=route):
            result=turn(*args)
            self.assertEqual(result,turn(*args))
        self.assertEqual(self.store.view(self.sid)["history"],state["history"]+[result])
        return result

    def start(self,number=5280):
        result=self.send(f"我申请核查 T{number} 这笔。","C")
        self.assertEqual(result["pending"],f"T{number}")

    def test_money_and_time_route_a_draft_not_a_write(self):
        first=self.send("十一月三十号九点十二分二十九块九那笔，要开个核查单，先对一下。","B")
        self.assertEqual(first["pending"],"T5281")
        for token in ("T5281","09:12","29.90"):
            self.assertIn(token,first["reply"])
        self.assertFalse(self.store.view(self.sid)["tickets"])
        self.assertEqual(self.send("确认提交。","D")["receipt"]["trade"],"T5281")

    def test_selection_in_both_orders(self):
        for change in ("之前说反了，九点十分那笔没问题，改成九点十二分的。",
                       "请改为09:12的，09:10那笔正常。",
                       "前一笔是我自己付的，我要核查的是后一笔。",
                       "T5280 是我认的，改成 T5281。"):
            with self.subTest(change=change):
                self.sid=self.store.new(start=5280)
                self.start()
                new=self.send(change,"C")
                self.assertEqual(new["receipt"],{"transaction":"T5281"})
                self.assertEqual(new["pending"],"T5281")
                self.assertFalse(self.store.view(self.sid)["tickets"])
                self.assertEqual(self.send("确认提交 T5281。","D")["event"],"created")
                self.assertEqual(len(self.store.view(self.sid)["tickets"]),1)

    def test_stale_approval_cannot_restore_target(self):
        self.start()
        self.assertEqual(self.send("改为 T5281，确认提交。","D")["event"],"await_confirmation")
        stale=self.send("确认提交 T5280。","D")
        self.assertEqual(stale["event"],"write_blocked")
        self.assertIsNone(stale["selected"])
        self.assertIsNone(stale["pending"])
        self.send("确认提交。","D")
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_no_target_from_conditional_or_notification_time(self):
        for msg in ("更正一下，九点十二分是提醒短信收到的时间，先别办。","改成9点13分的。",
                    "如果换成9点12分应该怎么办？","选错了，改为29块9的那笔。",
                    "改成 T5281 或者 T5280。","改查明天九点十二那笔，先别提交。",
                    "换成 T2205。","调成 T5281 还是 T5280？我不确定。"):
            with self.subTest(msg=msg):
                self.sid=self.store.new(start=5280)
                self.start()
                result=self.send(msg,"C")
                self.assertIsNone(result["pending"])
                self.send("确认提交","D")
                self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_withdrawal_cannot_target_named_charge(self):
        self.start()
        out=self.send("9点12分收到短信，我要暂缓。","F")
        self.assertEqual(out["event"],"aborted")
        self.assertIsNone(out["selected"])
        self.assertIsNone(out["pending"])

    def test_utterance_with_a_unique_time_uses_only_intent_vote(self):
        os.environ["FINSERVE_TX_MODE"]="semantic"
        calls=[]
        def vote(messages):
            calls.append(messages[0]["content"])
            return scores("A")
        self.model.label_scores=vote
        result=self.send("我要看早上9:12那笔的明细。","B")
        self.assertEqual(calls,[INTENT_PROMPT])
        self.assertEqual([t["id"] for t in result["receipt"]["transactions"]],["T5281"])
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_model_cannot_replace_ledger_or_write(self):
        os.environ["FINSERVE_TX_MODE"]="semantic"
        for case,rank in (("wrong",scores("A")),("weak",scores("B",0.1)),("invalid",{})):
            with self.subTest(case=case):
                self.sid=self.store.new(start=5280)
                self.start()
                self.model.label_scores=lambda msgs: rank if msgs[0]["content"]==TARGET_PROMPT else scores("B")
                out=self.send("T5280 没问题，请改查 T5281。","C")
                self.assertEqual(out["event"],"need_transaction")
                self.assertIsNone(out["pending"])
                self.assertEqual(out["transaction_resolution"]["calls"],2)
                self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_no_automatic_submission_even_if_semantics_agree(self):
        os.environ["FINSERVE_TX_MODE"]="semantic"
        self.start()
        self.model.label_scores=lambda _:scores("B")
        out=self.send("不是 T5280，是 T5281，请提交。","D")
        self.assertEqual(out["event"],"await_confirmation")
        self.assertEqual(out["pending"],"T5281")
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_wrong_account_and_lookalike_row(self):
        self.start()
        other=self.store.new(start=7300)
        self.assertEqual(self.send("改为 T7301。","C")["event"],"need_transaction")
        self.assertFalse(self.store.view(other)["tickets"])
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_clock_deltas_are_computed_not_guessed(self):
        for minute, expected in [(1,None),(2,"T5280"),(3,None),(12,None)]:
            self.sid=self.store.new(start=5280)
            self.start(5281)
            result=self.send(f"请改成比这个早{minute}分钟扣的那笔。","C")
            self.assertEqual(result["pending"],expected)
        # Change the actual times and reverse the identifier order.
        self.sid=self.store.new(start=5280)
        with self.store.connection(write=True) as db:
            for code,clock in [("T5281","10:58"),("T5280","11:05")]:
                db.execute("UPDATE trades SET at=? WHERE session=? AND id=?",("11-30 "+clock,self.sid,code))
        self.start(5281)
        self.assertEqual(self.send("改成晚七分钟的那笔。","C")["pending"],"T5280")

    def test_approximate_or_unanchored_offset_does_not_choose(self):
        self.start()
        self.assertIsNone(self.send("换成大约晚两分钟的那笔。","C")["pending"])
        self.assertFalse(self.store.view(self.sid)["tickets"])

    def test_relative_pair_is_ordered_by_time_not_number(self):
        self.start(5281)
        self.assertEqual(self.send("我想改为同一天的头一笔。","C")["pending"],"T5280")
        self.assertEqual(self.send("更正为同一天时间稍晚一些的那次。","C")["pending"],"T5281")


if __name__=="__main__":
    unittest.main()


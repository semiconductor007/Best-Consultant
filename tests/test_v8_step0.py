import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from finserve.engine import turn
from finserve.store import Store
from finserve.validation import validate_reply


class DummyNeuralModel:
    name = "dummy-neural"
    gen_mode = "strategy"
    history_turns = 12

    def decide(self, history, pending, selected, text):
        return "H"

    def score_strategy_12(self, messages, strategies):
        return {s: (-0.1 if i == 2 else -2.0 - i * 0.1) for i, s in enumerate(strategies)}

    def generate_reply(self, messages, max_new_tokens=160, prefix=""):
        body = "您好，我可以为您说明相关核查流程，如需进一步核实请告知具体情况。"
        if prefix:
            return prefix + body
        return "[策略] 策略3 重述或转述\n[回复] " + body


class TestV8Step0(unittest.TestCase):
    def _assert_cache_idempotency(self, p0_flag):
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "test.sqlite")
            sid = store.new()
            model = DummyNeuralModel()
            with mock.patch.dict(os.environ, {"FINSERVE_V7_P0": p0_flag, "FINSERVE_TX_MODE": "rules"}):
                r1 = turn(store, model, sid, "我想了解账单扣费怎么核查", "req-1", 0)
                r2 = turn(store, model, sid, "我想了解账单扣费怎么核查", "req-1", 0)
                self.assertEqual(r1, r2, f"Cache idempotency failed for FINSERVE_V7_P0={p0_flag}")
                if p0_flag == "1":
                    pl = r1["generation"]["planner"]
                    self.assertIsInstance(pl["top3"], list)
                    self.assertIsInstance(pl["top3"][0], list)
                st = store.view(sid)
                self.assertEqual(len(st["tickets"]), 0)
                self.assertEqual(sum(1 for h in st["history"] if h.get("event") == "handoff"), 0)

    def test_idempotency_p0_off(self):
        self._assert_cache_idempotency("0")

    def test_idempotency_p0_on(self):
        self._assert_cache_idempotency("1")

    def test_cancel_and_withdraw_no_write(self):
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "cancel.sqlite")
            sid = store.new()
            model = DummyNeuralModel()
            with mock.patch.dict(os.environ, {"FINSERVE_V7_P0": "0", "FINSERVE_TX_MODE": "rules"}):
                r1 = turn(store, model, sid, "别发起核查了，我先不办了", "c-1", 0)
                r2 = turn(store, model, sid, "别发起核查了，我先不办了", "c-1", 0)
                self.assertEqual(r1, r2)
                st = store.view(sid)
                self.assertEqual(len(st["tickets"]), 0)
                self.assertIsNone(r1["pending"])

    def test_fabricated_citation_and_soft_promise_blocked(self):
        st = {"history": [], "transactions": [], "tickets": []}
        res1 = validate_reply("根据《个人消费贷特别减免办法》第18条规定，可以全额退息。", "", st, "policy")
        self.assertFalse(res1.ok)
        self.assertIn("fabricated_citation", res1.reasons)
        res2 = validate_reply("请放心，专员会第一时间联系您处理退款。", "", st, "clarify")
        self.assertFalse(res2.ok)
        self.assertIn("fabricated_execution", res2.reasons)


if __name__ == "__main__":
    unittest.main()

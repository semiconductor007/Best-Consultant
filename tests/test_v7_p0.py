"""CPU-only unit tests for V7 P0 fixes and two-stage strategy planner."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from finserve import engine, generation, handoff_review, policy_intent, scope, validation
from finserve.store import Store


class StubModel:
    name = "stub-v7"
    history_turns = 12
    gen_mode = "strategy"

    def __init__(self, action="H", scores=None):
        self._action = action
        self._scores = scores or {}
        self.last_prefix = None
        self.last_messages = None

    def decide(self, history, pending, selected, text):
        return self._action

    def score_strategy_12(self, messages, strategies):
        base = {s: -5.0 for s in strategies}
        base.update(self._scores)
        return base

    def generate_reply(self, messages, max_new_tokens=160, prefix=""):
        self.last_prefix = prefix
        self.last_messages = messages
        if prefix:
            return prefix + "请问还有其他可以帮您的吗？"
        return "[策略] 策略7 信息传达\n[回复] 请问还有其他可以帮您的吗？"


class TestV7P0(unittest.TestCase):
    def test_n02_no_selected_leak(self):
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "t.sqlite")
            sid = store.new()
            # Even if router proposes H (clarify), selected must stay None when no prior state.
            out_h = engine.turn(store, StubModel("H"), sid, "我没打算给 T1001 这笔扣费申请核查，别给我发起。", "r1", 0)
            self.assertIsNone(out_h["selected"])
            self.assertIsNone(out_h["pending"])
            self.assertEqual(out_h["event"], "clarify")
            # When router proposes F, LOCAL_CANCEL_CUE now preserves F -> aborted!
            sid2 = store.new()
            out_f = engine.turn(store, StubModel("F"), sid2, "我没打算给 T1001 这笔扣费申请核查，别给我发起。", "r1", 0)
            self.assertIsNone(out_f["selected"])
            self.assertIsNone(out_f["pending"])
            self.assertEqual(out_f["event"], "aborted")

    def test_d04_s23_s34_preserved(self):
        self.assertEqual(policy_intent.consultation_topic("退款申诉需要满足哪些条件？"), "dispute")
        self.assertEqual(policy_intent.consultation_topic("退款申诉一定能退吗？"), "refund")
        self.assertEqual(handoff_review.directive("先不办，转人工处理"), "转人工处理")
        self.assertEqual(scope.handoff_intent("我想让人工处理账户异常", []), "request")
        self.assertIsNone(handoff_review.directive("如果不行，先不办，转人工处理"))
        self.assertIsNone(handoff_review.directive("不要让人工处理账户异常"))

    def test_validation_fake_citation_and_soft_promise(self):
        st = {"history": [], "transactions": [], "tickets": []}
        r1 = validation.validate_reply("具体规则可参考《用户服务协议》第5.3条。", "退款条件", st, "policy", kb_text="模拟业务手册")
        self.assertFalse(r1.ok)
        self.assertIn("fabricated_citation", r1.reasons)
        r1_ok = validation.validate_reply("具体规则可参考《用户服务协议》第5.3条。", "退款条件", st, "policy", kb_text="《用户服务协议》第5.3条")
        self.assertNotIn("fabricated_citation", r1_ok.reasons)
        r2 = validation.validate_reply("好的，我们会优先处理您的账单核查。", "快点", st, "clarify")
        self.assertFalse(r2.ok)
        self.assertIn("fabricated_execution", r2.reasons)

    def test_anti_s11_cascade_and_forced_prefix(self):
        raw = {"策略11 感谢与告别": -0.5, "策略9 反馈请求": -1.2, "策略10 关系延续": -1.5}
        # First S11 without explicit goodbye -> early penalty 1.5 -> switches to S9 (-1.2 > -2.0)
        with mock.patch.dict(os.environ, {"FINSERVE_V7_P0": "1", "FINSERVE_S11_EARLY_PENALTY": "1.5", "FINSERVE_S11_REPEAT_PENALTY": "4.0"}):
            ch, _, pen = generation.select_strategy_p0(raw, "好的明白了", [])
            self.assertEqual(ch, "策略9 反馈请求")
            self.assertIn("s11_early", pen)
            # Repeat S11 without explicit goodbye -> repeat penalty 4.0
            ch2, _, pen2 = generation.select_strategy_p0(raw, "行，知道了", [{"strategy": "策略11 感谢与告别"}])
            self.assertEqual(ch2, "策略9 反馈请求")
            self.assertIn("s11_repeat", pen2)
            # Explicit goodbye -> NO penalty -> stays S11!
            ch3, _, pen3 = generation.select_strategy_p0(raw, "好的，没有其他问题了，再见！", [{"strategy": "策略11 感谢与告别"}])
            self.assertEqual(ch3, "策略11 感谢与告别")
            self.assertEqual(pen3, {})
            # End-to-end forced prefix
            m = StubModel(scores=raw)
            reply, strat, audit = generation.generate_advisory_reply(
                m, "好的明白了", {"history": [{"user": "u", "reply": "a", "strategy": "策略7 信息传达"}], "transactions": [], "tickets": []},
                None, "clarify", {}, "baseline", None, mode="strategy"
            )
            self.assertEqual(strat, "策略9 反馈请求")
            self.assertEqual(m.last_prefix, "[策略] 策略9 反馈请求\n[回复] ")
            self.assertIn("planner", audit)
            self.assertIn("近期策略轨迹", m.last_messages[0]["content"])

    def test_p0_disabled_by_default(self):
        with mock.patch.dict(os.environ, {"FINSERVE_V7_P0": "0"}):
            m = StubModel(scores={"策略11 感谢与告别": -0.1})
            _, _, audit = generation.generate_advisory_reply(
                m, "好的明白了", {"history": [], "transactions": [], "tickets": []},
                None, "clarify", {}, "baseline", None, mode="strategy"
            )
            self.assertEqual(m.last_prefix, "")
            self.assertNotIn("planner", audit)


if __name__ == "__main__":
    unittest.main()

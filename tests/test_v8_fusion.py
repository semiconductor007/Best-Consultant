import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from finserve.engine import turn
from finserve.generation import CANONICAL_STRATEGIES, fuse_strategy_v8
from finserve.store import Store


class FakeBert:
    def score_12(self, text, history):
        # Strongly prefers 策略9
        return {s: (4.0 if i == 8 else 0.0) for i, s in enumerate(CANONICAL_STRATEGIES)}


class DummyModel:
    name = "dummy-v8"
    gen_mode = "strategy"
    history_turns = 12

    def decide(self, history, pending, selected, text):
        return "H"

    def score_strategy_12(self, messages, strategies):
        # Prefers 策略7 slightly, 策略9 is #4 (outside top3: 7, 6, 5)
        sc = {s: -3.0 for s in strategies}
        sc["策略7 信息传达"] = -0.5
        sc["策略6 提供建议"] = -0.8
        sc["策略5 情感管理"] = -1.0
        sc["策略9 反馈请求"] = -1.2
        return sc

    def generate_reply(self, messages, max_new_tokens=160, prefix=""):
        body = "请问目前说明是否清楚，还有其他可以协助您的地方吗？"
        return (prefix + body) if prefix else ("[策略] 策略7 信息传达\n[回复] " + body)


class TestV8Fusion(unittest.TestCase):
    def test_full12_vs_top3_and_idempotency(self):
        m = DummyModel()
        llm_sc = m.score_strategy_12([], CANONICAL_STRATEGIES)
        bert_sc = FakeBert().score_12("", [])
        c_full, _ = fuse_strategy_v8(llm_sc, bert_sc, mode="full12", alpha=0.6, t_llm=1.0, t_bert=1.0)
        c_top3, _ = fuse_strategy_v8(llm_sc, bert_sc, mode="top3", alpha=0.6, t_llm=1.0, t_bert=1.0)
        self.assertEqual(c_full, "策略9 反馈请求")
        self.assertIn(c_top3, {"策略7 信息传达", "策略6 提供建议", "策略5 情感管理"})

        for mode in ("", "cache_only", "full12", "top3"):
            with tempfile.TemporaryDirectory() as td:
                store = Store(Path(td) / "f.sqlite")
                sid = store.new()
                with mock.patch("finserve.generation._get_v8_bert", return_value=FakeBert()):
                    with mock.patch.dict(os.environ, {"FINSERVE_V7_P0": "0", "FINSERVE_V8_FUSE_MODE": mode, "FINSERVE_V8_FUSE_ALPHA": "0.6"}):
                        r1 = turn(store, m, sid, "好的我明白了", "req-1", 0)
                        r2 = turn(store, m, sid, "好的我明白了", "req-1", 0)
                        self.assertEqual(r1, r2, f"idempotency failed for mode={mode}")
                        if mode == "full12":
                            self.assertEqual(r1["strategy"], "策略9 反馈请求")
                        elif mode == "cache_only":
                            self.assertEqual(r1["strategy"], "策略7 信息传达")
                            self.assertIn("llm_scores", r1["generation"]["planner"])
                            self.assertIn("bert_scores", r1["generation"]["planner"])


if __name__ == "__main__":
    unittest.main()

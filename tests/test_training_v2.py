"""Unit tests for Round-2 SFT LR schedule, RoleCS target cleaning, and DPO pair/loss logic."""

import random
import unittest

from training.build_dpo_pairs import build_pairs_for_split
from training.dpo import dpo_objective, dpo_step_pair, sequence_logp
from training.fit_v2 import lr_multiplier
from training.prepare_v2 import _clean_target


class TrainingV2Tests(unittest.TestCase):
    def test_cosine_warmup_schedule(self):
        self.assertLess(lr_multiplier(1, 100, 10), lr_multiplier(10, 100, 10))
        self.assertAlmostEqual(lr_multiplier(10, 100, 10), 1.0, places=5)
        self.assertGreater(lr_multiplier(50, 100, 10), lr_multiplier(100, 100, 10))
        self.assertAlmostEqual(lr_multiplier(100, 100, 10), 0.1, places=5)

    def test_clean_target_filters_fake_actions_creds_and_placeholders(self):
        ok, reason = _clean_target("理解您遇到页面闪退的焦急心情，请告知手机系统以便继续排查。", "策略5 情感管理")
        self.assertIsNotNone(ok)
        self.assertIsNone(reason)

        for bad_txt, strat in (
            ("已为您开启自动还款功能，设置即时生效。", "策略8 解决实施"),
            ("为了核实身份，请提供您的身份证号和手机号。", "策略2 确认身份"),
            ("欢迎致电XX客服，我们将为您查询尾号XXXX。", "策略1 礼貌问候"),
            ("预计今天下午5点前到账，请留意短信。", "策略7 信息传达"),
        ):
            cleaned, bad_reason = _clean_target(bad_txt, strat)
            self.assertIsNone(cleaned, bad_txt)
            self.assertIsNotNone(bad_reason)

    def test_build_dpo_pairs_has_distinct_chosen_and_rejected(self):
        sample_rows = [
            {
                "kind": "strategy_reply",
                "group": f"g{i}",
                "topic": "技术支持与在线服务",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "App 闪退"},
                    {"role": "assistant", "content": "请问您在哪个页面遇到闪退，用的是什么手机系统？"},
                    {"role": "user", "content": "苹果手机，点还款页就闪退。"},
                ],
                "target": "[策略] 策略6 提供建议\n[回复] 感谢提供系统信息。建议您先更新至最新版本并记录出错时间，若仍异常可向官方技术支持反馈。",
            }
            for i in range(10)
        ]
        pairs = build_pairs_for_split(sample_rows, 8, random.Random(7))
        self.assertEqual(len(pairs), 8)
        for p in pairs:
            self.assertNotEqual(p["chosen"], p["rejected"])
            self.assertIn("[策略]", p["chosen"])
            self.assertIn("[回复]", p["chosen"])

    def test_memory_safe_dpo_step_matches_joint_gradient(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed in local CPU environment")

        class TinyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.drop = nn.Dropout(0.25)
                self.proj = nn.Linear(8, 16)

            def forward(self, input_ids, use_cache=False):
                h = self.proj(self.drop(self.emb(input_ids)))
                return type("Out", (), {"logits": h})()

        torch.manual_seed(42)
        m_joint = TinyLM()
        m_split = TinyLM()
        m_split.load_state_dict(m_joint.state_dict())
        m_joint.eval()
        m_split.eval()

        item = {
            "prefix_len": 3,
            "chosen_ids": [1, 2, 3, 4, 5, 6],
            "rejected_ids": [1, 2, 3, 7, 8],
            "ref_w": -6.2,
            "ref_l": -5.4,
        }
        dev = torch.device("cpu")
        pw, mpw = sequence_logp(m_joint, item["chosen_ids"], item["prefix_len"], dev)
        pl, _ = sequence_logp(m_joint, item["rejected_ids"], item["prefix_len"], dev)
        loss, dpo_l, margin = dpo_objective(pw, pl, item["ref_w"], item["ref_l"], mpw, beta=0.1, nll_alpha=0.15)
        (loss * 0.5).backward()

        loss_v, dpo_l_v, margin_v = dpo_step_pair(m_split, item, dev, 0.1, 0.15, 0.5, random.Random(9))
        self.assertAlmostEqual(loss_v, float(loss.item()), places=5)
        self.assertAlmostEqual(dpo_l_v, float(dpo_l.item()), places=5)
        self.assertAlmostEqual(margin_v, float(margin.item()), places=5)
        for p1, p2 in zip(m_joint.parameters(), m_split.parameters()):
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-5), (p1.grad - p2.grad).abs().max())


if __name__ == "__main__":
    unittest.main()

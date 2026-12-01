import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from finserve.protocol import route_messages
from training.data import near_groups, read_lines, jsonl
from training.fit import encode
from evaluation.public import blind, customer_digest, export, replay


class ToyTokenizer:
    eos_token_id = 0

    def get_chat_template(self):
        return "enable_thinking"

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert enable_thinking is False
        return [1, 2, 3]

    def encode(self, text, add_special_tokens=False):
        return [10 + i for i, _ in enumerate(text)]


class DataTest(unittest.TestCase):
    def test_formal_history_retains_old_reference(self):
        hist = [{"user": f"客户第{i}轮", "reply": "已记录"} for i in range(9)]
        formal = json.loads(
            route_messages(hist, None, "T1050", "我指的是开头那件事", 12)[1]["content"]
        )
        self.assertEqual(formal["最近对话"][0]["客户"], "客户第0轮")
        self.assertEqual(formal["状态"]["当前交易"], "T1050")

    def test_mask_and_non_thinking_template(self):
        row = {"target": "D", "messages": [{"role": "user", "content": "确认提交"}]}
        ids, labels = encode(row, ToyTokenizer(), 8)
        self.assertEqual(ids, [1, 2, 3, 10, 0])
        self.assertEqual(labels, [-100, -100, -100, 10, 0])

    def test_near_groups_ignore_changed_numbers(self):
        def row(text):
            return {"dialogue": [{"speaker": "客户", "text": text}]}

        ids = near_groups(
            [
                row("我想查询编号12346的交易记录"),
                row("我想查询编号85698的交易记录"),
                row("请求转接人工顾问"),
            ]
        )
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[1], ids[2])

    def test_blind_packet_never_names_model(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            jsonl(root / "sample", [{"id": "P001", "turn": 1, "topic": "测试"}])
            jsonl(
                root / "refs",
                [
                    {
                        "id": "P001",
                        "refs": [{"reference": "参考", "strategy": ""}],
                        "customers_sha256": customer_digest(["客户"]),
                    }
                ],
            )
            for version in ("base", "fit"):
                loc = root / version
                loc.mkdir()
                (loc / "P001.json").write_text(
                    json.dumps(
                        {
                            "id": "P001",
                            "turns": [
                                {
                                    "user": "客户",
                                    "reply": "答复",
                                    "model": version,
                                    "event": "policy",
                                    "receipt": {"policy": "dispute"},
                                    "policy_text": "回放当时使用的核查资料。",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
            blind(
                root / "sample",
                root / "refs",
                root / "base",
                root / "fit",
                root / "raters",
                7,
            )
            rows = read_lines(root / "raters" / "rating.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                {r["sample"] for r in rows},
                {
                    r["sample"]
                    for r in read_lines(root / "raters" / "private_key.jsonl")
                },
            )
            self.assertTrue(
                all("version" not in r and "model" not in r["history"][0] for r in rows)
            )
            self.assertTrue(
                all(
                    r["history"][0]["业务回执"] == {"policy": "dispute"}
                    and "核查" in r["history"][0]["业务资料"]
                    for r in rows
                )
            )
            for wrong_turns in ([], [{"user": "另一个输入"}]):
                (root / "fit" / "P001.json").write_text(
                    json.dumps({"id": "P001", "turns": wrong_turns}), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "回放与脱敏评审材料不一致"):
                    blind(
                        root / "sample",
                        root / "refs",
                        root / "base",
                        root / "fit",
                        root / "raters",
                        7,
                    )

    def test_public_export_redacts_stably_and_keeps_references_offline(self):
        customer = "邮箱 Test+1@example.invalid，手机号 138 0000 0000。请查 T12345678，金额 12345678 元。"
        agent = "联系 TEST+1@example.invalid 或 +86-138-0000-0000。离线参考专用。"
        rows = [
            {
                "source": "测试",
                "dialogue": [
                    {"speaker": "客户", "text": customer},
                    {"speaker": "客服", "text": agent},
                    {"speaker": "客户", "text": "验证码是 123456，工单 K1234。"},
                    {"speaker": "客服", "text": "已记录验证码 123456。"},
                ],
            }
            for _ in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp, patch(
            "evaluation.public.read_file", return_value=rows
        ):
            dest = Path(tmp)
            export(None, dest, 2413)
            first = {p.name: p.read_bytes() for p in dest.iterdir()}
            export(None, dest, 2413)
            self.assertEqual(first, {p.name: p.read_bytes() for p in dest.iterdir()})
            inp = read_lines(dest / "customers.jsonl")[0]
            refs = read_lines(dest / "offline_references.jsonl")[0]
            self.assertEqual(
                inp["customers"],
                [
                    "邮箱 【邮箱1】，手机号 【手机号2】。请查 T12345678，金额 12345678 元。",
                    "验证码是 【标识3】，工单 K1234。",
                ],
            )
            self.assertEqual(set(inp), {"customers", "id"})
            self.assertEqual(
                refs["refs"][0]["reference"],
                "联系 【邮箱1】 或 【手机号2】。离线参考专用。",
            )
            self.assertIn("【标识3】", refs["refs"][1]["reference"])
            rows[0]["dialogue"][1]["text"] = "不同的离线参考 extra@example.invalid"
            export(None, dest, 2413)
            self.assertEqual(
                first["customers.jsonl"], (dest / "customers.jsonl").read_bytes()
            )
            raw = dest / "raw.jsonl"
            jsonl(raw, [{"id": "P001", "customers": [customer]}])
            with self.assertRaisesRegex(ValueError, "未替换的标识"):
                replay(raw, dest / "raw-out", None, None)


if __name__ == "__main__":
    unittest.main()

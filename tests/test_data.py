import json
import tempfile
import unittest
from pathlib import Path
from finserve.protocol import route_messages
from training.data import near_groups, read_lines, jsonl
from training.fit import encode
from evaluation.public import blind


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
                [{"id": "P001", "refs": [{"reference": "参考", "strategy": ""}]}],
            )
            for version in ("base", "fit"):
                loc = root / version
                loc.mkdir()
                (loc / "P001.json").write_text(
                    json.dumps(
                        {"turns": [{"user": "客户", "reply": "答复", "model": version}]}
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


if __name__ == "__main__":
    unittest.main()

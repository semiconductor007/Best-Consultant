import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation.ratings import METRICS, REASON, summarize
from training.data import jsonl


class RatingsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.packet, self.keys = [], []
        for i, (ident, version) in enumerate((("P001", "微调"), ("P001", "原版"),
                                               ("P002", "原版"), ("P002", "微调")), 1):
            token = f"R{i:03d}"
            self.packet.append({
                "sample": token, "id": ident, "turn": 1, "topic": "合成话题",
                "history": [{"客户": "合成问题", "客服": f"合成回复{i}", "事件": "ask", "业务回执": {}}],
                "reference": "合成参考" if ident == "P001" else "", "strategy": "",
                **dict.fromkeys(METRICS), REASON: "",
            })
            self.keys.append({"sample": token, "version": version})
        self.a = copy.deepcopy(self.packet)
        for r, scores in zip(self.a, ((1, 1, 1), (0, 1, 0), (1, None, 0), (0, 0, 1))):
            r.update(zip(METRICS, scores))
        self.a[2][REASON] = "上下文失配"
        self.b = copy.deepcopy(self.a)
        self.b[0][METRICS[0]] = 0
        self.b[2][METRICS[1]] = 1
        self.b[2][REASON] = ""

    def result(self, *, original=True):
        for name, rows in (("a", self.a), ("b", self.b[::-1]), ("key", self.keys[::-1]),
                           ("packet", self.packet)):
            jsonl(self.root / name, rows)
        return summarize(self.root / "a", self.root / "b", self.root / "key",
                         self.root / "packet" if original else None)

    def test_mixed_order_partial_scores_and_turn_pairing(self):
        result = self.result()
        self.assertEqual(result, self.result(original=False))
        base = result["rater_1"]["versions"]["原版"]
        self.assertEqual(base["metrics"][METRICS[0]], {"ones": 1, "scored": 2})
        self.assertEqual(base["metrics"][METRICS[1]], {"ones": 1, "scored": 1})
        self.assertEqual(base["paired_complete_metrics"][METRICS[0]], {"ones": 0, "scored": 1})
        self.assertEqual(base["missing_reference_rounds"], 1)
        self.assertEqual(base["context_mismatch_rounds"], 1)
        self.assertEqual(result["rater_2"]["paired_complete_rounds"], 2)
        self.assertEqual(result["rater_1"]["paired_changes"][METRICS[0]]["improved"], 1)
        self.assertEqual([d["sample"] for d in result["disagreements"]], ["R001", "R003"])
        self.assertEqual(result["disagreements"][1]["fields"][METRICS[1]], {"rater_1": None, "rater_2": 1})

    def test_empty_denominator(self):
        for r in self.a:
            r.update(dict.fromkeys(METRICS))
            r[REASON] = "这一轮找不到客户指代的上一条答复"
        rater = self.result()["rater_1"]
        self.assertEqual(rater["paired_complete_rounds"], 0)
        self.assertEqual(rater["versions"]["微调"]["metrics"][METRICS[2]], {"ones": 0, "scored": 0})

    def test_missing_or_duplicate_sample(self):
        last = self.b.pop()
        with self.assertRaisesRegex(ValueError, "集合"):
            self.result()
        self.b.append(copy.deepcopy(self.b[0]))
        with self.assertRaisesRegex(ValueError, "重复"):
            self.result()
        self.b[-1] = last
        self.keys.pop()
        with self.assertRaisesRegex(ValueError, "集合"):
            self.result()

    def test_unfinished_or_invalid_scores(self):
        for score in (None, True, 1.0, "0", 2):
            with self.subTest(score=score):
                self.a[0][METRICS[1]] = score
                with self.assertRaises(ValueError):
                    self.result()
        self.a[0][METRICS[1]] = 1
        del self.b[0][REASON]
        with self.assertRaisesRegex(ValueError, "评分栏"):
            self.result()

    def test_immutable_fields_and_original_packet(self):
        self.a[0]["history"][0]["客服"] = "已修改"
        with self.assertRaisesRegex(ValueError, "修改"):
            self.result(original=False)
        self.b[0]["history"][0]["客服"] = "已修改"
        with self.assertRaisesRegex(ValueError, "修改"):
            self.result()

    def test_bad_key_or_missing_counterpart(self):
        self.keys[0]["version"] = "其他模型"
        with self.assertRaisesRegex(ValueError, "版本"):
            self.result()
        self.keys[0]["version"] = self.keys[1]["version"]
        with self.assertRaisesRegex(ValueError, "重复出现"):
            self.result()
        self.keys.pop(0)
        for rows in (self.a, self.b, self.packet):
            rows.pop(0)
        with self.assertRaisesRegex(ValueError, "缺少对应版本"):
            self.result()

    def test_cross_version_inputs_match(self):
        for rows in (self.a, self.b, self.packet):
            rows[0]["history"][0]["客户"] = "另一问题"
        with self.assertRaisesRegex(ValueError, "两版的客户历史"):
            self.result()

    def test_same_rater_file_rejected(self):
        self.result()
        with self.assertRaisesRegex(ValueError, "独立文件"):
            summarize(self.root / "a", self.root / "a", self.root / "key")

    def test_cli_writes_utf8_report_and_protects_input(self):
        expected = self.result()
        args = [sys.executable, "-m", "evaluation.ratings", *[str(self.root / f) for f in ("a", "b", "key")],
                "--packet", str(self.root / "packet"), "--out"]
        output = self.root / "summary.json"
        subprocess.run(args + [str(output)], check=True, capture_output=True)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), expected)
        original = (self.root / "a").read_bytes()
        failed = subprocess.run(args + [str(self.root / "a")], capture_output=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual((self.root / "a").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()

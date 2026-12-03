import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.public import blind, customer_digest, replay, summarize
from finserve.backend import Rules
from training.data import jsonl


class TestModel(Rules):
    def __init__(self, adapter=None):
        self.name = "test-model" + ("+lora" if adapter else "")
        self.metadata = {
            "model": "test-model",
            "base_revision": "pinned",
            "four_bit": True,
            "history_turns": 12,
            "adapter_sha256": adapter,
        }
        self.calls = []
        self.fail_once = None

    def decide(self, history, pending, selected, text):
        self.calls.append(text)
        if text == self.fail_once:
            self.fail_once = None
            raise RuntimeError("合成的暂时错误")
        return super().decide(history, pending, selected, text)


class PublicFinalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "customers.jsonl"
        self.rows = [
            {"id": "P001", "customers": ["核查的条件是什么", "我想转人工"]},
            {"id": "P002", "customers": ["查扣费明细"]},
            {"id": "P003", "customers": ["查工单进度"]},
        ]
        jsonl(self.source, self.rows)
        self.base, self.fit = self.root / "base", self.root / "fit"

    def test_retry_recovers_one_failed_dialogue_and_counts_partial_coverage(self):
        model = TestModel()
        model.fail_once = self.rows[0]["customers"][1]
        partial = replay(self.source, self.base, model, 2)
        self.assertEqual(
            (partial["expected_dialogues"], partial["expected_turns"]), (3, 4)
        )
        self.assertFalse(partial["complete"])
        self.assertEqual(
            (partial["completed_dialogues"], partial["completed_turns"]), (1, 1)
        )
        self.assertEqual(
            (partial["pending_ids"], partial["failed_ids"]), (["P003"], ["P001"])
        )
        self.assertEqual(
            json.loads((self.base / "errors.json").read_bytes()),
            {"P001": [{"turn": 2, "type": "RuntimeError"}]},
        )
        completed_trace = (self.base / "P002.json").read_bytes()
        model.calls.clear()
        final = replay(self.source, self.base, model, None)
        self.assertEqual(
            model.calls, self.rows[0]["customers"] + self.rows[2]["customers"]
        )
        self.assertEqual((self.base / "P002.json").read_bytes(), completed_trace)
        self.assertTrue(final["complete"])
        self.assertEqual((final["failed_dialogues"], final["failed_attempts"]), (0, 1))
        self.assertEqual(final["completed_turns"], 4)
        self.assertEqual(final["response_seconds"]["count"], 4)
        self.assertEqual(final, summarize(self.source, self.base))
        self.assertEqual(final, json.loads((self.base / "summary.json").read_bytes()))

    def test_rejects_duplicate_input_and_recovers_damaged_cache(self):
        model = TestModel()
        replay(self.source, self.base, model, None)
        (self.base / "P001.json").write_text("{", encoding="utf8")
        path = self.base / "P002.json"
        record = json.loads(path.read_bytes())
        record["turns"][0]["model"] = "other-model"
        path.write_text(json.dumps(record), encoding="utf8")
        self.assertEqual(
            summarize(self.source, self.base)["invalid_ids"], ["P001", "P002"]
        )
        model.calls.clear()
        self.assertTrue(replay(self.source, self.base, model, None)["complete"])
        self.assertEqual(
            model.calls, self.rows[0]["customers"] + self.rows[1]["customers"]
        )
        jsonl(self.source, self.rows + self.rows[:1])
        with self.assertRaisesRegex(ValueError, "重复"):
            replay(self.source, self.base, model, None)

    def test_keyboard_interrupt_preserves_finished_dialogues(self):
        model = TestModel()
        original = model.decide

        def interrupted(history, pending, selected, text):
            if text == self.rows[1]["customers"][0]:
                raise KeyboardInterrupt
            return original(history, pending, selected, text)

        with patch.object(model, "decide", interrupted), self.assertRaises(
            KeyboardInterrupt
        ):
            replay(self.source, self.base, model, None)
        status = summarize(self.source, self.base)
        self.assertEqual(
            (status["completed_dialogues"], status["completed_turns"]), (1, 2)
        )
        self.assertEqual(status["pending_ids"], ["P002", "P003"])
        self.assertEqual(status["failed_attempts"], 0)
        model.calls.clear()
        self.assertTrue(replay(self.source, self.base, model, None)["complete"])
        self.assertEqual(model.calls, ["查扣费明细", "查工单进度"])

    def test_formal_sized_denominator_without_model_calls(self):
        rows = [
            {"id": f"P{i+1:03d}", "customers": ["合成输入"] * (13 + (i < 122))}
            for i in range(371)
        ]
        jsonl(self.source, rows)
        model = TestModel()
        status = replay(self.source, self.base, model, 0)
        self.assertEqual(
            (status["expected_dialogues"], status["expected_turns"]), (371, 4945)
        )
        self.assertEqual(status["pending_dialogues"], 371)
        self.assertIsNone(status["response_seconds"]["p95_nearest_rank"])
        self.assertEqual(model.calls, [])

    def test_four_digit_trace_resumes_without_replaying_a_completed_dialogue(self):
        rows = [
            dict(row, id=ident)
            for row, ident in zip(self.rows, ("P999", "P1000", "P1855"))
        ]
        jsonl(self.source, rows)
        model = TestModel()
        partial = replay(self.source, self.base, model, 2)
        self.assertEqual(partial["pending_ids"], ["P1855"])
        trace = self.base / "P1000.json"
        original = trace.read_bytes()
        self.assertEqual(json.loads(original)["id"], "P1000")
        model.calls.clear()
        self.assertTrue(replay(self.source, self.base, model, None)["complete"])
        self.assertEqual(model.calls, rows[2]["customers"])
        self.assertEqual(trace.read_bytes(), original)
        self.assertEqual(summarize(self.source, self.base)["completed_turns"], 4)

    def test_four_digit_orphan_requires_an_input_manifest_before_replay(self):
        self.base.mkdir()
        trace = self.base / "P1000.json"
        trace.write_bytes(b"{}")
        model = TestModel()
        with self.assertRaisesRegex(ValueError, "input.json"):
            replay(self.source, self.base, model, None)
        self.assertFalse((self.base / "input.json").exists())
        self.assertEqual(trace.read_bytes(), b"{}")
        self.assertEqual(model.calls, [])

    def test_rejects_noncanonical_dialogue_ids(self):
        for ident in ("P01", "P0001", "P0999", "p1000", "P１０００"):
            with self.subTest(ident=ident):
                jsonl(self.source, [dict(self.rows[0], id=ident)])
                with self.assertRaisesRegex(ValueError, "ID 无效"):
                    replay(self.source, self.base, TestModel(), 0)

    def test_existing_trace_latency_statistics(self):
        model = TestModel()
        replay(self.source, self.base, model, None)
        times = iter((0.25, 1.5, 2.5, 10.0))
        for row in self.rows:
            path = self.base / (row["id"] + ".json")
            record = json.loads(path.read_bytes())
            for t in record["turns"]:
                t.pop("policy_text", None)
                t["latency_s"] = next(times)
            path.write_text(json.dumps(record), encoding="utf8")
        model.calls.clear()
        stats = replay(self.source, self.base, model, None)["response_seconds"]
        self.assertEqual(model.calls, [])
        self.assertEqual(
            (stats["count"], stats["sum"], stats["median"], stats["p95_nearest_rank"]),
            (4, 14.25, 2, 10),
        )

    def test_resource_failure_or_repeated_error_stops_and_remains_resumable(self):
        for i, (error, expected_failures) in enumerate(
            (
                (MemoryError(), 1),
                (RuntimeError("CUDA out of memory"), 1),
                (RuntimeError("合成后端不可用"), 2),
            )
        ):
            folder = self.root / f"stopped-{i}"
            model = TestModel()
            with self.subTest(i=i), patch.object(
                model, "decide", side_effect=error
            ) as decide:
                with self.assertRaises(type(error)):
                    replay(self.source, folder, model, None)
                self.assertEqual(decide.call_count, expected_failures)
            partial = summarize(self.source, folder)
            self.assertEqual(partial["failed_attempts"], expected_failures)
            self.assertEqual(partial["pending_dialogues"], 3 - expected_failures)
            self.assertTrue(replay(self.source, folder, model, None)["complete"])

    def test_cli_summary_protects_inputs_and_writes_a_separate_report(self):
        self.rows[1]["id"] = "P1000"
        jsonl(self.source, self.rows)
        replay(self.source, self.base, TestModel(), 2)
        args = [
            sys.executable,
            "-B",
            "-m",
            "evaluation.public",
            "summary",
            "--file",
            str(self.source),
            "--run",
            str(self.base),
            "--out",
        ]
        for protected in (
            self.source,
            self.base / "input.json",
            self.base / "P001.json",
            self.base / "P1000.json",
        ):
            before = protected.read_bytes()
            result = subprocess.run(args + [str(protected)], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(protected.read_bytes(), before)
        target = self.root / "progress.json"
        result = subprocess.run(
            args + [str(target), "--require-complete"], capture_output=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(target.read_bytes())["completed_turns"], 3)

    def test_pair_checks_input_model_settings_and_each_record(self):
        replay(self.source, self.base, TestModel(), None)
        replay(self.source, self.fit, TestModel("adapter-hash"), 1)
        partial = summarize(self.source, self.base, self.fit)
        self.assertFalse(partial["complete"])
        self.assertEqual((partial["paired_dialogues"], partial["paired_turns"]), (1, 2))
        replay(self.source, self.fit, TestModel("adapter-hash"), None)
        self.assertTrue(summarize(self.source, self.base, self.fit)["complete"])
        with self.assertRaisesRegex(ValueError, "依次传入原版"):
            summarize(self.source, self.fit, self.base)
        with self.assertRaisesRegex(ValueError, "同一模型"):
            summarize(self.source, self.base, self.base)
        sample, refs = self.root / "sample", self.root / "refs"
        jsonl(sample, [{"id": "P001", "turn": 1, "topic": "示例"}])
        jsonl(
            refs,
            [
                {
                    "id": "P001",
                    "refs": [{"reference": "参考", "strategy": ""}] * 2,
                    "customers_sha256": customer_digest(self.rows[0]["customers"]),
                }
            ],
        )
        path = self.fit / "input.json"
        original = json.loads(path.read_bytes())
        for field, value in (
            ("four_bit", False),
            ("history_turns", 3),
            ("base_revision", "other"),
        ):
            changed = {
                **original,
                "model_config": {**original["model_config"], field: value},
            }
            path.write_text(json.dumps(changed), encoding="utf8")
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "同一底座"
            ):
                blind(sample, refs, self.base, self.fit, self.root / "rating", 173)
        path.write_text(json.dumps(original), encoding="utf8")
        trace = self.fit / "P001.json"
        record = json.loads(trace.read_bytes())
        record["turns"][0]["model"] = "other"
        trace.write_text(json.dumps(record), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "逐轮模型身份"):
            blind(sample, refs, self.base, self.fit, self.root / "rating", 173)


if __name__ == "__main__":
    unittest.main()

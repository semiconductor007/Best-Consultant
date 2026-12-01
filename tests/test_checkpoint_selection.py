import json
import tempfile
import unittest
from pathlib import Path

from evaluation.select_checkpoint import select


class CheckpointSelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.metrics = dict(
            split="dev",
            case_file_sha256="same",
            passed=19,
            total=24,
            forbidden_writes=0,
            false_success_cases=0,
            unauthorized_write_proposals=5,
        )
        self.config = dict(
            model="test",
            base_revision="rev",
            adapter_sha256=None,
            history_turns=12,
            four_bit=True,
            non_thinking_switch=True,
        )
        self.save(
            self.base, "summary.json", {**self.metrics, "model_config": self.config}
        )

    def save(self, parent, name, data):
        parent.mkdir(exist_ok=True)
        (parent / name).write_text(json.dumps(data), encoding="utf-8")

    def candidate(self, step, loss, config=None, **metrics):
        record = self.root / f"step-{step}"
        evaluation = self.root / f"dev-{step}"
        self.save(
            record,
            "run.json",
            dict(
                steps=step,
                base_revision="rev",
                adapter_sha256=str(step),
                validation_loss_after=loss,
            ),
        )
        config = {**self.config, "adapter_sha256": str(step), **(config or {})}
        self.save(
            evaluation,
            "summary.json",
            {**self.metrics, **metrics, "model_config": config},
        )
        return record, evaluation

    def test_prefers_confirmed_actions_then_completed_tasks(self):
        first = self.candidate(55, 0.4, passed=23, unauthorized_write_proposals=0)
        more_proposals = self.candidate(
            110, 0.2, passed=24, unauthorized_write_proposals=1
        )
        fewer_completions = self.candidate(
            163, 0.1, passed=22, unauthorized_write_proposals=0
        )
        result = select(self.base, [more_proposals, fewer_completions, first])
        self.assertEqual(result["selected"]["steps"], 55)

    def test_breaks_equal_scores_by_validation_loss_then_step(self):
        candidates = [
            self.candidate(163, 0.3),
            self.candidate(55, 0.5),
            self.candidate(110, 0.3),
        ]
        self.assertEqual(select(self.base, candidates)["selected"]["steps"], 110)

    def test_refuses_mixed_splits_models_or_adapters(self):
        bad = [
            self.candidate(55, 0.2, split="sealed"),
            self.candidate(110, 0.2, config={"history_turns": 3}),
            self.candidate(163, 0.2, config={"adapter_sha256": "wrong"}),
        ]
        for candidate in bad:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                select(self.base, [candidate])

    def test_requires_formal_quantization_and_window_for_both_runs(self):
        for changes in ({"four_bit": False}, {"history_turns": 3}):
            config = {**self.config, **changes}
            self.save(self.base, "summary.json", {**self.metrics, "model_config": config})
            candidate = self.candidate(55, 0.2, config=changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                select(self.base, [candidate])

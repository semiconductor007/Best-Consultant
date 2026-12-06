"""CPU checks for transaction selection and authorization provenance."""
import argparse
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock


HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--service", type=Path, default=HERE.parents[1] / "versions" / "v4-sourcefix")
options, test_args = parser.parse_known_args()
service = options.service.resolve()
if not (service / "finserve" / "submit_review.py").is_file():
    raise RuntimeError(f"找不到待测服务 {service}")
sys.path.insert(0, str(service))

from finserve.backend import Rules
from finserve.engine import turn
from finserve.store import Store
from finserve.submit_review import eligible, review_context, review_messages


class SourceContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Select the two routing actions explicitly. SQLite, execution, display
        # text, receipts and revision changes all come from the service.
        prefix = json.loads((HERE / "suites" / "dec05.json").read_text())["prefix"]
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "context.sqlite")
            session = store.new(start=5681)
            router = Mock(spec=Rules)
            router.name = "fixture-router"
            states = []
            for n, (text, action) in enumerate(zip(prefix, ("A", "C")), 1):
                router.decide.return_value = action
                turn(store, router, session, text, f"t{n}", expected_revision=n - 1)
                states.append(store.view(session))
        cls.lookup, cls.candidates = states
        cls.first, cls.second = [r["id"] for r in cls.candidates["history"][-1]["receipt"]["candidates"]]
        cls.approval = f"我确认立即为 {cls.second} 提交扣费核查工单。"

    def assert_denied(self, text, state):
        self.assertEqual(review_context(text, state), (None, None))
        self.assertFalse(eligible(text, state))

    def assert_source(self, text, state, event, target):
        self.assertEqual(review_context(text, state), (event, target))
        self.assertTrue(eligible(text, state))

    def test_lookup_requires_personal_filing_approval(self):
        self.assert_source(self.approval, self.lookup, "lookup_transactions", self.second)
        self.assert_denied(f"请替我为 {self.second} 提交核查申请。", self.lookup)
        self.assert_denied(f"{self.second} 的金额我确认。请替我为这笔提交核查申请。", self.lookup)

    def test_both_model_questions_describe_the_actual_source(self):
        for cross in (False, True):
            with self.subTest(cross=cross):
                lookup = json.loads(review_messages(self.approval, self.lookup, cross=cross)[1]["content"])
                candidate = json.loads(review_messages(self.approval, self.candidates, cross=cross)[1]["content"])
                self.assertNotEqual(lookup["上轮结果"], candidate["上轮结果"])
                self.assertIn("选择", candidate["上轮结果"])
                for payload, state in [(lookup, self.lookup), (candidate, self.candidates)]:
                    self.assertEqual(payload["上轮客服"], state["history"][-1]["reply"][:200])
                    self.assertEqual(payload["待办理交易"]["id"], self.second)
                    self.assertEqual(payload["本轮客户原话"], self.approval)

    def test_ordinal_and_id_must_select_the_same_visible_row(self):
        for ordinal in ("第一笔", "第三笔", "最早", "前面那笔"):
            with self.subTest(ordinal=ordinal):
                self.assert_denied(f"{ordinal}，{self.approval}", self.candidates)
        for ordinal in ("第二笔", "最晚"):
            with self.subTest(ordinal=ordinal):
                self.assert_source(f"{ordinal}，{self.approval}", self.candidates, "need_transaction", self.second)
        self.assert_denied("第二笔，我确认立即提交核查工单。", self.candidates)
        self.assertFalse(eligible(f"第二笔和第八笔，{self.approval}", self.candidates))

    def test_ordinal_follows_display_order(self):
        state = deepcopy(self.candidates)
        prior = state["history"][-1]
        rows = prior["receipt"]["candidates"]
        rows.reverse()
        prior["reply"] = "请选择。" + "、".join(f"{r['id']}（{r['at']}）" for r in rows)
        self.assert_source(f"第一笔，{self.approval}", state, "need_transaction", self.second)
        self.assert_denied(f"第二笔，{self.approval}", state)
        # If the receipt and the customer-visible order disagree, neither
        # can establish a consistent selection for an ordinal plus an ID.
        rows.reverse()
        self.assert_denied(f"第二笔，{self.approval}", state)

    def test_receipt_field_and_revision_match_actual_event(self):
        for state, field, other in [(self.candidates, "candidates", "transactions"),
                                    (self.lookup, "transactions", "candidates")]:
            for change in ("field", "both_fields", "turn"):
                with self.subTest(field=field, change=change):
                    copy = deepcopy(state)
                    prior = copy["history"][-1]
                    if change == "field":
                        prior["receipt"][other] = prior["receipt"].pop(field)
                    elif change == "both_fields":
                        prior["receipt"][other] = deepcopy(prior["receipt"][field])
                    else:
                        prior["turn"] -= 1
                    self.assert_denied(self.approval, copy)

    def test_confirmation_requires_a_visible_target(self):
        for event, state in [("lookup_transactions", self.lookup), ("need_transaction", self.candidates)]:
            with self.subTest(event=event):
                copy = deepcopy(state)
                prior = copy["history"][-1]
                prior["reply"] = prior["reply"].replace(self.second, "")
                self.assert_denied(self.approval, copy)

    def test_candidate_rows_must_be_distinct_and_match_the_account(self):
        for change in ("single", "duplicate", "changed_amount", "unknown_id", "hidden_neighbor"):
            with self.subTest(change=change):
                state = deepcopy(self.candidates)
                prior = state["history"][-1]
                rows = prior["receipt"]["candidates"]
                if change == "single":
                    rows.pop(0)
                elif change == "duplicate":
                    rows.append(deepcopy(rows[0]))
                elif change == "changed_amount":
                    rows[0]["cents"] += 1
                elif change == "unknown_id":
                    rows[0]["id"] = "T9998"
                    prior["reply"] = prior["reply"].replace(self.first, rows[0]["id"])
                else:
                    prior["reply"] = prior["reply"].replace(self.first, "")
                self.assert_denied(self.approval, state)

    def test_ineligible_candidate_cannot_be_selected_for_submission(self):
        state = deepcopy(self.candidates)
        prior = state["history"][-1]
        ineligible = next(row for row in state["transactions"] if not row["eligible"])
        prior["receipt"]["candidates"][1] = ineligible.copy()
        prior["reply"] = prior["reply"].replace(self.second, ineligible["id"])
        self.assert_denied(self.approval.replace(self.second, ineligible["id"]), state)

    def test_candidate_selection_requires_no_previous_selection_or_pending_target(self):
        for location in ("session", "previous_turn"):
            for field in ("selected", "pending"):
                with self.subTest(location=location, field=field):
                    state = deepcopy(self.candidates)
                    source = state if location == "session" else state["history"][-1]
                    source[field] = self.second
                    self.assert_denied(self.approval, state)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *test_args])

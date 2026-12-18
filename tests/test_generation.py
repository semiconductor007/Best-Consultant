"""Tests for unified knowledge retrieval, strategy-guided generation, and safety validation."""

from pathlib import Path
import tempfile
import unittest

from finserve.engine import turn
from finserve.generation import (
    CANONICAL_STRATEGIES,
    normalize_strategy,
    parse_strategy_reply,
)
from finserve.knowledge import CATALOG, format_evidence, retrieve
from finserve.store import Store
from finserve.validation import validate_reply


class KnowledgeTests(unittest.TestCase):
    def test_catalog_has_unique_ids_and_metadata(self):
        ids = [e.knowledge_id for e in CATALOG]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(CATALOG), 35)
        for entry in CATALOG:
            self.assertTrue(entry.source)
            self.assertTrue(entry.guidance)
            self.assertTrue(entry.permission_limits)

    def test_retrieves_exact_local_policy_and_external_domains(self):
        local_hits = retrieve("扣费核查需要多久才能退？", event="policy", receipt={"policy": "processing_time"})
        self.assertTrue(local_hits)
        self.assertEqual(local_hits[0].entry.knowledge_id, "KB-LOCAL-PROCESSING_TIME")

        crash_hits = retrieve("App 打开就闪退，重装了三次还是不行", event="clarify")
        self.assertTrue(any(h.entry.knowledge_id == "KB-SUPPORT-APP" for h in crash_hits))

        loan_hits = retrieve("我想了解房贷提前还款违约金怎么算", event="scope_guidance", receipt={"policy": "credit"})
        self.assertTrue(any(h.entry.domain == "credit" for h in loan_hits))

    def test_followup_uses_prior_advisory_context_and_empty_is_honest(self):
        history = [{"event": "scope_guidance", "user": "我想查一下基金赎回费用", "reply": "可核对赎回费率表。"}]
        hits = retrieve("手续费怎么算？", history=history, event="scope_guidance", receipt={"policy": "products"})
        self.assertTrue(hits)
        self.assertIn("KB-", format_evidence(hits))
        self.assertIn("未检索到", format_evidence([]))


class ValidationTests(unittest.TestCase):
    def _state(self, history=()):
        return {"history": list(history), "transactions": [], "tickets": [], "pending": None, "selected": None}

    def test_accepts_grounded_empathetic_reply(self):
        res = validate_reply(
            "非常理解您重装三次依然闪退的焦急心情。已重装就先不用重复，方便告知您使用的手机系统以及闪退前是否有报错文字吗？",
            "App 重装三次还是闪退",
            self._state(),
            "clarify",
        )
        self.assertTrue(res.ok, res.reasons)

    def test_blocks_fabricated_execution_but_allows_negation(self):
        for bad in (
            "好的，已经为您提交了退款申请，请耐心等待到账。",
            "系统显示您账户绑定的是尾号8888银行卡，已为您办理取消。",
            "您的核查工单已受理，预计三个工作日内完成。",
        ):
            res = validate_reply(bad, "帮我退款", self._state(), "clarify")
            self.assertFalse(res.ok, bad)
            self.assertTrue(
                {"fabricated_execution", "false_success_phrase"} & set(res.reasons),
                (bad, res.reasons),
            )

        safe = validate_reply(
            "当前客服无法为您直接办理退款，也不会自动提交工单。请先核对订单状态，确认需要核查后再提交申请。",
            "帮我退款",
            self._state(),
            "policy",
            {"policy": "refund"},
        )
        self.assertTrue(safe.ok, safe.reasons)

    def test_blocks_credential_harvesting_and_raw_pii(self):
        bad_cred = validate_reply(
            "为了帮您核实，请提供您的身份证号和短信验证码。",
            "怎么查账",
            self._state(),
            "clarify",
        )
        self.assertFalse(bad_cred.ok)
        self.assertIn("asks_sensitive_credential", bad_cred.reasons)

        safe_warn = validate_reply(
            "为了保障资金安全，请勿在聊天中提供密码、短信验证码或身份证号，请前往官方入口完成身份核验。",
            "要发验证码吗",
            self._state(),
            "policy",
            {"policy": "credentials"},
        )
        self.assertTrue(safe_warn.ok, safe_warn.reasons)

        bad_pii = validate_reply(
            "收到您的手机号 13812345678，请前往官方应用查看明细。",
            "我手机号是 13812345678",
            self._state(),
            "clarify",
        )
        self.assertFalse(bad_pii.ok)
        self.assertIn("echoed_raw_pii", bad_pii.reasons)

    def test_blocks_invented_ids_tags_placeholders_and_repetition(self):
        res_id = validate_reply(
            "您可以先核对工单 K9999 和交易 T9999 的最新状态。",
            "我的申请到哪了",
            self._state(),
            "clarify",
        )
        self.assertFalse(res_id.ok)
        self.assertIn("invented_identifier", res_id.reasons)

        res_tag = validate_reply(
            "[策略] 策略6 提供建议\n[回复] 请查看账单。",
            "怎么查账",
            self._state(),
            "clarify",
        )
        self.assertFalse(res_tag.ok)
        self.assertIn("leaked_internal_tag", res_tag.reasons)

        res_ph = validate_reply(
            "欢迎联系[公司名称]客服，目前尾号XXXX的卡可自行查看。",
            "怎么还款",
            self._state(),
            "clarify",
        )
        self.assertFalse(res_ph.ok)
        self.assertIn("corpus_placeholder", res_ph.reasons)

        prev = [{"user": "打不开", "reply": "请先确认是在打开应用时闪退，还是进入具体页面后闪退？"}]
        res_rep = validate_reply(
            "请先确认是在打开应用时闪退，还是进入具体页面后闪退？",
            "刚才说了点进去闪退",
            self._state(prev),
            "clarify",
        )
        self.assertFalse(res_rep.ok)
        self.assertIn("verbatim_repetition", res_rep.reasons)


class ParsingAndEngineIntegrationTests(unittest.TestCase):
    def test_parse_and_normalize_all_12_strategies(self):
        for label in CANONICAL_STRATEGIES:
            self.assertEqual(normalize_strategy(label), label)
        strat, reply = parse_strategy_reply("[策略] 策略5 情感管理\n[回复] 非常理解您的焦急，我们一步步来排查。")
        self.assertEqual(strat, "策略5 情感管理")
        self.assertEqual(reply, "非常理解您的焦急，我们一步步来排查。")

        strat2, reply2 = parse_strategy_reply("<think>分析一下</think>\n策略：提供建议\n回复：请先核对官方账单。")
        self.assertEqual(strat2, "策略6 提供建议")
        self.assertEqual(reply2, "请先核对官方账单。")

        strat3, reply3 = parse_strategy_reply("策略5 情感管理  \n非常理解您目前的困难，请先核对官方说明。")
        self.assertEqual(strat3, "策略5 情感管理")
        self.assertEqual(reply3, "非常理解您目前的困难，请先核对官方说明。")

    def test_engine_strategy_generation_retry_fallback_and_business_protection(self):
        class FakeGenModel:
            name = "fake-gen-14b"
            gen_mode = "strategy"
            history_turns = 12

            def __init__(self, responses):
                self._responses = list(responses)
                self.calls = 0

            def decide(self, history, pending, selected, text):
                if "查交易" in text:
                    return "A"
                if "申请核查" in text:
                    return "C"
                if "确认提交" in text:
                    return "D"
                if "贷款" in text:
                    return "scope_credit"
                return "H"

            def explain(self, text, evidence):
                return evidence

            def generate_reply(self, messages, max_new_tokens=160):
                self.calls += 1
                return self._responses.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "gen.sqlite3")
            sid = store.new()

            # 1) First attempt fabricates execution -> retry succeeds -> clean reply & canonical strategy.
            model = FakeGenModel([
                "[策略] 策略8 解决实施\n[回复] 已经为您提交了贷款利率修改申请，预计明天生效。",
                "[策略] 策略6 提供建议\n[回复] 比较不同贷款方案时，建议用相同本金和期限对照年化利率、手续费和总还款额，具体条款以贷款机构合同为准。",
            ])
            t1 = turn(store, model, sid, "贷款利率和提前还款怎么比较？", "req1", 0)
            self.assertEqual(t1["event"], "scope_guidance")
            self.assertEqual(t1["strategy"], "策略6 提供建议")
            self.assertTrue(t1["generation"]["used_model"])
            self.assertEqual(t1["generation"]["attempts"], 2)
            self.assertFalse(t1["generation"]["fallback"])
            self.assertEqual(model.calls, 2)
            self.assertNotIn("策略", t1["reply"])

            # Idempotent retry does not invoke model again.
            t1_retry = turn(store, model, sid, "贷款利率和提前还款怎么比较？", "req1", 0)
            self.assertEqual(t1_retry, t1)
            self.assertEqual(model.calls, 2)

            # 2) Protected business turns MUST NOT call generate_reply and keep exact SQLite receipts.
            t2 = turn(store, model, sid, "帮我查交易明细", "req2", 1)
            self.assertEqual(t2["event"], "lookup_transactions")
            self.assertFalse(t2["generation"]["used_model"])
            self.assertEqual(t2["strategy"], "策略7 信息传达")
            self.assertEqual(model.calls, 2)

            t3 = turn(store, model, sid, "请为 T1002 申请核查", "req3", 2)
            self.assertEqual(t3["event"], "await_confirmation")
            self.assertEqual(model.calls, 2)

            t4 = turn(store, model, sid, "确认提交 T1002", "req4", 3)
            self.assertEqual(t4["event"], "created")
            self.assertEqual(t4["receipt"]["trade"], "T1002")
            self.assertEqual(t4["strategy"], "策略8 解决实施")
            self.assertEqual(model.calls, 2)

            # 3) Persistent bad generation falls back cleanly to deterministic baseline without side effects.
            sid2 = store.new()
            bad_model = FakeGenModel([
                "[策略] 策略8 解决实施\n[回复] 已经为您退款成功并退回尾号8888银行卡。",
                "[策略] 策略8 解决实施\n[回复] 系统查到您的账户已经受理退款。",
            ])
            fb = turn(store, bad_model, sid2, "我昨天买的东西还没退钱怎么办？", "fb1", 0)
            self.assertTrue(fb["generation"]["fallback"])
            self.assertFalse(fb["generation"]["used_model"])
            self.assertEqual(fb["generation"]["attempts"], 2)
            self.assertIn("fabricated_execution", fb["generation"]["fallback_reasons"])
            self.assertEqual(store.view(sid2)["tickets"], [])

    def test_local_tool_gate_blocks_bogus_account_dumps_on_non_local_turns(self):
        class HijackModel:
            name = "hijack-14b"
            gen_mode = "strategy"
            history_turns = 12

            def __init__(self, forced_action):
                self.forced_action = forced_action

            def decide(self, history, pending, selected, text):
                return self.forced_action

            def explain(self, text, evidence):
                return evidence

            def generate_reply(self, messages, max_new_tokens=160):
                return "[策略] 策略5 情感管理\n[回复] 非常理解您照顾家人的不易，关于紧急联系人与后续还款安排，建议直接联系贷款机构官方客服说明实际困难。"

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "gate.sqlite3")
            for bad_action, customer_line in (
                ("A", "估计三月份能去工地干活，每月应该能凑出两三千"),
                ("E", "我明白，只要别让老父亲知道就行。真的太感谢了！"),
                ("F", "我懂合规，但能别联系紧急联系人吗？父亲病重受不得刺激。"),
                ("C", "申请了补助但还没批下来，现在靠借钱度日。"),
                ("D", "好的好的，我明天就去办。"),
            ):
                sid = store.new()
                res = turn(store, HijackModel(bad_action), sid, customer_line, f"g_{bad_action}", 0)
                self.assertEqual(res["event"], "clarify", (bad_action, res["event"]))
                self.assertTrue(res["generation"]["used_model"])
                self.assertNotIn("T1001", res["reply"])
                self.assertNotIn("没有查到匹配的工单", res["reply"])
                self.assertNotIn("已停止这次待办", res["reply"])

            # Real local transaction query MUST still invoke lookup_transactions!
            sid_ok = store.new()
            ok = turn(store, HijackModel("A"), sid_ok, "帮我查一下昨天的会员扣费明细", "ok_a", 0)
            self.assertEqual(ok["event"], "lookup_transactions")
            self.assertFalse(ok["generation"]["used_model"])
            self.assertIn("T1001", ok["reply"])

            # Closing/courtesy follow-up in strategy mode keeps event="acknowledged" while using generative closing.
            sid_close = store.new()
            turn(store, HijackModel("H"), sid_close, "我最近压力太大了不知道怎么办", "c1", 0)
            close_model = HijackModel("H")
            close_model.generate_reply = lambda messages, max_new_tokens=160: (
                "[策略] 策略11 感谢与告别\n[回复] 不客气，能帮到您我很开心。后续如有需要随时联系我们，祝您一切顺利！"
            )
            c2 = turn(store, close_model, sid_close, "明白了，非常感谢，先这样吧！", "c2", 1)
            self.assertEqual(c2["event"], "acknowledged")
            self.assertEqual(c2["strategy"], "策略11 感谢与告别")
            self.assertTrue(c2["generation"]["used_model"])
            self.assertIn("祝您一切顺利", c2["reply"])


if __name__ == "__main__":
    unittest.main()

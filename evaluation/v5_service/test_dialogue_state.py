"""Small, offline, authored examples. No labels or replies from the benchmark."""
import copy
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finserve.dialogue_state import derive_context
from finserve.response_writer import resolve_reply


def prior(user, reply="", event="clarify", receipt=None):
    return dict(user=user, reply=reply, event=event, receipt=receipt or {})


class DialogueTests(unittest.TestCase):
    def step(self, text, history=(), **kwargs):
        state = dict(history=list(history), pending=None, selected=None)
        state.update(kwargs)
        result = prior(text, "原始业务答复")
        before = copy.deepcopy((state, result))
        ctx = derive_context(text, state)
        reply, audit = resolve_reply(text, state, result, context=ctx)
        self.assertEqual((reply, audit), resolve_reply(text, state, result))
        self.assertEqual((state, result), before)
        self.assertEqual(ctx.as_record(), json.loads(json.dumps(ctx.as_record())))
        self.assertEqual(set(audit), {"source", "strategy", "move", "detail"})
        return ctx, reply, audit["detail"]

    def test_upload_progress_in_own_history(self):
        history = []
        for line, expected in (
            ("转账页面添加照片一直失败", "upload_step"),
            ("用的是火狐浏览器，急着还款", "browser_check"),
            ("点了没动静，没提示", "check_picker"),
            ("照片是JPG，大小只有90KB", "file_checked"),
            ("隐私窗口我试了，也不行。有没有其他交件渠道", "alternate_channel"),
        ):
            ctx, reply, detail = self.step(line, history)
            self.assertEqual(detail, expected)
            self.assertEqual(ctx.topic, "upload")
            self.assertNotIn("收款方", reply)
            history.append(prior(line, reply))
        self.assertTrue(ctx.has("tried_private"))
        self.assertNotIn("http", reply)

    def test_switch_and_attempt_counterexamples(self):
        old = [prior("还款页面无法上传附件，试过隐私模式")]
        ctx, reply, detail = self.step("钱转出了，对方没收到", old)
        self.assertTrue(ctx.switched)
        self.assertFalse(ctx.has("tried_private"))
        self.assertEqual(detail, "transfer_proof")
        self.assertNotIn("上传", reply)
        for line in ("还没试过隐私窗口", "如果试过无痕还是不行呢？"):
            ctx, _, _ = self.step(line, [prior("上传报错")])
            self.assertFalse(ctx.has("tried_private"))
        ctx, _, _ = self.step("另外，怎么改信用卡账单地址？", old)
        self.assertEqual(ctx.facts, ())

    def test_recipient_not_paid_and_already_changed_browser(self):
        message = "付款后对方没收到钱"
        ctx, _, detail = self.step(message)
        self.assertEqual((ctx.topic, detail), ("transfer", "payer_status"))
        old = [prior(message, "请看付款端的状态。", "scope_guidance", {"policy": "banking"})]
        ctx, _, detail = self.step("付款这边显示成功了，对方还是没收到。", old)
        self.assertEqual(detail, "transfer_proof")
        ctx, _, detail = self.step("我这边显示成功了", old)
        self.assertEqual(detail, "transfer_proof")
        self.assertEqual({f.key: f.turn for f in ctx.facts}, {"payer_done": 2, "missing_credit": 1})
        old = [prior("点附件上传一点反应都没有")]
        ctx, _, detail = self.step("浏览器也换过了，还是一样。", old)
        self.assertTrue(ctx.has("tried_browser"))
        self.assertEqual(detail, "report_upload")
        for line in ("我还没换过浏览器", "浏览器是火狐", "如果换了浏览器呢？"):
            ctx, _, _ = self.step(line, old)
            self.assertFalse(ctx.has("tried_browser"))

    def test_specific_correction_preserves_unrelated_observations(self):
        history = [prior(line) for line in ("昨天扣了两次会员费", "都是29.9元", "我只想核查第二笔")]
        ctx, _, _ = self.step("我说错了，是前天", history)
        self.assertTrue(ctx.corrected)
        self.assertEqual({f.key: (f.turn, f.value) for f in ctx.facts},
                         {"count": (1, 2), "date": (4, "two_days_ago"), "amount_cents": (2, 2990), "target": (3, 2)})
        self.assertTrue(all(f.source == "customer" for f in ctx.facts))
        self.assertFalse(ctx.selected)
        with self.assertRaises(FrozenInstanceError):
            ctx.topic = "other"

    def test_renewal_changes_and_answer_order(self):
        user = "我的会员费想核对一下"
        history = [prior(user, "您要核对已扣的，还是取消下次的？")]
        self.assertEqual(self.step("后者", history)[2], "billing_channel")
        self.assertEqual(self.step("后者", [prior(user, "想取消下次的还是核对已扣的？")])[2], "review_charge")
        history.append(prior("昨天那笔不用动，只管以后"))
        ctx, reply, detail = self.step("不对，只核对昨天，不取消续费", history)
        self.assertFalse(ctx.has("future"))
        self.assertEqual(detail, "review_charge")
        self.assertIn("已扣", reply)

    def test_no_action_or_secret_inheritance(self):
        for event in ("await_confirmation", "offer_handoff", "tool_failed", "need_transaction"):
            ctx, reply, _ = self.step("上传失败", [prior("订阅", event=event)])
            self.assertTrue(ctx.blocked)
            self.assertEqual(reply, "原始业务答复")
        for key in ("pending", "selected"):
            ctx, reply, _ = self.step("上传失败", **{key:"T1850"})
            self.assertEqual(reply, "原始业务答复")
            self.assertNotIn("T1850", str(ctx.as_record()))
        ctx, reply, _ = self.step("上传截图时没反应，电话13800138000，密码abcd6789")
        for secret in ("13800138000", "abcd6789"):
            self.assertNotIn(secret, str(ctx.as_record()) + reply)

    def test_receipt_never_converted_to_customer_claim(self):
        old = [prior("上传附件"), prior("查流水", event="lookup_transactions",
                                         receipt={"transactions": [{"id": "T6333"}]})]
        ctx, _, _ = self.step("点了没反应", old)
        self.assertFalse(ctx.topic)
        self.assertEqual(ctx.completed_actions[0].source, "receipt")
        self.assertNotIn("T6333", str(ctx.as_record()))
        ctx, _, _ = self.step("商家显示退款成功，原卡没到账")
        self.assertEqual(ctx.completed_actions, ())
        self.assertTrue(all(f.source == "customer" for f in ctx.facts))

    def test_file_stage_without_upload_word(self):
        line = "选完扫描件能看到缩略图，但点击提交没响应"
        ctx, _, detail = self.step(line)
        self.assertEqual(detail, "preview_submitted")
        ctx, reply, detail = self.step("切换到热点还是一样", [prior(line)])
        self.assertTrue(ctx.has("tried_network"))
        self.assertEqual(detail, "submit_after_attempt")
        self.assertIn("重复提交", reply)
        ctx, _, _ = self.step("选完文件看不到预览，还没点提交")
        self.assertFalse(ctx.has("preview"))
        self.assertFalse(ctx.has("submit"))
        ctx, _, _ = self.step("如果切换到热点呢", [prior(line)])
        self.assertFalse(ctx.has("tried_network"))

    def test_crash_location_and_real_attempts(self):
        line = "进入账单详情就闪退，首页正常"
        ctx, _, detail = self.step(line)
        self.assertEqual(detail, "crash_scope")
        ctx, _, detail = self.step("重启过了，也更新了，其余功能都正常", [prior(line)])
        self.assertTrue(ctx.has("current_version"))
        self.assertTrue(ctx.has("restart"))
        self.assertEqual(detail, "crash_isolated")
        ctx, _, _ = self.step("没重启过，也没有升级过", [prior(line)])
        self.assertFalse(ctx.has("restart"))
        self.assertFalse(ctx.has("current_version"))
        ctx, _, _ = self.step("一打开应用就闪退")
        self.assertFalse(ctx.has("triggered"))

    def test_subscription_channel_inherits_only_advisory_context(self):
        old = [prior("会员下个月不想再自动扣钱", event="policy", receipt={"policy": "membership"})]
        ctx, reply, _ = self.step("通过 Google Play 订的，还剩几天能用？", old)
        self.assertEqual(ctx.value("channel"), "play_store")
        self.assertIn("有效期", reply)
        self.assertNotIn("一定", reply)
        for line in ("不是在App Store订的", "如果通过应用商店开通呢？"):
            self.assertFalse(self.step(line, old)[0].has("channel"))
        self.assertEqual(self.step("自动划款没成功，余额已经补足", old)[0].topic, "autopay")

    def test_mail_checks_are_not_repeated(self):
        old = [prior("请把合同发到我的邮箱")]
        ctx, reply, _ = self.step("我已经翻过收件箱和垃圾邮件，都没找到", old)
        self.assertIn("自行下载", reply)
        self.assertIn("不能代发", reply)
        self.assertNotIn("再查邮箱", reply)

    def test_stall_changes_the_question(self):
        history = []
        for line in ("我没搞懂", "不清楚", "我也不知道"):
            ctx, reply, detail = self.step(line, history)
            history.append(prior(line, reply))
        self.assertTrue(ctx.stalled)
        self.assertEqual(detail, "clarify_options")
        self.assertNotIn("希望最后", reply)


if __name__ == "__main__":
    unittest.main()

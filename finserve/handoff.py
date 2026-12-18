"""Construct the limited context that is shared with the receiving agent."""
import re

from .protocol import TRADE_ID
from .scope import EXTERNAL_SERVICE


TOPIC_SWITCH = re.compile(r"换(?:个|一个|件|一件)(?:问题|事情|事|话题)|另外(?:一件事|一个问题)|另一个问题")
EXTERNAL_TOPIC = re.compile(r"理财|房贷|还款|授信|保单|积分|优惠券")
LOCAL_SUBJECT = re.compile(r"(?:本平台|你们平台|本账户|这笔|该笔).{0,6}(?:扣款|扣费|工单|核查)|会员(?:费|扣款|扣费)")
SENSITIVE_FIELD = re.compile(
    r"密码|口令|验证码|校验码|动态码|支付密钥|卡密|身份证号|银行卡号|手机号|"
    r"\b(?:password|passcode|pin|otp|cvv2?|cvc2?)\b", re.I
)


def shareable(text):
    # A credential may precede its label or continue after punctuation. Withhold the
    # entire free-text message in that case; structured business receipts stay useful.
    return "（涉及敏感字段，原文已隐去）" if SENSITIVE_FIELD.search(text) else text


def switches_business(text):
    parts = TOPIC_SWITCH.split(text)
    subject = parts[-1]
    if TRADE_ID.search(subject) or LOCAL_SUBJECT.search(subject):
        return False
    return len(parts) > 1 or bool(EXTERNAL_SERVICE.search(subject) or EXTERNAL_TOPIC.search(subject))


def build_summary(history, text, selected):
    relevant = []
    if switches_business(text):
        selected = None
    else:
        for item in history[-3:]:
            if item["event"] == "scope_guidance" or switches_business(item["user"]):
                relevant.clear()
                # Scope guidance identifies an outside request. A later business
                # action can establish a new, valid selected transaction.
                if item["event"] == "scope_guidance":
                    relevant.append(item)
                continue
            if item["event"] in ("offer_handoff", "handoff"):
                continue
            relevant.append(item)

    # A consent prompt in older sessions cleared the current selection. Recover it
    # only from the most recent relevant turn when the user just accepted that offer.
    if (not selected and history and history[-1]["event"] == "offer_handoff"
            and relevant and not TRADE_ID.search(text)):
        selected = relevant[-1].get("selected")

    findings = []
    for item in relevant:
        if selected and item.get("selected") not in (None, selected):
            continue
        # A multi-row reply may describe other transactions. Reconstruct its
        # selected row from the actual receipt before sharing with the agent.
        if selected and item["event"] == "lookup_transactions":
            rows = item["receipt"].get("transactions", [])
            if len(rows) == 1 and rows[0]["id"] == selected:
                findings.append(shareable(item["reply"]))
                continue
            for row in rows:
                if row["id"] == selected:
                    findings.append(f"已查交易 {selected} · {row['at']} · {row['label']} · {row['cents']/100:.2f} 元")
            continue
        if selected and item["event"] == "lookup_tickets":
            for row in item["receipt"].get("tickets", []):
                if row["trade"] == selected:
                    findings.append(f"已查工单 {row['id']} · {selected} · {row['status']}")
            continue
        if item["event"] == "scope_guidance":
            if not selected:
                subject = item["receipt"].get("subject", "其他业务")
                findings.append(f"此前咨询{subject}。客户原话为“{shareable(item['user'])}”")
        else:
            findings.append(shareable(item["reply"]))
    return {
        "用户诉求": shareable(text),
        "涉及交易": selected,
        "已查情况": findings,
        "待办": "请人工核对用户诉求及已有记录，联系用户跟进。",
    }

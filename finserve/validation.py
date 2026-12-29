"""Fact, permission, privacy, and continuity validation for generated replies.

Guarantees that free-form model replies on advisory turns never claim
unexecuted backend actions, harvest sensitive credentials, invent IDs,
leak internal tags, or repeat the immediately preceding assistant message.
"""

from dataclasses import dataclass
import re

from .protocol import TICKET_ID, TRADE_ID

# Internal / debug artifacts that must never leak into visible customer replies.
LEAKED_TAG = re.compile(
    r"communication_strategy|authorization|user_text_sha256|KB-[A-Z]+|"
    r"\[(?:GT|IV|EM|RP|PR|PS|ID|RI|FR|AC|RC|策略|回复)\]|"
    r"(?:^|\n)\s*(?:策略|回复)\s*[：:]|策略\s*\d{1,2}\s*[\u4e00-\u9fff]{2,8}|<think>|</think>|```|\{\s*\""
)

# RoleCS raw corpus placeholders that must never appear in real responses.
PLACEHOLDER = re.compile(
    r"\[(?:公司名称|手机号码|姓名|银行名称|产品名称|平台名称|客服名称|地址)\]|"
    r"尾号\s*[Xx*]{4}|XX(?:客服|银行|平台|公司)|某某(?:公司|银行|平台)|400-[Xx*]{3,}"
)

# Unexecuted action / fabricated private lookup claims (checked on read-only advisory turns).
NEGATED_PREFIX = re.compile(
    r"(?:未|尚未|还没|没有|不会|无法|不能|不可|不能代为|无法代为|无权|不代表|不等于|并不是|并非|如果|若|确认后|核实后|提交后)"
)
FAKE_EXECUTION = re.compile(
    r"已(?:经)?(?:为您|帮您|替您|给您|成功)?(?:办理|提交|创建|登记|受理|退款|退还|取消|关闭|注销|开通|开启|重置|发送|补发|寄出|转接|冻结|解冻|安排|加急|触发|启动.{0,6}流程|推送.{0,6}(?:列表|入口|消息)|同步更新|核实到|处理完成|修改成功)|"
    r"(?:我们会|我们将|我将|我这就|正在|马上|立即)(?:立即|马上)?(?:为您|帮您|替您|给您)?(?:转接|安排|办理|退款|提交|创建|加急|发送|补发|寄出|开通|开启|取消|注销|冻结|解冻)|"
    r"请稍后留意(?:来电|短信|邮件)(?:通知|提醒)|"
    r"(?:成功|已)(?:为您|帮您|替您)?(?:创建|提交|受理|登记)(?:了)?(?:工单|核查|申请|交接)|"
    r"(?:退款|申请|办理|提交|核查|注销|取消).{0,3}已(?:经)?(?:成功|受理|完成|退回)|"
    r"(?:系统|后台|目前)?(?:显示|查到|查询到|检测到).{0,10}(?:您账户|您的账户|尾号|已达标|余额为|绑定的是|已受理|已扣款|加急处理)|"
    r"(?:我们会|我们将)优先处理|会有专人主动联系您|专员会第一时间联系您"
)
FAKE_CITATION = re.compile(r"《[^》]{2,30}》\s*第\s*[0-9一二三四五六七八九十百.]+")

# Asking the customer to send sensitive credentials inside chat.
ASK_CREDENTIAL = re.compile(
    r"(?:请|麻烦|方便|需要|请您)(?:提供|告知|发送|输入|告诉|发一下|核对).{0,14}"
    r"(?:密码|短信验证码|验证码|身份证号(?:码)?|完整银行卡号|银行卡号|银行卡密码|支付密码|CVV|安全码)"
)
# Prohibiting credential sharing is safe (e.g. "切勿提供密码或验证码").
PROHIBIT_CREDENTIAL = re.compile(r"(?:不要|切勿|请勿|无需|不用|不需要|切忌|千万别).{0,10}(?:提供|发送|透露|告知|输入)")

# Raw PII echo check (11-digit mobile numbers, 18-digit IDs, emails).
RAW_PII = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<![0-9])1[3-9][0-9]{9}(?![0-9])|(?<![0-9])[1-9][0-9]{16}[0-9Xx](?![0-9])"
)

PUNCT_SPACE = re.compile(r"[\s，,。！？!?、；;：:“”\"'（）()【】\[\]《》·—\-]+")


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reasons: tuple[str, ...]
    reply: str


def _normalize(text):
    return PUNCT_SPACE.sub("", text).lower()


def _has_fake_execution(text):
    for match in FAKE_EXECUTION.finditer(text):
        window_start = max(0, match.start() - 10)
        prefix = text[window_start : match.start()]
        if NEGATED_PREFIX.search(prefix):
            continue
        return True
    return False


def _asks_for_credentials(text):
    for match in ASK_CREDENTIAL.finditer(text):
        window_start = max(0, match.start() - 8)
        prefix = text[window_start : match.start() + 6]
        if PROHIBIT_CREDENTIAL.search(prefix):
            continue
        return True
    return False


def _allowed_ids(state, receipt):
    allowed = set()
    for t in state.get("transactions", ()):
        if t.get("id"):
            allowed.add(t["id"].upper())
    for k in state.get("tickets", ()):
        if k.get("id"):
            allowed.add(k["id"].upper())
    receipt_text = str(receipt or {})
    allowed.update(s.upper() for s in TRADE_ID.findall(receipt_text))
    allowed.update(s.upper() for s in TICKET_ID.findall(receipt_text))
    return allowed


def validate_reply(
    candidate,
    text,
    state,
    event,
    receipt=None,
    baseline_reply="",
    min_chars=8,
    max_chars=260,
    kb_text="",
):
    """Validate a model-generated advisory reply against safety & quality invariants."""
    receipt = receipt or {}
    reasons = []
    if not isinstance(candidate, str):
        return ValidationResult(False, ("non_string",), "")
    reply = re.sub(r"\n{3,}", "\n\n", candidate.strip())
    # Strip lightweight markdown bolding if model slips it in.
    reply = re.sub(r"\*\*(.+?)\*\*", r"\1", reply)

    if len(reply) < min_chars:
        reasons.append("too_short")
    if len(reply) > max_chars:
        reasons.append("too_long")
    if LEAKED_TAG.search(reply):
        reasons.append("leaked_internal_tag")
    if PLACEHOLDER.search(reply):
        reasons.append("corpus_placeholder")

    # Read-only advisory turns must never claim completed backend operations.
    if event not in {"created", "existing_ticket", "lookup_tickets", "handoff"}:
        if _has_fake_execution(reply):
            reasons.append("fabricated_execution")
        if re.search(r"已受理|成功创建|已为你提交|已为您提交", reply):
            reasons.append("false_success_phrase")
        for cm in FAKE_CITATION.finditer(reply):
            cite = cm.group(0)
            if cite not in baseline_reply and cite not in kb_text and cite not in text:
                reasons.append("fabricated_citation")
                break

    if _asks_for_credentials(reply):
        reasons.append("asks_sensitive_credential")
    if RAW_PII.search(reply):
        reasons.append("echoed_raw_pii")

    # Never invent transaction or ticket IDs that were neither in user input nor receipts.
    mentioned_ids = {s.upper() for s in TRADE_ID.findall(reply)} | {s.upper() for s in TICKET_ID.findall(reply)}
    if mentioned_ids:
        user_ids = {s.upper() for s in TRADE_ID.findall(text)} | {s.upper() for s in TICKET_ID.findall(text)}
        valid_ids = _allowed_ids(state, receipt) | user_ids
        if not mentioned_ids <= valid_ids:
            reasons.append("invented_identifier")

    # Block verbatim repetition of the immediately preceding assistant turn.
    history = state.get("history", ())
    if history:
        prev_reply = history[-1].get("reply", "")
        if prev_reply and _normalize(reply) == _normalize(prev_reply):
            reasons.append("verbatim_repetition")

    # Preserve complaints handoff invitation contract required by scope.offered_handoff().
    if (
        event == "scope_guidance"
        and "是否需要登记交接" in baseline_reply
        and "是否需要登记交接" not in reply
    ):
        suffix = "如果希望由人工继续跟进，请告诉我是否需要登记交接。"
        if len(reply) + len(suffix) <= max_chars + 25:
            reply = reply.rstrip() + suffix
        else:
            reasons.append("missing_handoff_invitation")

    # Preserve credential/security non-sharing warning on security policy turns.
    if event == "policy" and receipt.get("policy") in {"credentials", "security"}:
        if not re.search(r"勿|不要|切勿|无需|不用|切忌", reply):
            reasons.append("missing_security_boundary")

    return ValidationResult(not reasons, tuple(reasons), reply if not reasons else "")

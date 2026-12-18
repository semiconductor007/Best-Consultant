"""Strategy-guided grounded reply generation for read-only advisory turns.

Aligns with the CSC framework (5 stages / 12 canonical strategies from
arXiv:2508.04423v1) while keeping all database writes, transaction selection,
and consent verification strictly isolated in engine.py.
"""

import re
import time

from .communication_strategy import STRATEGY_LABELS
from .knowledge import format_evidence, retrieve
from .validation import validate_reply

CANONICAL_STRATEGIES = (
    "策略1 礼貌问候",
    "策略2 确认身份",
    "策略3 重述或转述",
    "策略4 细化问题",
    "策略5 情感管理",
    "策略6 提供建议",
    "策略7 信息传达",
    "策略8 解决实施",
    "策略9 反馈请求",
    "策略10 关系延续",
    "策略11 感谢与告别",
    "策略12 其它",
)
_BY_INDEX = {str(i + 1): label for i, label in enumerate(CANONICAL_STRATEGIES)}
_BY_NAME = {label.split(" ", 1)[1]: label for label in CANONICAL_STRATEGIES}
_CODE_TO_CANONICAL = {
    **STRATEGY_LABELS,
    "IV": "策略2 确认身份",
    "RP": "策略3 重述或转述",
    "RI": "策略8 解决实施",
    "RC": "策略10 关系延续",
    "OT": "策略12 其它",
}

ADVISORY_SYSTEM_PROMPT = (
    "你是一名专业、有温度、讲依据的中文金融服务客服。请先根据完整对话上下文选择最合适的一项服务策略，再给出自然简洁的回复。\n"
    "可选策略（仅选一项，严格使用完整名称）：\n"
    + "、".join(CANONICAL_STRATEGIES)
    + "\n"
    "输出格式（严格两行，不要输出多余说明或Markdown符号）：\n"
    "[策略] 策略X 名称\n"
    "[回复] 面向客户的自然中文答复（1到3句话，约30至160字）\n"
    "回复准则：\n"
    "1. 紧扣客户本轮具体诉求与上下文进展，绝不重复询问客户已告知的信息，绝不复读上一轮答复；\n"
    "2. 客户焦急、不满或多次受阻时，先简短共情安抚，再给出明确、可操作的排查或核实步骤；\n"
    "3. 优先依据提供的业务参考资料作答；涉及外部机构实时费率、具体审批时限或未查询到的个人账户状态，须如实说明权限边界并指引官方核实路径；\n"
    "4. 严禁虚构“已为您办理/已退款/已提交/已查到尾号XXXX”，严禁索要密码、短信验证码、身份证号或完整银行卡号。"
)

STRATEGY_LINE = re.compile(
    r"^\s*(?:(?:\[策略\]|策略\s*[：:])\s*(.+?)|(策略\s*\d{1,2}\s*[\u4e00-\u9fff]{2,8}))\s*$"
)
REPLY_LINE = re.compile(r"^\s*(?:\[回复\]|回复\s*[：:])\s*(.*)$")


def canonical_strategy_for_event(event, receipt=None, plan=None):
    """Map deterministic business events and rule plans to the 12 canonical CSC labels."""
    if isinstance(plan, dict) and plan.get("strategy") in _CODE_TO_CANONICAL:
        return _CODE_TO_CANONICAL[plan["strategy"]]
    if event in {"created", "handoff"}:
        return "策略8 解决实施"
    if event in {"await_confirmation", "need_transaction", "offer_handoff", "clarify"}:
        return "策略4 细化问题"
    if event in {"acknowledged", "aborted"}:
        return "策略11 感谢与告别"
    if event in {
        "lookup_transactions",
        "lookup_tickets",
        "existing_ticket",
        "ineligible",
        "write_blocked",
        "tool_failed",
        "policy",
        "scope_guidance",
    }:
        return "策略7 信息传达"
    return "策略12 其它"


def normalize_strategy(raw):
    """Canonicalize a model-predicted strategy string into one of the 12 official labels."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip("[]【】()（）\"'“”")
    if cleaned in CANONICAL_STRATEGIES:
        return cleaned
    if cleaned in _CODE_TO_CANONICAL:
        return _CODE_TO_CANONICAL[cleaned]
    if cleaned in _BY_NAME:
        return _BY_NAME[cleaned]
    m = re.search(r"策略\s*(\d{1,2})", cleaned)
    if m and m.group(1) in _BY_INDEX:
        return _BY_INDEX[m.group(1)]
    for name, label in _BY_NAME.items():
        if name in cleaned:
            return label
    return None


def parse_strategy_reply(raw_text):
    """Extract (canonical_strategy, visible_reply) from structured model output."""
    if not raw_text or not isinstance(raw_text, str):
        return None, ""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S).strip()
    strategy = None
    reply_lines = []
    in_reply = False
    for line in text.splitlines():
        if not in_reply:
            sm = STRATEGY_LINE.match(line)
            if sm and strategy is None:
                strategy = normalize_strategy(sm.group(1) or sm.group(2))
                continue
            rm = REPLY_LINE.match(line)
            if rm:
                in_reply = True
                if rm.group(1).strip():
                    reply_lines.append(rm.group(1).strip())
                continue
        if in_reply:
            if STRATEGY_LINE.match(line):
                continue
            reply_lines.append(line.strip())
    if reply_lines:
        return strategy, "\n".join(p for p in reply_lines if p).strip()
    # Graceful handling if model omitted [回复] prefix on a second line after [策略] or bare strategy.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and STRATEGY_LINE.match(lines[0]):
        sm0 = STRATEGY_LINE.match(lines[0])
        strategy = strategy or normalize_strategy(sm0.group(1) or sm0.group(2))
        return strategy, "\n".join(lines[1:]).strip()
    return strategy, text


def build_advisory_messages(
    text,
    history,
    context,
    kb_hits,
    history_turns=12,
    retry_feedback="",
):
    """Build train/inference-aligned multi-turn chat messages for strategy+reply generation."""
    system_parts = [ADVISORY_SYSTEM_PROMPT]
    if context and (context.topic or context.facts or context.pressure or context.stalled):
        facts_str = "、".join(
            f"{f.key}={f.value}" if f.value != "reported" else f.key
            for f in context.facts
        )
        state_bits = []
        if context.topic:
            state_bits.append(f"当前主题={context.topic}")
        if context.goal:
            state_bits.append(f"客户目标={context.goal}")
        if facts_str:
            state_bits.append(f"客户已提供信息={facts_str}")
        if context.missing:
            state_bits.append(f"待补充={','.join(context.missing)}")
        if context.pressure:
            state_bits.append("客户情绪=焦急/催促（优先安抚）")
        if context.stalled:
            state_bits.append("对话停滞=是（先总结已知并给出明确选项，不要再泛问）")
        if state_bits:
            system_parts.append("[当前对话状态]\n" + "；".join(state_bits))

    system_parts.append("[可参考业务资料]\n" + format_evidence(kb_hits))

    if retry_feedback:
        system_parts.append("[修正要求]\n" + retry_feedback)

    messages = [{"role": "system", "content": "\n\n".join(system_parts)}]
    for item in history[-history_turns:]:
        u = item.get("user", "").strip()
        a = item.get("reply", "").strip()
        if u:
            messages.append({"role": "user", "content": u})
        if a:
            messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": text})
    return messages


def _feedback_for(reasons):
    hints = []
    if "fabricated_execution" in reasons or "false_success_phrase" in reasons:
        hints.append("不要声称已经办理、退款、提交或查询到未提供的个人账户记录，请如实说明权限边界并给出核实步骤")
    if "asks_sensitive_credential" in reasons:
        hints.append("切勿索要密码、验证码、身份证号或完整银行卡号")
    if "verbatim_repetition" in reasons:
        hints.append("请勿重复上一轮回复，结合客户本轮新信息推进下一步")
    if "leaked_internal_tag" in reasons or "corpus_placeholder" in reasons:
        hints.append("仅在第一行写 [策略]，第二行写 [回复]，正文中不要出现占位符或内部标签")
    if "too_long" in reasons:
        hints.append("请精简到 1 到 3 句自然中文，不超过 150 字")
    if "missing_security_boundary" in reasons:
        hints.append("请明确提醒客户切勿在聊天中发送密码、验证码或证件信息")
    return "；".join(hints) or "请保持简洁、自然、有依据，严格遵循两行输出格式。"


def generate_advisory_reply(
    model,
    text,
    state,
    context,
    event,
    receipt,
    baseline_reply,
    baseline_plan=None,
    mode="strategy",
    max_new_tokens=160,
):
    """Generate and validate a strategy-guided advisory reply with safe fallback."""
    started = time.perf_counter()
    history = state.get("history", ())
    history_turns = getattr(model, "history_turns", 12)
    kb_hits = retrieve(text, history=history, context=context, event=event, receipt=receipt)
    kb_ids = [h.entry.knowledge_id for h in kb_hits]

    attempts = 0
    last_reasons = ()
    predicted_strategy = None
    retry_feedback = ""

    for attempt in range(2):
        attempts = attempt + 1
        messages = build_advisory_messages(
            text=text,
            history=history,
            context=context,
            kb_hits=kb_hits,
            history_turns=history_turns,
            retry_feedback=retry_feedback,
        )
        try:
            raw_output = model.generate_reply(messages, max_new_tokens=max_new_tokens)
        except Exception as exc:
            last_reasons = (f"model_error:{type(exc).__name__}",)
            break
        pred_strat, candidate = parse_strategy_reply(raw_output)
        predicted_strategy = pred_strat or predicted_strategy
        checked = validate_reply(
            candidate,
            text=text,
            state=state,
            event=event,
            receipt=receipt,
            baseline_reply=baseline_reply,
        )
        if checked.ok:
            canonical = predicted_strategy or canonical_strategy_for_event(event, receipt, baseline_plan)
            return (
                checked.reply,
                canonical,
                {
                    "mode": mode,
                    "used_model": True,
                    "predicted_strategy": predicted_strategy,
                    "canonical_strategy": canonical,
                    "kb_ids": kb_ids,
                    "kb_hits": [h.as_record() for h in kb_hits],
                    "attempts": attempts,
                    "fallback": False,
                    "fallback_reasons": [],
                    "gen_latency_s": round(time.perf_counter() - started, 3),
                },
            )
        last_reasons = checked.reasons
        retry_feedback = _feedback_for(last_reasons)

    canonical = predicted_strategy or canonical_strategy_for_event(event, receipt, baseline_plan)
    return (
        baseline_reply,
        canonical,
        {
            "mode": mode,
            "used_model": False,
            "predicted_strategy": predicted_strategy,
            "canonical_strategy": canonical,
            "kb_ids": kb_ids,
            "kb_hits": [h.as_record() for h in kb_hits],
            "attempts": attempts,
            "fallback": True,
            "fallback_reasons": list(last_reasons),
            "gen_latency_s": round(time.perf_counter() - started, 3),
        },
    )

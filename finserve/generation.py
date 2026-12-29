"""Strategy-guided grounded reply generation for read-only advisory turns.

Aligns with the CSC framework (5 stages / 12 canonical strategies from
arXiv:2508.04423v1) while keeping all database writes, transaction selection,
and consent verification strictly isolated in engine.py.
"""

import math
import os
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

V7_P0_LEN_NOTE = (
    "【长度与阶段要求】回复请控制在 1 到 2 句话、约 25 至 80 字，直奔重点，切勿啰嗦。"
    "CSC五阶段参考：连接(策略1/2)→识别(策略3/4)→探索(策略5/6/7)→解决(策略8)→维持(策略9/10/11/12)。"
    "若客户本轮只是简短确认（如“好的/明白了/行”）而未明确告别（如“再见/没有其他问题了”），"
    "请优先使用 策略9 反馈请求 或 策略10 关系延续，不要提前或重复说“再见”。"
)
EXPLICIT_GOODBYE = re.compile(r"再见|拜拜|回头见|就先?到这里|先这样吧?|没有?(?:别的|其他|其它|什么)?(?:问题|疑问|事)了|不用了谢谢|辛苦了再见")
# SFT-v2 RoleCS training strategy priors (from data-v2/manifest.json) for optional Menon Logit Adjustment.
ROLECS_SFT_PRIORS = {
    "策略1 礼貌问候": 0.025, "策略2 确认身份": 0.005, "策略3 重述或转述": 0.088,
    "策略4 细化问题": 0.119, "策略5 情感管理": 0.163, "策略6 提供建议": 0.190,
    "策略7 信息传达": 0.208, "策略8 解决实施": 0.034, "策略9 反馈请求": 0.037,
    "策略10 关系延续": 0.037, "策略11 感谢与告别": 0.071, "策略12 其它": 0.026,
}


_V8_BERT_CACHE = {}


def _v8_fuse_mode():
    return os.environ.get("FINSERVE_V8_FUSE_MODE", "").strip().lower()


def _get_v8_bert():
    ckpt = os.environ.get("FINSERVE_V8_BERT_CKPT", "").strip()
    if not ckpt:
        return None
    if ckpt not in _V8_BERT_CACHE:
        from .bert_strategy import BertStrategyClassifier
        _V8_BERT_CACHE[ckpt] = BertStrategyClassifier(ckpt, device="cpu")
    return _V8_BERT_CACHE[ckpt]


def _log_softmax_dict(scores, temp=1.0):
    t = max(float(temp), 1e-4)
    vals = {k: float(v) / t for k, v in scores.items()}
    m = max(vals.values())
    lse = m + math.log(sum(math.exp(v - m) for v in vals.values()))
    return {k: v - lse for k, v in vals.items()}


def fuse_strategy_v8(llm_scores, bert_scores, mode="full12", alpha=0.5, t_llm=1.0, t_bert=1.0):
    """Temperature-calibrated full-12 logit fusion (or top-3 rerank backup)."""
    lp_l = _log_softmax_dict(llm_scores, temp=t_llm)
    lp_b = _log_softmax_dict(bert_scores, temp=t_bert)
    a = min(max(float(alpha), 0.0), 1.0)
    fused = {k: (1.0 - a) * lp_l[k] + a * lp_b[k] for k in CANONICAL_STRATEGIES}
    if mode == "top3":
        top3_keys = [k for k, _ in sorted(llm_scores.items(), key=lambda kv: -kv[1])[:3]]
        chosen = max(top3_keys, key=lambda k: fused[k])
    else:
        chosen = max(fused, key=fused.get)
    return chosen, fused

def _p0_enabled():
    return os.environ.get("FINSERVE_V7_P0", "0") == "1"

def select_strategy_p0(raw_scores, text, history):
    """Apply optional Menon Logit Adjustment and anti-策略11 cascade penalty."""
    tau = float(os.environ.get("FINSERVE_LOGIT_ADJ_TAU", "0.0"))
    rep_pen = float(os.environ.get("FINSERVE_S11_REPEAT_PENALTY", "4.0"))
    early_pen = float(os.environ.get("FINSERVE_S11_EARLY_PENALTY", "1.5"))
    adjusted = dict(raw_scores)
    penalties = {}
    if tau != 0.0:
        for k in adjusted:
            pi = max(ROLECS_SFT_PRIORS.get(k, 0.01), 1e-4)
            adjusted[k] = adjusted[k] - tau * math.log(pi)
    s11 = "策略11 感谢与告别"
    if s11 in adjusted and not EXPLICIT_GOODBYE.search(text):
        prior_s11 = any(h.get("strategy") == s11 for h in history)
        if prior_s11 and rep_pen > 0:
            adjusted[s11] -= rep_pen
            penalties["s11_repeat"] = rep_pen
        elif not prior_s11 and early_pen > 0:
            adjusted[s11] -= early_pen
            penalties["s11_early"] = early_pen
    chosen = max(adjusted, key=adjusted.get)
    return chosen, adjusted, penalties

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

    if _p0_enabled():
        system_parts.append(V7_P0_LEN_NOTE)
        traj = [h.get("strategy", "") for h in history[-4:] if h.get("strategy")]
        if traj:
            system_parts.append("[近期策略轨迹]\n" + " -> ".join(traj))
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
    if "fabricated_citation" in reasons:
        hints.append("请勿编造未在参考资料中出现的具体协议名称或条款编号")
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
    kb_text = format_evidence(kb_hits)
    planner_audit = None
    forced_prefix = ""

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
        v8_mode = _v8_fuse_mode()
        if attempt == 0 and v8_mode in {"cache_only", "full12", "top3"} and mode == "strategy" and hasattr(model, "score_strategy_12"):
            try:
                llm_sc = model.score_strategy_12(messages, CANONICAL_STRATEGIES)
                bert_clf = _get_v8_bert()
                bert_sc = bert_clf.score_12(text, history) if bert_clf is not None else None
                llm_top = max(llm_sc, key=llm_sc.get)
                bert_top = max(bert_sc, key=bert_sc.get) if bert_sc else None
                planner_audit = {
                    "v8_mode": v8_mode,
                    "llm_top": llm_top,
                    "bert_top": bert_top,
                    "llm_scores": {k: round(float(v), 4) for k, v in llm_sc.items()},
                    **({"bert_scores": {k: round(float(v), 4) for k, v in bert_sc.items()}} if bert_sc else {}),
                }
                if v8_mode in {"full12", "top3"} and bert_sc is not None:
                    alpha = float(os.environ.get("FINSERVE_V8_FUSE_ALPHA", "0.5"))
                    t_llm = float(os.environ.get("FINSERVE_V8_T_LLM", "1.0"))
                    t_bert = float(os.environ.get("FINSERVE_V8_T_BERT", "1.0"))
                    chosen_st, fused_sc = fuse_strategy_v8(llm_sc, bert_sc, mode=v8_mode, alpha=alpha, t_llm=t_llm, t_bert=t_bert)
                    forced_prefix = f"[策略] {chosen_st}\n[回复] "
                    predicted_strategy = chosen_st
                    planner_audit["chosen"] = chosen_st
                    planner_audit["alpha"] = alpha
                    planner_audit["t_llm"] = t_llm
                    planner_audit["t_bert"] = t_bert
                    planner_audit["top3"] = [[k, round(float(v), 4)] for k, v in sorted(fused_sc.items(), key=lambda kv: -kv[1])[:3]]
            except Exception as exc:
                planner_audit = {"v8_error": f"{type(exc).__name__}: {exc}"}
                forced_prefix = ""
        elif attempt == 0 and _p0_enabled() and mode == "strategy" and hasattr(model, "score_strategy_12"):
            try:
                raw_scores = model.score_strategy_12(messages, CANONICAL_STRATEGIES)
                chosen_st, adj_scores, penalties = select_strategy_p0(raw_scores, text, history)
                forced_prefix = f"[策略] {chosen_st}\n[回复] "
                predicted_strategy = chosen_st
                top3 = sorted(adj_scores.items(), key=lambda kv: -kv[1])[:3]
                planner_audit = {
                    "chosen": chosen_st,
                    "penalties": penalties,
                    "top3": [[k, round(v, 3)] for k, v in top3],
                    "raw_top": max(raw_scores, key=raw_scores.get),
                }
            except Exception as exc:
                planner_audit = {"error": f"{type(exc).__name__}: {exc}"}
                forced_prefix = ""
        try:
            if forced_prefix:
                raw_output = model.generate_reply(messages, max_new_tokens=max_new_tokens, prefix=forced_prefix)
            else:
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
            kb_text=kb_text,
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
                    **({"planner": planner_audit} if planner_audit else {}),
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
            **({"planner": planner_audit} if planner_audit else {}),
        },
    )

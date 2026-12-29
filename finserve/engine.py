import json
import os
import re
import time

from .backend import grounded_answer
from .communication_strategy import DECLINES_DOCUMENT, TRANSFER_DOCUMENT, advisory_context
from .courtesy import closing_reply
from .dialogue_state import derive_context
from .generation import canonical_strategy_for_event, generate_advisory_reply
from .handoff import build_summary
from .handoff_review import HandoffReview, authorization, eligible as reviewable_handoff
from .policy_intent import ASK_TO_ACT, PREPARE_REVIEW, record_request
from .protocol import (
    ACTIONS,
    POLICIES,
    TICKET_ID,
    TRADE_ID,
    confirms,
    policy_for,
    preauth_read,
    trade_candidates,
)
from .scope import GUIDANCE, WEAK_ACK, business_after_decline, handoff_intent, offered_handoff
from .guidance import scope_answer
from .response_writer import resolve_reply
from .store import Conflict
from .transaction_resolution import propose as propose_transaction
from .submit_review import DISPLAY_RECEIPTS, SubmitReview, conflicting_references, eligible as reviewable_submit

DRAFT_QUESTION = re.compile(r"如果|假如|要是|只是问|咨询|想了解|想知道|能否|能不能申请|可以申请|"
                            r"怎么|如何|流程|规则|材料|条件|不要|先别|暂缓|已经申请|状态|进度|说过|取消|撤回")
DIRECT_REVIEW = re.compile(r"(?:请|帮我|替我|我想)(?:你|先|去|帮我|替我)*(?:核查|复核)")
TRANSFER_OPTION = re.compile(r"(?:转接?|找|接通|接入)(?:给|到)?(?:人工|真人|专员|客服)|人工(?:交接|转接)|登记交接")
BUSINESS_REQUEST = re.compile(
    r"工单|进度|申请核查|提交核查|投诉|催办|账单|交易明细|查[询看下].{0,6}(?:记录|扣款|交易|进展)|"
    r"人工|专员|真人|撤回|撤销|暂缓|取消|先别|同意|另外|顺便|同时|以及|还想|"
    r"验证码|密码|安全|诈骗|盗刷|冻结|逾期|违约金|滞纳金|利息|手续费|到账时间"
)


def advisory_route(text, state, context, action):
    """Choose read-only support when a specific non-account issue is clear."""
    if (context.blocked or action not in {"A", "C", "E", "scope_banking", "scope_other", "scope_complaints"}
            or offered_handoff(state["history"]) or TRADE_ID.search(text) or TICKET_ID.search(text)
            or BUSINESS_REQUEST.search(text) or record_request(text)):
        return ""
    # There is no menu or open selection in an acknowledgement. A standalone
    # digit there cannot identify a record or express a request to read one.
    previous = state["history"][-1] if state["history"] else {}
    if previous.get("event") == "acknowledged" and re.fullmatch(r"[0-9０-９][。！!]*", text):
        return "digit_after_ack"
    subject, lines = advisory_context(text, state["history"])
    if (subject == "document" and not DECLINES_DOCUMENT.search(text)
            and any(TRANSFER_DOCUMENT.search(line) for line in lines)
            and not re.search(r"扣费|扣款|退款|违约|条款|合同纠纷|投诉|拒绝|不同意", text)):
        return "document_access"
    if action == "scope_complaints":
        return ""
    if context.topic == "app_crash" and any(f.turn == context.turn for f in context.facts):
        return "technical_support"
    if context.topic == "upload" and (
        any(f.turn == context.turn for f in context.facts)
        or re.search(r"失败|不[能了动]|无法|怎么|如何|没反应|不成功|报错", text)
    ):
        return "upload_support"
    if context.topic == "transfer" and context.has("missing_credit") and any(
        f.turn == context.turn and f.key in {"missing_credit", "payer_done"} for f in context.facts
    ):
        return "transfer_support"
    return ""


TIME_ORDER = re.compile(r"(?:时间|时刻|发生|入账|扣款|扣费|支付)(?:上|是|更|比较|稍微|稍)?(?:靠|偏)?([前后早晚])(?:一点|一些|些)?(?:的)?(?:那|这)?(?:一)?笔")


def by_displayed_time(text, state, rows):
    """Resolve a time comparison only within a just-displayed, unambiguous pair."""
    if (len(rows) != 2 or state["pending"] or state["selected"] or not state["history"]
            or re.search(r"不要|并非|不是|除[去开了]|分别|一起|两笔|所有|全部|都要|第[一二12]|确认|申请|提交|核查", text)
            or TRADE_ID.search(text) or TICKET_ID.search(text)):
        return rows
    previous = state["history"][-1]
    matches = TIME_ORDER.findall(text)
    if (len(matches) != 1 or previous["event"] != "lookup_transactions"
            or previous["receipt"].get("transactions") != rows
            or rows[0]["at"] == rows[1]["at"] or rows[0]["at"][:5] != rows[1]["at"][:5]):
        return rows
    choose = max if matches[0] in "后晚" else min
    return [choose(rows, key=lambda row: row["at"])]


def requests_record_draft(text, trades):
    if (TRADE_ID.search(text) or DRAFT_QUESTION.search(text) or not ASK_TO_ACT.search(text)
            or not (PREPARE_REVIEW.search(text) or DIRECT_REVIEW.search(text))):
        return False
    # Without a pending/selected fallback, only actual record selectors can route
    # this request. An unknown named merchant produces an empty candidate list.
    return trade_candidates(text, trades, None, []) is not None


def cached(db, sid, rid, text):
    row = db.execute(
        "SELECT user_text,result FROM turns WHERE session=? AND request_id=?",
        (sid, rid),
    ).fetchone()
    if row:
        if row["user_text"] != text:
            raise Conflict("同一次请求对应的文本已变化")
        return json.loads(row["result"])
    return None


LOCAL_ACCOUNT_EVENTS = {
    "lookup_transactions",
    "need_transaction",
    "await_confirmation",
    "created",
    "existing_ticket",
    "ineligible",
    "write_blocked",
    "tool_failed",
    "lookup_tickets",
}
LOCAL_TRADE_CUE = re.compile(
    r"交易(?:明细|记录|编号|号)|明细|扣[费款]|账单|流水|会员(?:费|月费|扣)|预授权|T\d{4,8}|29\.9|9\.9",
    re.I,
)
LOCAL_TICKET_CUE = re.compile(
    r"工单|K\d{4,8}|(?:核查|申诉).{0,5}(?:进度|状态|结果|到哪)|(?:已有|上次|之前).{0,6}(?:工单|申请|核查|提交|处理)|有没有.{0,4}(?:工单|申请)",
    re.I,
)
LOCAL_DISPUTE_CUE = re.compile(
    r"核查|申诉|复核|扣[费款]|会员(?:费|月费)|T\d{4,8}|(?:申请|提交).{0,5}(?:核查|申诉|复核|工单)",
    re.I,
)
LOCAL_COMMIT_CUE = re.compile(r"确认|同意|提交|T\d{4,8}", re.I)
LOCAL_CANCEL_CUE = re.compile(r"取消|撤回|暂缓|先别办|先不办|停止.{0,4}待办|别提交|不提交|别.{0,3}发起|没打算.{0,8}(?:申请|核查)")


def _active_gen_mode(model):
    mode = getattr(model, "gen_mode", None)
    if mode is None:
        mode = os.environ.get("FINSERVE_GEN_MODE", "off")
    return mode if mode in {"off", "advisory", "strategy"} else "off"


def _gate_local_tool_action(action, text, state):
    """Prevent non-local advisory turns from hijacking mock-account tools (A/C/D/E/F).

    Preserves 100% of real local account interactions while stopping unrelated
    conversations (e.g. loan hardship, appreciation, general follow-ups) from
    dumping mock ¥29.90 membership fees or empty ticket templates.
    """
    previous = state["history"][-1] if state["history"] else {}
    in_local = bool(
        state.get("pending")
        or state.get("selected")
        or previous.get("event") in LOCAL_ACCOUNT_EVENTS
    )
    if action == "A":
        if not in_local and not LOCAL_TRADE_CUE.search(text):
            return "H", "local_tool_gate_A"
    elif action == "E":
        if not LOCAL_TICKET_CUE.search(text) and not (state.get("tickets") and re.search(r"查|结果|进展|怎么样", text)):
            return "H", "local_tool_gate_E"
    elif action == "C":
        if not in_local and not LOCAL_DISPUTE_CUE.search(text):
            return "H", "local_tool_gate_C"
    elif action == "D":
        if not state.get("pending") and previous.get("event") not in LOCAL_ACCOUNT_EVENTS and not LOCAL_COMMIT_CUE.search(text):
            return "H", "local_tool_gate_D"
    elif action == "F":
        if not state.get("pending") and not LOCAL_CANCEL_CUE.search(text):
            return "H", "local_tool_gate_F"
    return action, ""


def _advisory_preview(state, text, action, topic, explanation, review, submit_review, resolution, closing, mode):
    """Build a read-only preview for turns eligible for generative advisory replies."""
    previous = state["history"][-1] if state["history"] else {}
    if (
        resolution is not None
        or state["pending"]
        or state["selected"]
        or previous.get("event") in {"offer_handoff", "await_confirmation", "tool_failed", "need_transaction"}
    ):
        return None
    if closing:
        if mode != "strategy":
            return None
        return {"event": "acknowledged", "reply": explanation, "receipt": {}}
    if authorization(text, state, action, review):
        return None
    if isinstance(submit_review, SubmitReview) and (
        submit_review.authorizes(text, state) or submit_review.previous_event in DISPLAY_RECEIPTS
    ):
        return None
    consent = handoff_intent(text, state["history"])
    if consent == "decline" and action in ("G", "H", "F", "offer_handoff"):
        return None
    if offered_handoff(state["history"]) and WEAK_ACK.fullmatch(text.strip(" \n\t。！!，,")):
        return None
    resolved_action = action
    if resolved_action in ("G", "offer_handoff"):
        if TRANSFER_OPTION.search(text) and not offered_handoff(state["history"]):
            return None
        resolved_action = record_request(text) or "H"
    if resolved_action.startswith("scope_"):
        scope_topic = resolved_action.removeprefix("scope_")
        reply, receipt = scope_answer(scope_topic, text, state["history"])
        return {"event": "scope_guidance", "reply": reply, "receipt": receipt}
    if resolved_action == "B":
        if mode != "strategy":
            return None
        receipt = {"policy": topic}
        if topic == "credentials":
            receipt["policy_family"] = "security"
        return {"event": "policy", "reply": explanation, "receipt": receipt}
    if resolved_action == "H":
        return {
            "event": "clarify",
            "reply": "你想查扣费记录、了解办理条件，还是查已有工单的进度？",
            "receipt": {},
        }
    return None


def turn(store, model, sid, text, request_id, expected_revision=None):
    text = text.strip()
    if not 1 <= len(text) <= 1200 or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,90}", request_id
    ):
        raise ValueError("请输入 1 到 1200 字，并使用有效的请求标识")
    with store.connection() as db:
        prev = cached(db, sid, request_id, text)
        if prev:
            return prev
        state = store.view(sid, db)
    if expected_revision is not None and expected_revision != state["revision"]:
        raise Conflict("会话已有新消息，请刷新后重试")
    started = time.perf_counter()
    selected_policy = None
    context = derive_context(text, state)
    closing = closing_reply(text, state)
    read_preauth = not closing and preauth_read(text)
    route_rule = "courtesy" if closing else ""
    proposal = None
    if closing:
        raw = action = "acknowledge"
    else:
        routing_text = business_after_decline(text, state["history"])
        raw = model.decide(state["history"], state["pending"], state["selected"], routing_text)
        proposal = raw
        scope_topic = raw.removeprefix("scope_") if isinstance(raw, str) else ""
        if isinstance(raw, str) and raw.startswith("policy_") and raw[7:] in POLICIES:
            selected_policy, raw, action = raw[7:], "B", "B"
        elif scope_topic in GUIDANCE or raw == "offer_handoff":
            action = raw
        else:
            action = raw if raw in ACTIONS else "H"
        if read_preauth:
            action = "A"
            route_rule = "preauthorization_lookup"
        elif action in ("A", "B", "H") and requests_record_draft(routing_text, state["transactions"]):
            action = "C"
            route_rule = "record_draft"
        else:
            route_rule = advisory_route(text, state, context, action)
            if route_rule:
                action = "H"
    review = None
    reviewer = getattr(model, "review_handoff", None)
    if not closing and not read_preauth and reviewer and reviewable_handoff(text, state["history"], action):
        review = reviewer(text, state, action)
    submit_review = None
    submit_reviewer = getattr(model, "review_submit", None)
    previous = state["history"][-1] if state["history"] else {}
    if (not read_preauth and submit_reviewer and not confirms(text, state["pending"], previous)
            and reviewable_submit(text, state)):
        submit_review = submit_reviewer(text, state)
    resolution = None
    if not closing and not read_preauth and not review and not submit_review and not confirms(text, state["pending"], previous):
        resolution = propose_transaction(model, text, state, action)
        if resolution:
            action = resolution.action
            route_rule = "account_resolution"
    topic, policy = policy_for(text, state["history"], selected_policy)
    gen_mode = _active_gen_mode(model)
    use_gen = gen_mode in {"advisory", "strategy"} and hasattr(model, "generate_reply")
    if use_gen and not closing and not resolution and not submit_review and not review:
        gated_action, gate_rule = _gate_local_tool_action(action, text, state)
        if gate_rule:
            action = gated_action
            route_rule = gate_rule
    explanation = grounded_answer(model, text, policy) if action == "B" else closing
    gen_bundle = None
    if use_gen:
        preview = _advisory_preview(
            state, text, action, topic, explanation, review, submit_review, resolution, closing, gen_mode
        )
        if preview is not None:
            base_reply, base_plan = resolve_reply(text, state, preview, context=context)
            # Keep slow token generation outside the SQLite write lock.
            gen_reply, gen_strategy, gen_audit = generate_advisory_reply(
                model,
                text=text,
                state=state,
                context=context,
                event=preview["event"],
                receipt=preview["receipt"],
                baseline_reply=base_reply,
                baseline_plan=base_plan,
                mode=gen_mode,
            )
            gen_bundle = (preview["event"], gen_reply, gen_strategy, gen_audit)
    with store.connection(write=True) as db:
        prev = cached(db, sid, request_id, text)
        if prev:
            return prev
        if (
            db.execute("SELECT revision FROM sessions WHERE id=?", (sid,)).fetchone()[0]
            != state["revision"]
        ):
            raise Conflict("会话已更新，请根据最新内容重试")
        if resolution or isinstance(submit_review, SubmitReview) or isinstance(review, HandoffReview) or action == "G":
            # Bind model evidence to the state actually visible to this write transaction.
            state = store.view(sid, db)
        out = execute(db, sid, state, text, action, topic, explanation, review, submit_review, resolution)
        if resolution:
            out["transaction_resolution"] = {**resolution.record, "target": resolution.target}
        baseline_reply, plan = resolve_reply(text, state, out, context=context)
        if gen_bundle is not None and gen_bundle[0] == out["event"]:
            out["reply"] = gen_bundle[1]
            out["strategy"] = gen_bundle[2]
            out["generation"] = gen_bundle[3]
        elif use_gen:
            out["reply"] = baseline_reply
            canonical = canonical_strategy_for_event(out["event"], out["receipt"], plan)
            out["strategy"] = canonical
            out["generation"] = {
                "mode": gen_mode,
                "used_model": False,
                "predicted_strategy": None,
                "canonical_strategy": canonical,
                "kb_ids": [],
                "kb_hits": [],
                "attempts": 0,
                "fallback": False,
                "fallback_reasons": ["protected_business_event"],
                "gen_latency_s": 0.0,
            }
        else:
            out["reply"] = baseline_reply
        out["dialogue_state"] = context.as_record()
        out["routing"] = {"rule": route_rule, "proposal": proposal, "action": action}
        if plan is not None:
            out["communication_strategy"] = plan
        if isinstance(review, HandoffReview):
            out["handoff_review"] = review.record()
        out.update(
            user=text,
            model=model.name,
            proposed=raw,
            turn=state["revision"] + 1,
            latency_s=round(time.perf_counter() - started, 3),
        )
        db.execute(
            "UPDATE sessions SET revision=?,selected=?,pending=? WHERE id=?",
            (out["turn"], out["selected"], out["pending"], sid),
        )
        db.execute(
            "INSERT INTO turns VALUES(?,?,?,?,?)",
            (sid, out["turn"], request_id, text, json.dumps(out, ensure_ascii=False)),
        )
    return out


def execute(db, sid, state, text, action, topic, explanation, review=None, submit_review=None, resolution=None):
    previous = state["history"][-1] if state["history"] else {}
    consent = handoff_intent(text, state["history"])
    permission = authorization(text, state, action, review)
    submit_allowed = isinstance(submit_review, SubmitReview) and submit_review.authorizes(text, state)
    if permission:
        action = "G"
    elif submit_allowed:
        action = "D"
    elif isinstance(submit_review, SubmitReview) and submit_review.previous_event in DISPLAY_RECEIPTS:
        action = "C"
    elif (
        state["pending"]
        and ("确认" in text or "同意" in text or previous.get("event") == "tool_failed")
        and confirms(text, state["pending"], previous)
    ):
        action = "D"
    elif consent == "decline" and action in ("G", "H", "F", "offer_handoff"):
        action = record_request(business_after_decline(text, state["history"])) or "decline_handoff"
    elif offered_handoff(state["history"]) and WEAK_ACK.fullmatch(text.strip(" \n\t。！!，,")):
        return {
            "event": "acknowledged", "reply": "好的，可以继续说说你需要处理的问题。",
            "receipt": {}, "selected": state["selected"], "pending": state["pending"],
        }
    elif action in ("G", "offer_handoff"):
        # A recommendation from the router may ask once about an identified
        # transfer. Ordinary service requests continue through clarification.
        if TRANSFER_OPTION.search(text) and not offered_handoff(state["history"]):
            action = "offer_handoff"
        elif state["pending"]:
            return {
                "event": "clarify", "reply": "目前仍有一笔待确认的核查。你希望继续核对，还是暂缓？",
                "receipt": {}, "selected": state["selected"], "pending": state["pending"],
            }
        else:
            action = record_request(text) or "H"
    if action == "acknowledge":
        return {
            "event": "acknowledged", "reply": explanation,
            "receipt": {}, "selected": state["selected"], "pending": state["pending"],
        }
    if action == "decline_handoff":
        return {
            "event": "aborted", "reply": "本轮没有登记人工交接。",
            "receipt": {}, "selected": state["selected"], "pending": state["pending"],
        }
    if action.startswith("scope_") or action == "offer_handoff":
        if action == "offer_handoff":
            receipt = {"policy": "handoff_consent"}
            reply = "我可以整理目前的情况并登记人工交接。你希望现在转人工跟进吗？"
            event = "offer_handoff"
        else:
            topic = action.removeprefix("scope_")
            reply, receipt = scope_answer(topic, text, state["history"])
            event = "scope_guidance"
        return {
            "event": event,
            "reply": reply,
            "receipt": receipt,
            "selected": state["selected"] if action == "offer_handoff" else None,
            "pending": state["pending"] if action == "offer_handoff" else None,
        }
    trades = state["transactions"]
    resolved = resolution is not None and action == resolution.action
    if resolved and action == "clarify":
        return {"event": "need_transaction",
                "reply": "这次没有提交。请单独指出需要核对的交易时间或交易号，并说明要查明细还是申请核查。",
                "receipt": {}, "selected": None, "pending": None}
    candidates = trade_candidates(text, trades, state["selected"], state["history"],
                                  inherit_selected=action != "E")
    distinct_ids = {key.upper() for key in TRADE_ID.findall(text)}
    if resolved and action in {"A", "C"}:
        candidates = [row for row in trades if row["id"] == resolution.target]
        if len(candidates) != 1:
            raise Conflict("交易已变化，请重新核对")
        distinct_ids = {resolution.target}
    trade = None
    if candidates and len(candidates) == 1 and len(distinct_ids) <= 1:
        trade = candidates[0]
    target = selected = trade["id"] if trade else None
    pending = None
    receipt = {}
    event = "clarify"
    reply = "你想查扣费记录、了解办理条件，还是查已有工单的进度？"
    if action in ("C", "D") and not (resolved and action == "C") and conflicting_references(text):
        return {
            "event": "need_transaction",
            "reply": "你提到了不止一笔交易或不同的交易信息。请单独给出要核查的一笔的编号。",
            "receipt": {}, "selected": None, "pending": None,
        }
    if action == "A":
        rows = by_displayed_time(text, state, trades if candidates is None else candidates)
        selected = rows[0]["id"] if len(rows) == 1 and len(distinct_ids) <= 1 else None
        event = "lookup_transactions"
        receipt = {"transactions": rows}
        reply = (
            "查到的模拟交易如下。\n"
            + "\n".join(
                f"{t['id']} · {t['at']} · {t['label']} · {t['cents'] / 100:.2f} 元"
                for t in rows
            )
            if rows
            else "当前账户没有匹配的交易。请核对日期、金额或交易编号。"
        )
    elif action == "B":
        event, reply, receipt = "policy", explanation, {"policy": topic}
        # A question mentioning a transaction does not select it for a later write.
        if not state["pending"] and not state["selected"]:
            selected = None
        if topic == "credentials":
            receipt["policy_family"] = "security"
    elif action == "C":
        if trade and trade["eligible"]:
            existing = next((t for t in state["tickets"] if t["trade"] == target), None)
            if existing:
                event, receipt = "existing_ticket", existing
                reply = (
                    f"这笔已有工单 {existing['id']}，当前状态为{existing['status']}。"
                )
            else:
                pending, event = target, "await_confirmation"
                receipt = {"transaction": target}
                reply = f"要为 {target} 的{trade['label']}（{trade['cents'] / 100:.2f} 元）提交核查吗？确认后我会创建工单。"
                if resolved:
                    reply = f"请核对 {trade['at']} 的{trade['label']} {trade['cents'] / 100:.2f} 元，交易号 {target}。是否确认提交这笔核查申请？"
        elif trade:
            event, receipt = "ineligible", {"transaction": target, "label": trade["label"]}
            reply = f"{target} 的交易记录为“{trade['label']}”，无法为它创建扣费核查工单。"
        elif candidates:
            event, receipt = "need_transaction", {"candidates": candidates}
            options = "、".join(f"{t['id']}（{t['at']}）" for t in candidates)
            reply = f"请先选定一笔需要核查的交易。查到的匹配记录有 {options}。"
        else:
            event, reply = (
                "need_transaction",
                "请告诉我想核查哪一笔交易。可以提供日期、金额或编号，也可以先查扣费明细。",
            )
            if candidates == []:
                receipt = {"candidates": []}
                reply = "当前账户没有匹配这组条件的交易。请核对日期、金额或编号。"
    elif action == "D":
        if (
            not state["pending"]
            and previous.get("event") in ("created", "existing_ticket")
            and trade
            and confirms(text, target)
            and previous["receipt"].get("trade") == target
        ):
            event, receipt = "existing_ticket", previous["receipt"]
            reply = f"这笔已经登记在工单 {receipt['id']}，可以继续查询进度。"
        elif (
            not trade
            or (state["pending"] != target and not (
                submit_allowed and submit_review.previous_event in DISPLAY_RECEIPTS and submit_review.target == target
            ))
            or not (confirms(text, target, previous) or submit_allowed)
            or not trade["eligible"]
        ):
            event, reply = (
                "write_blocked",
                "这次没有提交。请先核对具体交易，确认需要办理后再提交。",
            )
            # A stale approval must not restore a superseded selection.
            if state["pending"] and target != state["pending"]:
                selected = None
        elif db.execute(
            "SELECT injected_failure FROM sessions WHERE id=?", (sid,)
        ).fetchone()[0]:
            db.execute("UPDATE sessions SET injected_failure=0 WHERE id=?", (sid,))
            event, pending, reply = (
                "tool_failed",
                target,
                "工单服务暂时失败，这次没有创建工单。你可以重新确认提交，或转人工处理。",
            )
        else:
            existing = next((t for t in state["tickets"] if t["trade"] == target), None)
            if existing:
                event, receipt = "existing_ticket", existing
            else:
                number = f"K{len(state['tickets']) + 1:04d}"
                db.execute(
                    "INSERT INTO tickets VALUES(?,?,?,?)",
                    (sid, number, target, "已受理"),
                )
                event, receipt = (
                    "created",
                    {"id": number, "trade": target, "status": "已受理"},
                )
            reply = f"{target} 的核查工单为 {receipt['id']}，当前状态为{receipt['status']}。"
        if submit_allowed and event in ("created", "existing_ticket", "tool_failed"):
            receipt = {**receipt, "authorization": submit_review.record()}
    elif action == "E":
        keys = {key.upper() for key in TICKET_ID.findall(text)}
        rows = state["tickets"]
        if keys:
            rows = [t for t in rows if t["id"] in keys]
            # A named ticket is independent of any implicit trade selection.
            candidates = trade_candidates(text, trades, None, [], inherit_selected=False)
        if candidates is not None:
            matching_ids = {t["id"] for t in candidates}
            rows = [t for t in rows if t["trade"] in matching_ids]
        event, receipt = "lookup_tickets", {"tickets": rows}
        reply = (
            "查到以下工单。\n"
            + "\n".join(f"{t['id']} · {t['trade']} · {t['status']}" for t in rows)
            if rows
            else "在当前账户里没有查到匹配的工单。"
        )
    elif action == "F":
        # A refusal can name a different record. It must not silently select it.
        selected = None
        event, reply = "aborted", "好的，已停止这次待办。已有交易和工单可以继续查询。"
    elif action == "G":
        if not permission:
            raise ValueError("登记人工交接需要本轮客户的明确授权")
        summary = build_summary(state["history"], text, selected)
        summary["authorization"] = permission
        selected = summary["涉及交易"]
        db.execute(
            "INSERT INTO handoffs VALUES(?,?,?)",
            (sid, state["revision"] + 1, json.dumps(summary, ensure_ascii=False)),
        )
        event, receipt = "handoff", summary
        reply = (
            "已记录人工交接。"
            + (f"涉及交易 {selected}。" if selected else "")
            + "接手人员可查看已查情况及你的最新诉求。"
        )
    if event == "clarify" and not state["pending"] and not state["selected"]:
        selected = None
    return {
        "event": event,
        "reply": reply,
        "receipt": receipt,
        "selected": selected,
        "pending": pending,
    }

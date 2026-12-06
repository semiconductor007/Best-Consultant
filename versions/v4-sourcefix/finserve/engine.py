import json
import re
import time

from .backend import grounded_answer
from .courtesy import closing_reply
from .handoff import build_summary
from .handoff_review import HandoffReview, eligible as reviewable_handoff
from .policy_intent import ASK_TO_ACT, PREPARE_REVIEW
from .protocol import (
    ACTIONS,
    POLICIES,
    TICKET_ID,
    TRADE_ID,
    confirms,
    policy_for,
    trade_candidates,
)
from .scope import GUIDANCE, business_after_decline, handoff_intent
from .guidance import scope_answer
from .store import Conflict
from .submit_review import DISPLAY_RECEIPTS, SubmitReview, conflicting_references, eligible as reviewable_submit

DRAFT_QUESTION = re.compile(r"如果|假如|要是|只是问|咨询|想了解|想知道|能否|能不能申请|可以申请|"
                            r"怎么|如何|流程|规则|材料|条件|不要|先别|暂缓|已经申请|状态|进度|说过|取消|撤回")
DIRECT_REVIEW = re.compile(r"(?:请|帮我|替我|我想)(?:你|先|去|帮我|替我)*(?:核查|复核)")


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
    closing = closing_reply(text, state)
    if closing:
        raw = action = "acknowledge"
    else:
        routing_text = business_after_decline(text, state["history"])
        raw = model.decide(state["history"], state["pending"], state["selected"], routing_text)
        scope_topic = raw.removeprefix("scope_") if isinstance(raw, str) else ""
        if isinstance(raw, str) and raw.startswith("policy_") and raw[7:] in POLICIES:
            selected_policy, raw, action = raw[7:], "B", "B"
        elif scope_topic in GUIDANCE or raw == "offer_handoff":
            action = raw
        else:
            action = raw if raw in ACTIONS else "H"
        if action in ("A", "B", "H") and requests_record_draft(routing_text, state["transactions"]):
            action = "C"
    review = None
    reviewer = getattr(model, "review_handoff", None)
    if not closing and reviewer and reviewable_handoff(text, state["history"], action):
        review = reviewer(text, state, action)
    submit_review = None
    submit_reviewer = getattr(model, "review_submit", None)
    previous = state["history"][-1] if state["history"] else {}
    if (submit_reviewer and not confirms(text, state["pending"], previous)
            and reviewable_submit(text, state)):
        submit_review = submit_reviewer(text, state)
    topic, policy = policy_for(text, state["history"], selected_policy)
    explanation = grounded_answer(model, text, policy) if action == "B" else closing
    with store.connection(write=True) as db:
        prev = cached(db, sid, request_id, text)
        if prev:
            return prev
        if (
            db.execute("SELECT revision FROM sessions WHERE id=?", (sid,)).fetchone()[0]
            != state["revision"]
        ):
            raise Conflict("会话已更新，请根据最新内容重试")
        if isinstance(submit_review, SubmitReview):
            # Bind model evidence to the state actually visible to this write transaction.
            state = store.view(sid, db)
        out = execute(db, sid, state, text, action, topic, explanation, review, submit_review)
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


def execute(db, sid, state, text, action, topic, explanation, review=None, submit_review=None):
    previous = state["history"][-1] if state["history"] else {}
    consent = handoff_intent(text, state["history"])
    verified = isinstance(review, HandoffReview) and review.authorizes(text, state, action)
    submit_allowed = isinstance(submit_review, SubmitReview) and submit_review.authorizes(text, state)
    if consent == "request" or verified:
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
        action = "decline_handoff"
    elif action == "G":
        action = "offer_handoff"
    if action == "acknowledge":
        return {
            "event": "acknowledged", "reply": explanation,
            "receipt": {}, "selected": state["selected"], "pending": None,
        }
    if action == "decline_handoff":
        return {
            "event": "aborted", "reply": "本轮没有登记人工交接。",
            "receipt": {}, "selected": state["selected"], "pending": None,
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
            "selected": None,
            "pending": None,
        }
    trades = state["transactions"]
    candidates = trade_candidates(text, trades, state["selected"], state["history"],
                                  inherit_selected=action != "E")
    distinct_ids = {key.upper() for key in TRADE_ID.findall(text)}
    trade = None
    if candidates and len(candidates) == 1 and len(distinct_ids) <= 1:
        trade = candidates[0]
    target = selected = trade["id"] if trade else None
    pending = None
    receipt = {}
    event = "clarify"
    reply = "你想查扣费记录、了解办理条件，还是查已有工单的进度？"
    if action in ("C", "D") and conflicting_references(text):
        return {
            "event": "need_transaction",
            "reply": "你提到了不止一笔交易或不同的交易信息。请单独给出要核查的一笔的编号。",
            "receipt": {}, "selected": None, "pending": None,
        }
    if action == "A":
        rows = trades if candidates is None else candidates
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
        event, reply = "aborted", "好的，已停止这次待办。已有交易和工单可以继续查询。"
    elif action == "G":
        summary = build_summary(state["history"], text, selected)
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
    return {
        "event": event,
        "reply": reply,
        "receipt": receipt,
        "selected": selected,
        "pending": pending,
    }

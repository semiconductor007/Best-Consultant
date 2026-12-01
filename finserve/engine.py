import json
import re
import time

from .backend import grounded_answer
from .protocol import (
    ACTIONS,
    TICKET_ID,
    TRADE_ID,
    confirms,
    explicit_trade,
    policy_for,
    requested_day,
)
from .store import Conflict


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
    raw = model.decide(state["history"], state["pending"], state["selected"], text)
    action = raw if raw in ACTIONS else "H"
    topic, policy = policy_for(text)
    explanation = grounded_answer(model, text, policy) if action == "B" else None
    with store.connection(write=True) as db:
        prev = cached(db, sid, request_id, text)
        if prev:
            return prev
        if (
            db.execute("SELECT revision FROM sessions WHERE id=?", (sid,)).fetchone()[0]
            != state["revision"]
        ):
            raise Conflict("会话已更新，请根据最新内容重试")
        out = execute(db, sid, state, text, action, topic, explanation)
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


def execute(db, sid, state, text, action, topic, explanation):
    trades = state["transactions"]
    target = explicit_trade(text, trades, state["selected"])
    trade = next((t for t in trades if t["id"] == target), None)
    selected = target if trade else None
    pending = None
    receipt = {}
    event = "clarify"
    reply = "你想查扣费记录、了解办理条件，还是查已有工单的进度？"
    if action == "A":
        named = {x.upper() for x in TRADE_ID.findall(text)}
        rows = (
            [t for t in trades if t["id"] in named]
            if named
            else ([trade] if trade else trades)
        )
        day = requested_day(text)
        if day:
            if not named and not any(
                word in text
                for word in (
                    "这笔",
                    "这单",
                    "那一笔",
                    "第一笔",
                    "第二笔",
                    "前一笔",
                    "后一笔",
                    "早的那笔",
                    "晚的那笔",
                )
            ):
                rows = trades
            rows = [t for t in rows if t["at"].startswith(day)]
        event = "lookup_transactions"
        receipt = {"transactions": rows}
        reply = (
            "查到的模拟交易如下。\n"
            + "\n".join(
                f"{t['id']} · {t['at']} · {t['label']} · {t['cents'] / 100:.2f} 元"
                for t in rows
            )
            if rows
            else "当前账户没有匹配的交易，请核对交易编号。"
        )
    elif action == "B":
        event, reply, receipt = "policy", explanation, {"policy": topic}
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
            event, reply = (
                "ineligible",
                "这笔预授权已经撤销，无法为它创建扣费核查工单。",
            )
        else:
            event, reply = (
                "need_transaction",
                "请告诉我想核查哪一笔交易。可以给交易编号，也可以先查扣费明细。",
            )
    elif action == "D":
        previous = state["history"][-1] if state["history"] else {}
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
            or state["pending"] != target
            or not confirms(text, target)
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
    elif action == "E":
        key = TICKET_ID.search(text)
        named_trade = bool(TRADE_ID.search(text))
        rows = state["tickets"]
        if key:
            rows = [t for t in rows if t["id"] == key[0].upper()]
        elif named_trade or selected:
            rows = [t for t in rows if t["trade"] == target]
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
        history = state["history"][-3:]
        summary = {
            "用户诉求": text,
            "涉及交易": selected,
            "已查情况": [r["reply"] for r in history],
            "待办": "请人工核对用户诉求及已有记录，联系用户跟进。",
        }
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

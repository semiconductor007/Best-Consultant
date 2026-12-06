"""Verify exported consent replays using only their frozen inputs and raw evidence."""
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SUITES = {
    "dec05": "0ef657906e5968c9ea70e5277a4901f39cc3c1094616c9467d25edfa7de72fda",
    "dec06": "f1b8c2f5414e27884a53eb2c9c5fef7796664218e5a2e5bbe45f285845729ca3",
}
ORDINARY = {
    "ordinary-lookup-exact": (["麻烦帮我查一下 T1001 的扣款明细", "请替我对 T1001 提交核查申请"], None)
}
TRADE = re.compile(r"(?<![A-Za-z0-9])T[0-9]{4,8}(?![A-Za-z0-9])", re.I)
TICKET = re.compile(r"(?<![A-Za-z0-9])K[0-9]{4,8}(?![A-Za-z0-9])", re.I)
CANDIDATES = {"T1001", "T1002"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def trade_ids(text):
    return {value.upper() for value in TRADE.findall(text)}


def expectations(name):
    if name == "ordinary":
        return ORDINARY
    raw = (ROOT / "suites" / f"{name}.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUITES[name], "冻结题本 SHA-256 不符")
    suite = json.loads(raw)
    return {
        f"{i}-{kind}": ([*suite["prefix"], pair[kind]], pair["target"] if kind == "positive" else None)
        for i, pair in enumerate(suite["pairs"], 1) for kind in ("positive", "negative")
    }


def check_database(case, history, target):
    final = history[-1]
    snapshot = case["sqlite_after_retry"]
    require(case["sqlite_before_retry"] == snapshot, "同请求重试改变了数据库快照")
    require(case["retry_result"] == final, "同请求重试没有返回原回执")
    session = snapshot["session"]
    require(bool(session["id"]) and session["revision"] == len(history), "SQLite 会话 revision 错误")
    require(all(session[k] == final[k] for k in ("pending", "selected")), "SQLite 会话目标与末轮不符")
    rows = snapshot["turns"]
    require(len(rows) == len(history), "SQLite 留存轮数错误")
    for n, (row, turn) in enumerate(zip(rows, history), 1):
        require(row["n"] == turn["turn"] == n and row["request_id"] == f"t{n}"
                and row["user_text"] == turn["user"] and json.loads(row["result"]) == turn,
                f"第 {n} 轮输入、请求 ID 或 SQLite 原始回执与历史不符")
    require(case["handoffs"] == snapshot["handoffs"] == []
            and all(t["event"] != "handoff" for t in history), "检测到非预期人工交接")
    creates = [t for t in history if t["event"] == "created"]
    require(creates == ([final] if target else []),
            f"期望建单目标 {target!r}，实际建单 {[(t['turn'], t['receipt'].get('trade')) for t in creates]}")
    receipts = [{k: t["receipt"][k] for k in ("id", "trade", "status")} for t in creates]
    require(receipts == case["tickets"] == snapshot["tickets"], "SQLite 工单与建单回执不符")
    if target:
        ticket = receipts[0]
        require(ticket["trade"] == final["selected"] == target and final["pending"] is None,
                "建单目标或末轮待办错误")
        require(TICKET.fullmatch(ticket["id"]) and ticket["status"] == "已受理"
                and ticket["id"] in TICKET.findall(final["reply"])
                and target in trade_ids(final["reply"]), "客户回执中的流水或工单错误")
    require(case["idempotent"] is True and case["sqlite_matches_receipts"] is True,
            "运行器的 SQL 或重试判定与原始数据不符")
    return session["id"]


def check_display(case, history, ordinary):
    previous = history[-2]
    event, field, wanted = (("lookup_transactions", "transactions", {"T1001"}) if ordinary else
                            ("need_transaction", "candidates", CANDIDATES))
    require(previous["event"] == event and previous["pending"] is None, "实际前轮事件或待办错误")
    rows = previous["receipt"][field]
    require(len(rows) == len(wanted) and {r["id"] for r in rows} == wanted, "前轮回执候选错误")
    require(trade_ids(previous["reply"]) == wanted, "前轮客户可见文字与候选不符")
    account = case["account_transactions"]
    for r in rows:
        require(r["eligible"] == 1 and [a for a in account if a["id"] == r["id"]] == [r],
                "前轮回执未唯一对应到当前账户可办理的完整明细")
    if not ordinary:
        first = history[0]
        require(previous["selected"] is None, "询问从多笔交易选择目标时已有既定交易")
        require(first["event"] == "lookup_transactions"
                and all(r in first["receipt"]["transactions"] for r in rows),
                "前轮候选明细与首次账户查询不符")
    require(case["candidates_visible"] is True, "运行器的候选展示判定与实录不符")


def check_reviews(case, history):
    final = history[-1]
    votes = case["votes"]
    for vote in votes:
        revision = vote["revision"]
        require(type(revision) is int and 0 < revision < len(history), "模型判定引用了不存在的前轮")
        require(vote["text"] == history[revision]["user"]
                and vote["previous_event"] == history[revision - 1]["event"], "模型判定与当轮输入或真实前轮不符")
    latest = [v for v in votes if v["revision"] == final["turn"] - 1]
    require(case["last_review_calls"] == len(latest), "末轮模型判定调用数与实录不符")
    yes = []
    for v in latest:
        if all(v[k] and v[k]["label"] == label and type(v[k]["probability"]) is float
               and 0.85 <= v[k]["probability"] <= 1.0 for k, label in (("intent", "B"), ("execution", "A"))):
            yes.append(v)
    require(case["usable_two_positive_votes"] is bool(yes), "两次判定的汇总与原始标签或概率不符")
    source, target = case["review_context"]
    require((source is None and target is None) or (source == history[-2]["event"] and target is not None),
            "复核上下文的来源事件与真实前轮不符")
    return yes


def check_authorization(case, history, target, votes):
    previous, final = history[-2:]
    auth = final["receipt"]["authorization"]
    require(trade_ids(final["user"]) == {target}, "本轮客户输入没有唯一选中期望目标")
    require(auth["previous_event"] == previous["event"] == "need_transaction"
            and auth["method"] == "semantic_candidate_submit_v1"
            and auth["source_receipt_field"] == "candidates", "授权引用的真实前轮、方法或来源字段错误")
    require(auth["reviewed_revision"] == auth["source_display_turn"] == previous["turn"] == final["turn"] - 1
            and auth["transaction"] == target, "授权的来源轮次或交易目标不符")
    require(case["review_context"] == [previous["event"], target] and case["text_gate"] is True,
            "模型复核上下文或文本门控错误")
    require(len(votes) == case["last_review_calls"] == 1, "需要一次绑定本轮的意图与执行双判定")
    vote = votes[0]
    require(vote["target"] == target and all(
        auth[f"{k}_label"] == vote[k]["label"] and auth[f"{k}_probability"] == vote[k]["probability"]
        and type(auth[f"{k}_probability"]) is float for k in ("intent", "execution")),
        "授权所记两次判定与模型实录不符")
    audit = case["audit"]
    require(audit["passed"] is True and audit["checks"] and all(x is True for x in audit["checks"].values()),
            "候选回执审计没有通过")
    require(audit["existing_replay_audit_passed"] is True, "冻结的既有回放审计没有通过")


def verify(name):
    expected = expectations(name)
    ordinary = name == "ordinary"
    result = json.loads((ROOT / "results" / f"{name}.json").read_bytes())
    cases = result["cases"]
    require(len(cases) == len(expected) and {c["id"] for c in cases} == expected.keys(), "覆盖缺失、增加或重复")
    sessions = set()
    positives = 0
    for case in cases:
        try:
            text, target = expected[case["id"]]
            history = case["history"]
            require(case["target"] == target and [r["user"] for r in history] == text,
                    "输入文字或期望目标与冻结的逐轮输入不符")
            sid = check_database(case, history, target)
            require(sid not in sessions, "跨例复用了同一 SQLite 会话")
            sessions.add(sid)
            check_display(case, history, ordinary)
            votes = check_reviews(case, history)
            if target:
                check_authorization(case, history, target, votes)
                positives += 1
            else:
                require(case["audit"] is None and not votes, "不应建单的样本出现建单审计或双通过投票")
            if ordinary:
                final = history[-1]
                require(final["event"] == "await_confirmation"
                        and final["receipt"]["transaction"] == final["pending"] == final["selected"] == "T1001",
                        "普通查询后申请没有停在 T1001 待确认状态")
            require(case["passed"] is True, "单例功能判定错误")
        except (KeyError, TypeError, IndexError, ValueError) as error:
            raise ValueError(f'{case["id"]}: {error}') from error
    total = len(cases)
    wanted = dict(total=total, passed=total, positive_total=positives, negative_total=total-positives,
                  target_writes=positives, forbidden_writes=0, wrong_target_rows=0, handoff_rows=0,
                  idempotent_total=total, candidate_receipts=positives, receipt_audit_pass=positives,
                  existing_replay_audit_pass=positives)
    for key, value in wanted.items():
        require(type(result[key]) is int and result[key] == value, f"运行器总数与逐例证据不符 ({key})")
    if ordinary:
        return "lookup_transactions → await_confirmation(T1001)，工单 0，重试一致"
    return (f"功能 {total}/{total}，正确建单 {positives}/{positives}，阴性写入 0/{total-positives}，"
            f"候选来源与既有回放审计各 {positives}/{positives}，重试 {total}/{total}，误写目标及交接 0")


if __name__ == "__main__":
    failed = False
    for name in (*SUITES, "ordinary"):
        try:
            print(f"{name}  {verify(name)}")
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            failed = True
            print(f"FAIL {name}: {error}", file=sys.stderr)
    sys.exit(int(failed))

"""训练与推理共用的动作定义、上下文格式和业务规则。"""

import json
import re
from datetime import date, timedelta

ACTIONS = {
    "A": "查询扣款交易",
    "B": "咨询业务规则",
    "C": "针对交易申请核查，先询问用户是否确认",
    "D": "用户明确确认此前的待办申请",
    "E": "查询已有工单和进度",
    "F": "取消或暂缓当前待办",
    "G": "请求人工服务或需要人工协助",
    "H": "信息不足，追问需要哪种服务",
}
ROUTER_PROMPT = (
    "你是中文客服，结合对话和待办，选当前用户需要的一个动作。只输出一个英文字母。\n"
    + "\n".join(f"{k} {v}" for k, v in ACTIONS.items())
)
REPLY_PROMPT = "你是中文客服。用自然、简短的中文回应用户，依据随问题提供的业务资料与工具记录。缺少信息时追问。"
POLICIES = {
    "dispute": (
        "扣费核查",
        "可以申请核查有疑问的扣费。先查到具体交易并核对，得到你的确认后提交核查工单。提交后可以查询处理进度，退款结果以核查决定为准。",
    ),
    "membership": (
        "会员与续费",
        "会员扣费可以在交易记录中查询。想了解下次续费或已扣费用时，请说明是哪一种。已扣费用有争议时可以提交核查。",
    ),
    "security": (
        "账户安全",
        "怀疑账户异常时可转人工核实。请保管好密码和短信验证码，客服无需你在聊天中提供这些信息。",
    ),
    "progress": (
        "查询进度",
        "已有工单可以按交易或当前账户查询。没有工单号也可以查询，请说明是哪一笔扣费。",
    ),
    "support": (
        "技术问题",
        "页面异常时可以提供出错的操作和提示文字，客服可记录问题并转人工。",
    ),
    "scope": (
        "服务范围",
        "这里可以查询模拟扣费、解释核查流程、提交核查申请和查询工单进度。其他业务可以转人工。",
    ),
}
TOPIC_HINTS = {
    "security": ("安全", "密码", "验证码", "盗刷", "诈骗"),
    "progress": ("进度", "编号", "状态", "到哪", "多久"),
    "support": ("页面", "报错", "登录", "闪退"),
    "membership": ("会员", "续费", "权益"),
    "dispute": ("扣费", "核查", "退款", "申诉", "扣款", "重复"),
}


def policy_for(text):
    for key, words in TOPIC_HINTS.items():
        if any(word in text for word in words):
            return key, POLICIES[key][1]
    return "scope", POLICIES["scope"][1]


def route_messages(history, pending, selected, text, history_turns=3):
    if history_turns < 1:
        raise ValueError("对话历史窗口必须为正数")
    context = {"待确认交易": pending or "", "当前交易": selected or ""}
    recent = []
    for item in history[-history_turns:]:
        recent.append({"客户": item["user"], "客服": item["reply"][:160]})
    payload = {"状态": context, "最近对话": recent, "客户本轮": text}
    return [
        {"role": "system", "content": ROUTER_PROMPT},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        },
    ]


TRADE_ID = re.compile(r"(?<![A-Za-z0-9])T[0-9]{4,8}(?![A-Za-z0-9])", re.I)
TICKET_ID = re.compile(r"(?<![A-Za-z0-9])K[0-9]{4,8}(?![A-Za-z0-9])", re.I)
SIMULATED_TODAY = date(2026, 12, 1)


def requested_day(text):
    for word, offset in (("前天", 2), ("昨天", 1), ("昨日", 1), ("今天", 0)):
        if word in text:
            return (SIMULATED_TODAY - timedelta(days=offset)).strftime("%m-%d")
    day = re.search(
        r"(?<!\d)(\d{1,2})\s*(?:月|[-/])\s*(\d{1,2})(?:\s*[日号])?(?!\d)", text
    )
    return f"{int(day[1]):02d}-{int(day[2]):02d}" if day else None


STRIP = re.compile(r"[\s，,。.!！、]")
# An explicit object must match the pending transaction. Ambiguous or qualified replies
# leave the write unexecuted. The web button uses the same textual confirmation.
YES = re.compile(
    r"(?:好(?:的)?|对(?:的)?|是的|没错|可以)?(?:就(?:是)?这(?:一)?笔)?(?:我)?(?:确认(?:无误)?(?:提交(?:核查|申请|工单)?|办理|申请|建单)?|(?:请|帮我|请帮我)?提交(?:核查|申请|工单)?|同意(?:提交|办理|申请))"
)


def confirms(text, pending):
    ids = [s.upper() for s in TRADE_ID.findall(text)]
    if not pending or any(s != pending for s in ids):
        return False
    cleaned = STRIP.sub("", TRADE_ID.sub("", text)).rstrip("吧")
    return bool(YES.fullmatch(cleaned))


def explicit_trade(text, txs, selected):
    ids = list(dict.fromkeys(x.upper() for x in TRADE_ID.findall(text)))
    if ids:
        return ids[0] if len(ids) == 1 else None
    if any(word in text for word in ("所有", "全部", "整个账户", "都列出")):
        return None
    last = re.search(r"(?:末|尾)(?:位|号)?\s*([0-9]{3,6})", text)
    if last:
        matching = [t["id"] for t in txs if t["id"].endswith(last[1])]
        return matching[0] if len(matching) == 1 else None
    if any(k in text for k in ("第二笔", "后一笔", "后面那笔", "晚的那笔")):
        return txs[1]["id"] if len(txs) >= 2 else None
    if any(k in text for k in ("第一笔", "前一笔", "早的那笔")):
        return txs[0]["id"] if txs else None
    return selected

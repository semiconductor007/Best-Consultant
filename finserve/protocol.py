"""训练与推理共用的动作定义、上下文格式和业务规则。"""

import json
import re
import unicodedata
from datetime import date, timedelta
from decimal import Decimal

from .policy_intent import DOCUMENTS, DURATION, OUTCOME, WAIT_TIME, consultation_topic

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
        "关闭续费涉及未来的会员扣款，请在会员服务的续费管理入口核对设置，模拟客服无法代为关闭续费，已扣费用可查询交易并申请扣费核查。",
    ),
    "security": (
        "账户安全",
        "怀疑账户被盗用时，请先通过账户所属平台的官方入口检查登录设备和安全设置、修改可能泄露的密码，切勿透露密码或短信验证码，当前模拟客服可以在你同意后登记人工核实，无法代为冻结账户、拦截付款或追回资金。",
    ),
    "credentials": (
        "身份核验与敏感凭证",
        "请勿在聊天里发送密码、短信验证码、完整卡号、身份证号或证件照片，模拟客服无需这些凭证，核对扣费可用交易编号、日期或金额，如需身份核验请通过账户所属平台的官方入口办理。",
    ),
    "refund": (
        "核查与退款结果",
        "提交扣费核查不会自动退款，先核对有疑问的交易并由你确认后才提交，能否退款取决于核查结果，客服无法承诺一定退还或指定到账日期。",
    ),
    "progress": (
        "查询进度",
        "已有工单可以按交易或当前账户查询。没有工单号也可以查询，请说明是哪一笔扣费。",
    ),
    "processing_time": (
        "核查处理时限",
        "当前核查资料没有规定统一的处理时限或退款到账时间，客服无法承诺具体哪天办结，已有工单可以查询处理进度，退款与否以核查结果为准。",
    ),
    "materials": (
        "扣费核查材料",
        "可用交易编号、扣费日期或金额定位有疑问的交易，模拟业务没有规定必须上传截图、证件或其他材料，核对交易并得到你的确认后才会提交工单。",
    ),
    "preauthorization": (
        "已撤销的预授权",
        "可以查询交易记录核对预授权状态，已经撤销的预授权无法创建扣费核查工单。",
    ),
    "policy_conflict": (
        "核对规则出处",
        "请提供两种说法各自的原文和出处，当前模拟业务资料没有规定不同来源条款的优先级。",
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


# A is deliberately the ordinary service route. The other options are read-only
# excerpts from the same catalog that generates the reply.
POLICY_CHOICES = dict(zip("BCDEFGH", ("security", "credentials", "materials", "processing_time",
                                     "refund", "dispute", "progress")))


def policy_messages(text, history):
    options = ["A 不能用以下资料直接回答。客户要求实际查账、申请、查询已有结果、撤回、提交或转接，"
               "或者询问的是其他机构的业务。"]
    options.extend(f"{label} {POLICIES[key][0]}：{POLICIES[key][1]}" for label, key in POLICY_CHOICES.items())
    last = history[-1] if history else {}
    topic = last.get("receipt", {}).get("policy")
    context = POLICIES[topic][0] if last.get("event") == "policy" and topic in POLICIES else ""
    return [
        {"role": "system", "content": "选择能够直接回答客户本轮核心问题的一项资料，只输出选项字母。"
         "区分询问假设、程序和风险与明确要求现在执行的操作。背景提到交易不代表要查账。\n" + "\n".join(options)},
        {"role": "user", "content": json.dumps({"上轮咨询主题": context, "本轮问题": text}, ensure_ascii=False)},
    ]


# Compact excerpts for questions that expressly ask for several related facts.
# A single combined sentence keeps the qualifications together during grounding.
DISPUTE_EXCERPTS = {
    "materials": "可用交易编号、日期或金额核对扣费，资料未列出其他必交材料",
    "processing_time": "当前没有规定统一的核查时限或退款到账日期",
    "refund": "工单需由你确认提交，能否退款以核查结果为准",
}


def policy_for(text, history=(), selected_topic=None):
    topic = selected_topic if selected_topic in POLICIES else consultation_topic(text, history)
    if topic in DISPUTE_EXCERPTS:
        # A mere mention of a refund, such as “退款需要什么材料”, is one question.
        needs = {topic}
        if DOCUMENTS.search(text):
            needs.add("materials")
        if DURATION.search(text) or WAIT_TIME.search(text):
            needs.add("processing_time")
        if OUTCOME.search(text) and re.search(r"自动|承诺|保证|肯定|一定|稳|就会|能不能退|能退吗|退不退", text):
            needs.add("refund")
        if len(needs) > 1:
            return topic, "，".join(fact for key, fact in DISPUTE_EXCERPTS.items() if key in needs) + "。"
    if topic in POLICIES:
        return topic, POLICIES[topic][1]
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
# Match a complete affirmative instruction. A reference alone ("确认这笔交易")
# can acknowledge the transaction identity without authorizing a write.
RECENT = r"(?:(?:你|我|我们)?(?:刚才|刚刚|方才|刚)?(?:核对过?|核实过?|核过|查到|提到|说|列出)的)"
THIS_ITEM = rf"(?:(?:{RECENT})?(?:这(?:一)?笔|该笔)(?:交易|扣费|扣款)?(?:的)?)"
APPLICATION = r"(?:核查(?:申请|工单)?|申请|工单)"
OBJECT = rf"(?:{THIS_ITEM})?(?:(?:{RECENT})?{APPLICATION})?"
POLITE = r"(?:请帮我|帮我|请)?"
PREFIX = r"(?:好的?|对的?|是的|没错|可以)?(?:就(?:是)?这(?:一)?笔)?(?:我)?"
SUBMIT = rf"(?:(?:现在就?|马上|立即)?(?:提交{OBJECT}|(?:为|对|按|就){THIS_ITEM}提交(?:{APPLICATION})?))"
YES = re.compile(
    rf"{PREFIX}(?:确认(?:无误)?(?:{SUBMIT}|办理|申请|建单)?|"
    rf"{POLITE}{SUBMIT}|同意(?:{SUBMIT}|办理|申请))"
)
RETRY_SUBMIT = re.compile(
    rf"{PREFIX}(?:确认|同意)?{POLITE}(?:重新|再次|再)提交(?:一次)?{OBJECT}(?:一次)?"
)


# Strip only a complete refusal of a separate handoff. All qualifications on
# the ticket request, including questions, unknown clauses and object IDs, remain.
HANDOFF_OPT_OUT = re.compile(
    r"(?:先|暂时)?(?:不用|不要|别|不需要|无需)(?:给我|帮我)?(?:转接?|找|联系)(?:真人|人工)(?:客服|专员)?(?:了)?"
)
CHECKED_DETAIL = re.compile(
    rf"好的?|是的|没错|对的?|(?:就是|是){THIS_ITEM}|"
    r"(?:(?:这笔)?(?:交易|扣款|扣费|金额|编号|号码|流水号|信息|资料))?"
    r"(?:我)?(?:已经|都|已)?(?:核对(?:过)?|核实(?:过)?|看清(?:楚)?|确认无误|没(?:有)?问题)(?:了)?"
)


def confirms(text, pending, previous=None):
    ids = [s.upper() for s in TRADE_ID.findall(text)]
    if not pending or any(s != pending for s in ids):
        return False
    # A matching ID may be a postfix ("确认提交 T1001") or an object
    # ("请为 T1001 提交核查"). Check both forms without deleting another object.
    clauses = re.split(r"[，,。；;]", text.strip())
    if any(HANDOFF_OPT_OUT.fullmatch(part.strip()) for part in clauses):
        text = "，".join(part for part in clauses if not HANDOFF_OPT_OUT.fullmatch(part.strip()))
    # Only discard complete acknowledgements before a decision. An unrecognised
    # clause, condition, question or later change of mind stays in the full match.
    parts = [p.strip() for p in re.split(r"[，,。；;]", text) if p.strip()]
    while len(parts) > 1 and CHECKED_DETAIL.fullmatch(parts[0]):
        parts.pop(0)
    text = "，".join(parts)
    forms = [TRADE_ID.sub("", text)]
    if ids:
        forms.append(TRADE_ID.sub("该笔", text))
    retry = (previous and previous.get("event") == "tool_failed"
             and previous.get("pending") == pending)
    for form in forms:
        cleaned = STRIP.sub("", form).removesuffix("吧")
        if YES.fullmatch(cleaned) or (retry and RETRY_SUBMIT.fullmatch(cleaned)):
            return True
    return False


AMOUNT = re.compile(
    r"(?:[￥¥]\s*(\d+(?:\.\d+)?))|(?<![\d.])(\d+(?:\.\d+)?)\s*(?:元|块钱|块)"
)
CN_DIGITS = "零〇一二两三四五六七八九"
CN_VALUES = dict(zip(CN_DIGITS, (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_NUMBER = rf"[{CN_DIGITS}十百千]+"


def _integer(words):
    if not any(char in CN_UNITS for char in words):
        return "".join(str(CN_VALUES[char]) for char in words)
    total, digit = 0, 0
    for char in words:
        if char in CN_UNITS:
            total += (digit or 1) * CN_UNITS[char]
            digit = 0
        else:
            digit = CN_VALUES[char]
    return str(total + digit)


def _digits(words):
    return "".join(str(CN_VALUES.get(char, char)) for char in words)


def _currency(match):
    major, minor, unit, fen = match.groups()
    decimal = _digits(minor)
    if unit == "分":
        decimal = decimal.zfill(2)
    return f"{major}.{decimal}{fen or ''}元"


def financial_quantities(text):
    """Normalise amounts and clock/date fields while leaving identifiers and ordinals intact."""
    # In comparisons, “早一点的” describes order and is not 01:00.
    text = re.sub(r"(?<=[早晚快慢远近大小多少好])一点(?=的|儿|些|[，,。；;]|$)", "一些", text)
    text = re.sub(rf"({CN_NUMBER})(?=点[{CN_DIGITS}\d]+(?:元|块))",
                  lambda m: _integer(m[1]), text)
    text = re.sub(rf"(\d+)点([{CN_DIGITS}\d]+)(?=元|块)",
                  lambda m: f"{m[1]}.{_digits(m[2])}", text)
    text = re.sub(rf"({CN_NUMBER})(?=[点时分元块毛角月日号])",
                  lambda m: _integer(m[1]), text)
    # Spoken timestamps can omit 分 before 那笔/的 (“八点十五那条”).
    text = re.sub(rf"(\d{{1,2}}[点时])({CN_NUMBER})(?=那|这|的|左右|整|[，,。；;]|$)",
                  lambda m: m[1] + _integer(m[2]), text)
    # In colloquial amounts a single trailing digit denotes tenths (“八块五”).
    text = re.sub(rf"(\d+)(?:元|块(?:钱)?)([\d{CN_DIGITS}]{{1,2}})([毛角分]?)(?:(\d)分)?"
                  r"(?![\d点时元块年月日号])",
                  _currency, text)
    return text


CLOCK = re.compile(
    r"(凌晨|早上|上午|中午|下午|晚上)?\s*(?<!\d)(\d{1,2})\s*"
    r"(?:[:：]\s*(\d{2})|[点时]\s*(?:(\d{1,2})\s*分?|半)?)"
)
SUFFIX = re.compile(r"(?:末|尾)(?:位|号)?\s*([0-9]{3,8})")
ALL_TRADES = ("所有", "全部", "整个账户", "都列出")
BROAD_READ = re.compile(r"(?:最近|近期)(?:的)?(?:交易|流水|明细|扣费|账单)|(?:账户|账上).{0,8}(?:明细|列表|都有哪些)")
ORDINAL = re.compile(r"第([一二三四五六七八九十]|[1-9]\d*)\s*(?:笔|条|项)")
RELATIVE = ("这笔", "这一笔", "这单", "那一笔", "那笔", "其中", "里面", "列表", "刚查", "刚才")
ORDER_PHRASES = (
    "最早", "最晚", "前一笔", "后一笔", "前面那笔", "后面那笔",
    "早的那笔", "晚的那笔", "较早", "较晚",
)

# An explicitly named merchant is a constraint even when this account has no
# such merchant. A prior selection must never fill in for an unknown name.
FIELD_NAME = re.compile(r"(?:商户(?:名(?:称)?)?|商家(?:名(?:称)?)?|店名|交易名称)\s*(?:叫(?:作|做)?|是|为|[:：])\s*"
                        r"([^，,。；;！？!?]{1,40})")
NAME_END = r"(?=的?(?:这|那)(?:一)?笔|的(?:交易|扣[费款]|流水)|扣了|的?\s*[¥￥]?\d+(?:\.\d+)?\s*[元块])"
NAME_AFTER_QUOTE = re.compile(NAME_END)
NAMED_PURCHASE = re.compile(r"(?:来自|名为|在|给|为|对|查一下|查查|核查|复核)([\w·•-]{2,25}?)" + NAME_END)
BARE_PURCHASE = re.compile(r"(?:^|[，。；,;])([\w·•-]{2,20}?)" + NAME_END)
QUOTED_LABEL = re.compile(r'[“「《"]([^”」》"\n]{1,40})[”」》"]')
SHOP = re.compile(r"[\u4e00-\u9fffA-Za-z]{1,18}(?:超市|书店|商场|便利店|咖啡店?|餐厅|药房|影城|酒店|书屋|商店|公司)")
NON_NAME = re.compile(r"^(?:请|帮|替|麻烦|先|给|为|对|在|来自|名为|查看?|看|我|本|该|账户|账上|记录|明细|列表|前面|后面|较[早晚]|[早晚]的|上一|下一|最[早晚]|上面|其中|刚|早上|上午|下午|晚上|昨天|今天|前天|最近|之前|已经|所有|全部|这|那|第|核查|申请|确认|[\d¥￥])")
MERCHANT_TYPE = re.compile(r"(?:超市|书店|商场|便利店|咖啡店?|餐厅|药房|影城|酒店|书屋|商店|公司|商行|印务|仓储|教育|服务部|工作室)$")
DESCRIPTION = re.compile(r"(?:刷(?:卡|过|了)|扣(?:了|过|走)|付(?:了|过)|消费(?:了|过)|收(?:了|过)|共计|总共|一共|有(?:过|两笔)|(?:[零〇一二两三四五六七八九十百0-9]+|这|那)(?:笔|次)(?:都|是|合计)?)")
REFERENCE_WORD = re.compile(r"你|我|刚[才刚]|之前|上面|前面|后面|提[及到过]|说的|核对|确认|撤回|撤销|取消|选中|刚查|刚列|上一个")
BOUNDARY = re.compile(r"^(?:$|[\s的那这，,。；;！？!?、（(\d]|交易|扣[费款]|流水|账单|月费|消费|申请|付款)")


def _label_text(value):
    return unicodedata.normalize("NFKC", value).casefold().strip()


# A transaction type is a constraint, even if no ledger row has that type.
# Do not fall back to the previously selected charge for a new preauthorization.
_PREAUTH = re.compile(r"预\s*授\s*权")
_REVOKED = re.compile(r"撤销|撤消|取消|解除|撤掉")
_NOT_REVOKED = re.compile(r"(?:尚未|还没|没有|没|未|不曾|并非已|不是已)(?:被|办理|成功)?(?:撤销|撤消|取消|解除|撤掉)|有效中|生效中|冻结中")
_PREAUTH_READ = re.compile(r"查看|查询|看看|看一下|查一下|查查|列出|调出|明细|流水|记录|查一查|^(?:请|麻烦)?(?:帮我|给我|替我|我想|我要)?(?:查|看)")
_OTHER_INTENT = re.compile(
    r"工单|申请|申诉|核查|复核|提交|确认办理|帮我撤|帮我取消|转接|人工|投诉|退款|"
    r"如何|怎么|为什么|多久|何时|什么时候|能否|能不能|可以吗|是什么意思|什么是|规则|条件|流程|材料|规定|时效|到账时间|"
    r"不要|不想|不用|先别|别查|别看|不查|不看|暂缓|假如|如果|密码|验证码|诈骗"
)


def preauth_read(text):
    """Only route explicit record reads here, never a write or a policy question."""
    return bool(_PREAUTH.search(text) and _PREAUTH_READ.search(text)
                and not (_OTHER_INTENT.search(text) or TICKET_ID.search(text)))


def _preauth_labels(text, labels):
    """Resolve type and revocation status independently of the exact label spelling."""
    candidates = {label for label in labels if _PREAUTH.search(label)}
    if _NOT_REVOKED.search(text):
        return {s for s in candidates if _NOT_REVOKED.search(s)}
    if _REVOKED.search(text):
        return {s for s in candidates if _REVOKED.search(s) and not _NOT_REVOKED.search(s)}
    return candidates


def label_matches(text, trades):
    """Resolve explicit names and unambiguous mentions against this account's labels."""
    text = _label_text(text)
    labels = {_label_text(row["label"]) for row in trades if row["label"].strip()}
    tokens = {label: [label, *re.findall(r"[\w]+", label)] for label in labels}
    # Whole account labels may be followed by ordinary predicates. Only prefix
    # abbreviations need a right boundary, since a longer name may share them.
    exact = []
    for label in labels:
        literal = re.escape(label)
        if label.isascii():
            literal = r"(?<![a-z0-9])" + literal + r"(?![a-z0-9])"
        exact.extend((m.start(), m.end(), label) for m in re.finditer(literal, text))
    hits = {label for start, end, label in exact
            if not any(a <= start and end <= b and (a, b) != (start, end) for a, b, _ in exact)}
    mentions = []
    for match in FIELD_NAME.finditer(text):
        name = re.split(r"的?(?:这|那)(?:一)?笔|的(?:交易|扣[费款]|流水)|[（(]", match[1])[0]
        name = name.strip(' \u201c\u201d\u300c\u300d\u300a\u300b\u0022')
        # “商家叫我再等等”: 叫 used as a directive
        # verb (呏成/要求) is not a naming context. A capture that
        # starts with a personal pronoun is a mention of the addressee, never
        # a merchant name; drop it instead of turning it into a label
        # constraint (which would otherwise return an empty set and filter
        # every candidate row).
        if re.match(r"^[\u6211\u4f60\u4ed6\u5979\u5b83\u54b1]", name):
            continue
        mentions.append(name)
    for match in QUOTED_LABEL.finditer(text):
        if (NAME_AFTER_QUOTE.match(text[match.end():]) or
                re.search(r"(?:商户|店名|商家|名为|来自)$", text[:match.start()])):
            mentions.append(match[1])
    for pattern in (NAMED_PURCHASE, BARE_PURCHASE):
        for name in pattern.findall(text):
            name = re.sub(r"^(?:一下|看下|一下子|一笔|下|核查|查询)+", "", name)
            if pattern is NAMED_PURCHASE:
                name = re.sub(r"^(?:来自|名为|在)+", "", name)
            name = DESCRIPTION.split(name, maxsplit=1)[0]
            if (len(name) < 2 or NON_NAME.search(name) or REFERENCE_WORD.search(name) or
                    re.search(rf"\d|{CN_NUMBER}[元块点时分月日]|提交|办理|查到", name)):
                continue
            # A sentence start and a later “这笔” alone do not delimit a name.
            if pattern is BARE_PURCHASE and not (MERCHANT_TYPE.search(name) or
                                                 re.search(r"不存在的|陌生商户|陌生商家", name)):
                continue
            mentions.append(name)
    for name in mentions:
        name = DESCRIPTION.split(name, maxsplit=1)[0]
        if not name:
            continue
        if _PREAUTH.fullmatch(name):
            # "查一下预授权的交易" names a type, not an unknown merchant.
            continue
        matched = {label for label, parts in tokens.items()
                   if any(part == name or (len(name) >= 2 and part.startswith(name)) for part in parts)}
        if not matched:
            return set()
        hits.update(matched)
    for label, parts in tokens.items():
        for part in parts:
            # A short prefix is meaningful only where the name ends. This
            # keeps two branches with a common abbreviation together.
            for size in range(len(part), 1, -1):
                key = part[:size]
                if any(BOUNDARY.match(text[m.end():]) and
                       not any(start <= m.start() and m.end() <= end and other != label
                               and end-start > size for start, end, other in exact)
                       for m in re.finditer(re.escape(key), text)):
                    hits.add(label)
                    break
    for match in SHOP.finditer(text):
        if not any(text[match.start():match.end()].endswith(part) or
                   any(part.startswith(text[i:match.end()]) for i in range(match.start(), match.end()-1))
                   for label in hits for part in tokens[label]):
            return set()
    if _PREAUTH.search(text):
        # A status question asks for both possibilities. Do not treat the
        # prefix in "是否已撤销" as an explicit selection of revoked records.
        if re.search(r"(?:是否|有没有)(?:已(?:经)?)?(?:撤销|取消)|(?:撤销|取消)了吗", text):
            hits = {label for label in hits if not _PREAUTH.search(label)}
            matching = {label for label in labels if _PREAUTH.search(label)}
        else:
            matching = _preauth_labels(text, labels)
        # Treat an explicitly different merchant as a conflicting constraint.
        explicit = hits - {"预授权"}
        return matching & explicit if explicit else matching
    return hits if hits else None


def displayed_trades(history, trades):
    # Resolve positions against what the customer saw, including empty lookups.
    # Older sessions already store these receipts, so no migration is needed.
    by_id = {row["id"]: row for row in trades}
    for turn in reversed(history):
        receipt = turn["receipt"]
        if turn["event"] == "lookup_transactions" or "candidates" in receipt:
            rows = receipt.get("transactions", receipt.get("candidates", []))
            return [by_id[row["id"]] for row in rows if row["id"] in by_id]
    return None


def trade_candidates(text, trades, selected, history, *, inherit_selected=True):
    """Return explicitly matched rows, or None when no trade was specified."""
    named = {key.upper() for key in TRADE_ID.findall(text)}
    suffix = SUFFIX.search(text)
    quantities = financial_quantities(text)
    day = requested_day(quantities)
    amounts = {Decimal(left or right) * 100 for left, right in AMOUNT.findall(quantities)}
    clock = CLOCK.search(quantities)
    positions = ORDINAL.findall(text)
    order = next((key for key in ORDER_PHRASES if key in text), None)
    all_rows = any(word in text for word in ALL_TRADES)
    relative = any(word in text for word in RELATIVE)
    previous = displayed_trades(history, trades)
    labels = label_matches(text, trades)
    constrained = bool(named or suffix or day or amounts or clock) or labels is not None
    if not constrained and not positions and not order and not all_rows:
        fresh_list = history and history[-1]["event"] in (
            "lookup_transactions", "need_transaction"
        )
        if relative and previous is not None and (fresh_list or not selected):
            return previous
        if selected and (relative or (inherit_selected and not BROAD_READ.search(text))):
            return [row for row in trades if row["id"] == selected]
        return None

    rows = trades
    if previous is not None and not (named or all_rows) and (
        (not constrained and (positions or order))
        or (relative and (positions or order or "其中" in text or "列表" in text
                          or re.search(r"刚(?:才|刚)?(?:查|列|看)", text)))
    ):
        rows = previous
    if named:
        rows = [row for row in rows if row["id"] in named]
    if labels is not None:
        rows = [row for row in rows if _label_text(row["label"]) in labels]
    if suffix:
        rows = [row for row in rows if row["id"].endswith(suffix[1])]
    if day:
        rows = [row for row in rows if row["at"].startswith(day + " ")]
    if amounts:
        rows = [row for row in rows if row["cents"] in amounts]
    if clock:
        period, hour, mm, md = clock.groups()
        hour = int(hour)
        if period in ("下午", "晚上") and 1 <= hour <= 11:
            hour += 12
        elif period == "中午" and 1 <= hour <= 5:
            hour += 12
        if period == "凌晨" and hour == 12:
            hour = 0
        minute = mm or md or ("30" if clock[0].endswith("半") else None)
        expected = f"{hour:02d}:" + (f"{int(minute):02d}" if minute else "")
        rows = [row for row in rows if row["at"].split()[-1].startswith(expected)]
    if positions:
        indices = {
            int(token) - 1 if token.isdigit() else "一二三四五六七八九十".index(token)
            for token in positions
        }
        # When an explicit trade ID is already present, the ordinal is used
        # conversationally to confirm the same pick ("第二笔，T1002").
        # Resolve the ordinal against the full displayed list; if it points to
        # the same set that named already selected, skip the ordinal filter
        # (avoid returning [] when named filtered to fewer rows than the index).
        if named:
            base_rows = previous if previous is not None else trades
            ordinal_ids = {row["id"] for i, row in enumerate(base_rows) if i in indices}
            if _PREAUTH.search(text):
                # Never let the fallback below reintroduce an unrelated charge.
                return [row for row in rows if row["id"] in ordinal_ids]
            if ordinal_ids and ordinal_ids <= named:
                pass  # ordinal confirms named; skip the index filter
            else:
                # Ordinal points somewhere different — genuine conflict or
                # ambiguity; resolve against the displayed base as usual.
                return [row for index, row in enumerate(base_rows) if index in indices]
        else:
            return [row for index, row in enumerate(rows) if index in indices]
    if order and rows:
        # Relative names refer to the displayed pair. Only superlatives compare
        # actual timestamps across every matching record.
        if order in ("前一笔", "前面那笔", "早的那笔", "较早"):
            return rows[:1]
        if order in ("后一笔", "后面那笔", "晚的那笔", "较晚"):
            return rows[1:2]
        pick = max if order == "最晚" else min
        timestamp = pick(row["at"] for row in rows)
        return [row for row in rows if row["at"] == timestamp]
    return rows

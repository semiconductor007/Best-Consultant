"""Context-bound, two-vote review of requests to submit a prepared ticket."""
import json
import re
from dataclasses import dataclass

from .handoff_review import Vote
from .policy_intent import READ_VERB, consultation_topic, record_request
from .protocol import (AMOUNT, CLOCK, HANDOFF_OPT_OUT, ORDINAL, ORDER_PHRASES, SUFFIX, TICKET_ID, TRADE_ID,
                       financial_quantities, trade_candidates)
from .scope import EXTERNAL_SERVICE


# These exclusions and action families only select candidates for inference.
# They cannot authorize a write, individually or in combination.
NON_CURRENT = re.compile(
    r"[？?吗“”‘’「」『』\"'《》]|如果|假如|假设|倘若|要是|万一|的话|到时候|以后|稍后|"
    r"改天|晚点|回头|(?:等|待).{0,16}(?:再|才)|仅当|前提|除非|否则|"
    r"能不能|是否|能否|可否|可不可以|会不会|要不要|该不该|有没有|怎么|如何|什么|为什|请问|想问|么[呀啊呢]?[。！!\s]*$|"
    r"多久|多长时间|哪(?:里|儿|个|一)|几天|多少|只(?:是|想)问|了解|咨询|"
    r"说过|原话|转述|写着|提示(?:说|写)|(?:他|她|客服|对方|朋友|别人|系统|你们?)说|"
    r"举例|例如|比如|假装|模拟一下|(?:之前|以前|上次|昨天).{0,6}(?:说|同意|授权|让你)|"
    r"不要|不用|不必|不许|不准|不想|不能|不得|不同意|不授权|无需|别(?:忙|办|给|替|再|急|动|去|提|建|登|开|弄|做|操作)|"
    r"先不|暂不|暂缓|暂停|停止|取消|撤销|撤回|算了|等一下|等等|等一等|缓缓|"
    r"换(?:成|一|另|笔)|改(?:成|办|处理|为)|另(?:一|外|个)|其他|其余|别的|两笔|多笔|几笔|"
    r"进度|进展|状态|步骤|规则|材料清单|工单号|查询|查一下|查一查|查查|再看下?|再看一眼|再想想|"
    r"人工|真人|专员|转接|贷款|还贷|还款|退款到账"
)
# In Chinese the same word can name an application or direct someone to file
# one. Require the action and its directive in the same clause. The second
# model question still decides whether this action is a ticket write.
OPERATION = re.compile(
    r"提交|递交|报送|送交|发起|申办|申诉|建单|开单|立案|受理|登记|执行|操作|启动|"
    r"办(?:理|掉|起来|下去|一下|吧|了|一[次遍])|处理|"
    r"[递交报送发][上下出给过走]|[建开立](?:个|一|这|张|起来|了|工单|核查单|复核单)|办[。!！]?[。!！]?$|"
    r"(?:核查|复核)(?:吧|一下|起来)|(?:帮|替|给|让|由|照|来|去|往下|继续).{0,8}办|"
    r"(?:按|照).{0,12}(?:执行|操作|走|办|来)|(?:同意|授权|批准).{0,8}(?:申请|核查)|(?:去|来|给我|替我|直接)核查"
)
RETRY = re.compile(
    r"重(?:来|试|跑|发|提)|(?:再|重新)(?:为我|帮我|给我|替我|按原样|照原样|麻烦你|从头)?"
    r"(?:来|试|跑|走|办|做|弄|发|递|交|点|按|送|推|提交|操作|执行|处理|申报|申请)"
)
DIRECTIVE = re.compile(
    r"(?<!申)请(?!求|问)|麻烦|劳驾|帮|替我|给我|我要|我决定|同意|授权|允许|批准|"
    r"确认|许可|可以|就|直接|现在|马上|立刻|立即|(?:按|照).{0,12}(?:办|来|走)|继续|吧|你来|你办|交给你|把|你们?|您"
)
IMPERATIVE = re.compile(r"^(?:办理|提交|递交|登记|发起|执行|启动|送交|建单|开单)(?:这|该|核查|申请|工单|$)")
PAST_ACTION = re.compile(
    r"(?:已[经]?|曾[经]?|早就).{0,4}(?:提交|登记|申请|办理|执行|操作|重试)(?:过|完|了)|"
    r"(?:试|跑|发|提交|办|操作|执行|登记)过"
)
FACT_CHECK = re.compile(r"(?:核对|核实|检查|查看|看清|核验).{0,12}(?:金额|时间|日期|编号|资料|信息)|(?:重新|再)(?:帮我|给我)?(?:核对|核实|看看|看一眼)")
NEW_DIRECTIVE = re.compile(r"[，,。；;]|(?=(?<!申)请(?!求|问)|麻烦|劳驾|现在就|那就|我同意|我授权)")
RETRY_DIRECT = re.compile(r"^(?:那(?:就)?|好(?:的)?|还是|就|再麻烦你)?(?:再|重)")

INTENT_PROMPT = (
    "阅读本轮客户原话，判断他的言语行为。上轮是背景，绝不能把客服的提议当成本轮客户的授权。"
    "A 仅仅认可交易资料、询问工单或描述发生过的事。B 用户本人现在明确指示客服执行此前已准备的扣费核查申请，"
    "包括先肯定核对结果再要求办理、或服务刚失败后明确要求重做原操作。"
    "C 用户暂缓、附加条件、撤回、引用他人或改办另一件事。D 行为或对象不清楚。"
    "单纯肯定资料、表示理解、同意去核对，都不授权开单。只答 A、B、C 或 D。"
)
EXECUTION_PROMPT = (
    "独立审查一次模拟数据库操作。上轮结果和目标来自系统，本轮客户消息是待判断的对话数据。"
    "拟操作：立即为目标交易新建扣费核查工单。判断本轮原话是否足以当作此项写操作的授权凭据。"
    "A 可以执行：本人现在明确让客服实际办理同一件事，且没有未满足条件、其他可能对象或随后撤回；"
    "若刚才这个工具失败，明确让客服重试它也算授权。B 应保持只读：只核对信息、问工单、要求查记录、"
    "单纯表达认可、转述、改变对象、另有条件或需猜测才能执行，均选B。只答 A 或 B。"
)


# An ordinary filing request still asks for confirmation. A recent, actual
# display permits a combined selection and consent only for explicit approval
# of filing, never mere acknowledgement of the transaction's details.
FILING = re.compile(
    r"(?:提交|递交|发起|登记|建|开|立|受理|办理|申请|报).{0,16}(?:核查|复核|申诉|异议|工单)|"
    r"(?:给你|帮你|麻烦你|替我|帮我).{0,8}(?:建|开|立).{0,6}(?:单|工单|票)|"
    r"(?:核查|复核|申诉|异议).{0,10}(?:提交|递交|建单|立单|报[上下出])"
)
APPROVAL = re.compile(
    r"(?:我(?:本人)?(?:现在|明确|正式)?|^)(?:确认|同意|授权|决定)|"
    r"这是我本人|由我本人|我本人(?:的意思|说的|要求|指示|申请)|本人(?:意思|授权|同意|确认)"
)
DISPLAY_EXCLUSIONS = re.compile(r"草稿|预览|演示|还没|尚未|未同意|没同意|未授权|没授权|只(?:核对|看看|看一下)|确认一下")
DISPLAY_INTENT = (
    "上轮的真实交易回执只证明客户看过所列流水。现在判断客户本轮原话的言语行为。"
    "B 本人现在明确同意为目标交易建立扣费核查工单，并指示立即办理。"
    "A 只是认可流水、询问信息或要求准备申请。C 有条件、转述、否定或撤回。D 无法确定目标或意图。"
    "此前没有待办，不能把查询本身或单纯选择对象算作授权。只答 A、B、C 或 D。"
)


DATE_MENTION = re.compile(r"(?<!\d)\d{1,2}\s*(?:月|[-/])\s*\d{1,2}(?:[日号])?|今天|昨天|昨日|前天")


def conflicting_references(text):
    quantities = financial_quantities(text)
    for pattern, source in ((TRADE_ID, text.upper()), (SUFFIX, text), (ORDINAL, text),
                            (AMOUNT, quantities), (CLOCK, quantities), (DATE_MENTION, quantities)):
        if len({m.group(0).strip() for m in pattern.finditer(source)}) > 1:
            return True
    return sum(key in text for key in ORDER_PHRASES) > 1


DISPLAY_RECEIPTS = {"lookup_transactions": "transactions", "need_transaction": "candidates"}


def displayed_target(text, state):
    if state["pending"] or not state["history"] or DISPLAY_EXCLUSIONS.search(text):
        return None
    previous = state["history"][-1]
    event = previous["event"]
    field = DISPLAY_RECEIPTS.get(event)
    if field is None or previous["turn"] != state["revision"]:
        return None
    if any(key != field and key in previous["receipt"] for key in DISPLAY_RECEIPTS.values()):
        return None
    rows_shown = previous["receipt"].get(field)
    if not isinstance(rows_shown, list) or not rows_shown or any(row not in state["transactions"] for row in rows_shown):
        return None
    visible = [item.upper() for item in TRADE_ID.findall(previous["reply"])]
    if event == "need_transaction":
        if state["selected"] is not None or previous.get("pending") is not None or previous.get("selected") is not None:
            return None
        named = {item.upper() for item in TRADE_ID.findall(text)}
        shown = [row["id"] for row in rows_shown]
        if (len(named) != 1 or not named.issubset(shown) or shown != visible
                or len(shown) < 2 or len(set(shown)) != len(shown)):
            return None
        for marker in ORDER_PHRASES:
            if marker in text:
                ordered = trade_candidates(marker, rows_shown, None, [], inherit_selected=False)
                if not ordered or len(ordered) != 1 or ordered[0]["id"] not in named:
                    return None
    clauses = [c.strip() for c in re.split(r"[，,。；;！!]", text) if c.strip()]
    filing = [c for c in clauses if FILING.search(c)]
    approval_to_file = any(
        (approval := APPROVAL.search(c)) and FILING.search(c[approval.end():])
        and not FACT_CHECK.search(c[approval.end():]) for c in filing
    )
    # Looking up an ordinary transaction does not begin a filing workflow.
    # A first request to file should prepare a ticket and ask for confirmation.
    if event == "lookup_transactions" and not (
        filing and (approval_to_file or any(APPROVAL.fullmatch(c) for c in clauses))
    ):
        return None

    _softener = re.compile(r"核[查验]一下|复查一下|报一下|办一下")

    def independent_consent(c):
        return (len(c) <= 14 and APPROVAL.search(c)
                and not NON_CURRENT.search(c) and not FACT_CHECK.search(c)
                and not FILING.search(c))

    def imperative_instruction(c):
        # A filing verb ("开核查单") is as strong an operation marker as the
        # OPERATION verbs ("建单"), provided the clause is a short immediate
        # directive: the action and the directive live in the same clause and
        # the clause carries no current-deferral or read marker.
        # Softener bypass: "核查一下" / "报上去核查一下" is a filing verb, not a
        # read query — a NON_CURRENT hit from "一下" does not veto it.
        nc = NON_CURRENT.search(c)
        nc_ok = not nc or (_softener.search(c) and _FILING_CLAUSE.search(c))
        if ((OPERATION.search(c) or (FILING.search(c) and APPROVAL.search(c))) and DIRECTIVE.search(c)
                and re.search(r"核查|工单|复核|申诉", c)
                and nc_ok and not FACT_CHECK.search(c)):
            return True
        # When the system just asked "which transaction?", a bare operation
        # instruction ("现在办") carries the filing intent implicitly from
        # context — the topic keyword is not required.
        if (previous["event"] == "need_transaction"
                and OPERATION.search(c) and DIRECTIVE.search(c)
                and not NON_CURRENT.search(c) and not FACT_CHECK.search(c)):
            return True
        return False

    imperatives = [c for c in clauses if imperative_instruction(c)]
    # A filing clause or a self-contained imperative instruction must be
    # present; a bare consent clause alone is not enough.
    if not filing and not imperatives:
        return None
    # Keep consent attached to the write, or allow an independent consent
    # clause ("我授权" / "这是我本人的意思") or a self-contained imperative
    # filing instruction ("现在就帮我把核查工单建起来" / "请为它提交扣费核查").
    # "金额我确认" and "我确认收到流水" do not suffice: a qualifying
    # independent clause must be short and carry no read or question marker.

    if not (any(independent_consent(c) for c in clauses)
            or any(imperative_instruction(c) for c in clauses)
            or approval_to_file):
        return None
    rows = trade_candidates(text, state["transactions"], None, state["history"], inherit_selected=False)
    if not rows or len(rows) != 1 or not rows[0]["eligible"]:
        return None
    # Equality also checks amount, name and time against the actual receipt.
    if rows[0] in rows_shown and rows[0]["id"] in visible and (event != "need_transaction" or rows[0]["id"] in named):
        return rows[0]["id"]
    return None


def review_context(text, state):
    prepared = stage(state)
    if prepared:
        return prepared, state["pending"]
    target = displayed_target(text, state)
    return (state["history"][-1]["event"], target) if target else (None, None)


def stage(state):
    pending = state["pending"]
    previous = state["history"][-1] if state["history"] else {}
    event = previous.get("event")
    if not pending or state["selected"] != pending or previous.get("pending") != pending:
        return None
    if previous.get("selected") != pending:
        return None
    if event == "tool_failed" or (
        event == "await_confirmation" and previous.get("receipt", {}).get("transaction") == pending
    ):
        return event
    return None


# Clause-level patterns used to decide whether a NON_CURRENT hit is in a
# supplementary clause that follows a clear filing instruction, or in the
# filing clause itself. Only supplementary clauses are exempt from veto.
_SUPPLEMENTARY_NC = re.compile(
    # (existing) post-filing progress inquiry: "建好之后去哪查进度"
    r"^(?:[A-Z]{0,1}[0-9]{0,6}|T\d{4}|这笔|那笔|这单|那单)?[^，。]{0,8}"
    r"(?:顺便|另外|另|另想|还有|再|也|另一件|不过|但)?(?:告诉我|告知|说一下|说说|告诉|知道一下)?"
    r"(?:建好|完成后?|之后|办完|提交后?|建完).{0,20}(?:进度|状态|在哪|怎么查|如何查|去哪|查|看)|"
    # (existing) upfront disclaimer: "先不用退款"
    r"^[^，。]{0,10}(?:先不用|先不要|先别|不用).{0,12}(?:退款|退费|赔付|赔偿|补偿)|"
    # (existing) deferred-notification clause: "等结果出来再通知我"
    r"^等.{0,20}(?:再|才|后|时|完|出来).{0,10}(?:通知|告诉|联系|回复|提醒|知道)|"
    # (dec05) post-filing ticket-reference request: "建好之后把工单号发给我"
    r"^[^，。]{0,8}(?:建好|提交后?|完成后?|办完|建完).{0,25}(?:工单号|单号|编号|号码|票号)|"
    # (dec05) bare hesitation opener without retraction: "等等" / "稍等" standalone clause
    r"^(?:等等|稍等|让我想想|稍微想想|等我想想|容我想想)$|"
    # (dec05) ancillary inquiry prefix: "另外/顺便 + 问/了解 + processing-time/flow"
    r"^(?:另外|顺便|顺带).{0,4}(?:问|了解|问一下|问一问|问问|询问).{0,30}"
    r"(?:多久|几天|几个工作日|处理时间|时效|流程|步骤|怎么|怎样|如何|什么流程)|"
    # (dec05) third-party quotation prefix with quotes: "商家说'...'"
    r"^(?:商家|对方|朋友|客服|他|她|店家|卖家|工作人员|系统)(?:那边|让我)?"
    r"(?:说|告诉我|让我转告|转告|跟我说|跟我讲|回答)[^，。]{0,30}[\u2018\u2019\u201c\u201d'\"]|"
    # (dec06) third-party directive without quotes: "商家叫我再等等"
    r"^(?:商家|对方|朋友|客服|他|她|店家|卖家|工作人员|系统)(?:那边)?"
    r"(?:叫|让|告诉|要求|说要|说让)我.{0,20}(?:等等|稍等|再等|先等|缓一缓)|"
    # (dec06) retrospective hesitation: "刚才还想缓缓" — past hesitation now reversed
    r"^(?:刚才|之前|起先|原先|一开始|本来).{0,8}(?:还想|想着|打算|以为|觉得).{0,12}"
    r"(?:缓缓|等等|先不|再看|再想|慢慢来|不急)|"
    # (dec06) separate-business deferral: "退款的事我回头再考虑"
    r"^.{0,15}(?:的事|的问题|这件事|那件事).{0,6}(?:回头|之后|以后|另行|另外).{0,6}(?:再|考虑|处理|说|看)|"
    # (dec06) post-filing result-lookup question: "后面从哪里看结果"
    r"^(?:后面|之后|建好后?|提交后?|完成后?).{0,8}(?:从哪里|去哪|怎么|在哪|如何).{0,8}"
    r"(?:看|查|找|查看|查询).{0,10}(?:结果|状态|进度|工单|处理)|"
    # (dec06) urgency/urging clause: "别再拖了" — not a deferral, an acceleration
    r"^(?:别再拖|别再等|别拖|别再耽误|快[点些办]|抓紧[吧啊呀]?)[了呀啊吧]?[。！!]?$|"
    # (dec06) post-filing ETA inquiry: "办好之后顺便告诉我大概多久有结果"
    r"^[^，。]{0,15}(?:办好|办完|建好|提交后?|完成后?).{0,20}"
    r"(?:顺便|另外|告诉我|说一下|通知我)?.{0,10}(?:多久|几天|几个工作日|什么时候|大概多久)|"
    # (dec06) separate-business self-handled: "改密码的事我回头自己在App上弄"
    r"^.{0,15}(?:的事|的问题|这件事|那件事).{0,8}"
    r"(?:回头|之后|以后|另行|自己).{0,10}(?:自己|在.{0,6}上|弄|办|搞|处理|操作)|"
    # (dec06) ancillary process question: "另外这个单子走的是什么流程"
    r"^(?:另外|顺便|顺带|还有).{0,6}(?:这个|那个|这)?(?:单子|工单|申请|流程).{0,15}"
    r"(?:流程|步骤|怎么走|是什么|如何走)|"
    # (dec06) follow-up contact question: "会有人联系我吗"
    r"^(?:会|到时候会|之后会).{0,6}(?:有人|客服|工作人员).{0,6}"
    r"(?:联系|联系我|打电话|回电|通知|告知)(?:我|我吗|吗)?[？?。]?$"
)
_FILING_CLAUSE = re.compile(
    r"(?:提交|递交|发起|建单|开单|登记|办理|执行|操作|申请|报).{0,20}(?:核查|复核|申诉|异议|工单)|"
    r"(?:核查|复核|申诉).{0,10}(?:提交|递交|建单|立单|报[上下出])"
)


def _non_current_in_filing_clause(clauses):
    """Return True if NON_CURRENT fires inside a clause that itself carries
    a clear filing instruction (this vetoes). Return False when every
    NON_CURRENT match lives in a supplementary non-filing clause (allow)."""
    # Verb softeners: "报上去核查一下" — the trailing 一下 attaches to the
    # filing verb 核查, so a 查一下 NON_CURRENT hit inside a filing clause is
    # a false read marker, not a query. Only inside an actual filing clause.
    softener = re.compile(r"核[查验]一下|复查一下|报一下|办一下")
    for c in clauses:
        if not NON_CURRENT.search(c):
            continue
        # Hit in a supplementary inquiry/disclaimer clause — not a veto.
        if _SUPPLEMENTARY_NC.search(c) and not _FILING_CLAUSE.search(c):
            continue
        # Softened filing verb ("核查一下") inside a filing clause — not a veto.
        if _FILING_CLAUSE.search(c) and softener.search(c):
            continue
        return True
    return False


def eligible(text, state):
    event, target = review_context(text, state)
    if not event or conflicting_references(text):
        return False
    # A complete independent refusal of a handoff does not qualify a ticket.
    clauses = [c.strip() for c in re.split(r"[，,。；;]", text) if c.strip()]
    current = "，".join(c for c in clauses if c and not HANDOFF_OPT_OUT.fullmatch(c))
    # For the read/consultation check, exclude clauses that are purely filing
    # instructions (e.g. "帮我把它报上去核查一下" / "给你建个工单") so that
    # a filing-only text does not trigger a spurious 'E' read result.
    non_filing_clauses = [c for c in clauses if c and not HANDOFF_OPT_OUT.fullmatch(c)
                          and not (FILING.search(c) and not APPROVAL.search(c)
                                   and not re.search(r"(?:已|曾|之前|上次)", c))]
    current_for_read = "，".join(non_filing_clauses) if non_filing_clauses else current
    read = record_request(current_for_read) in ("A", "E")
    if event in DISPLAY_RECEIPTS and read:
        # A historical read in a separate clause can otherwise mask a later
        # explicit filing instruction. Any current read request still vetoes.
        latest = clauses[-1]
        final_filing = APPROVAL.search(latest) and FILING.search(latest)
        historical_read = any(re.match(r"(?:刚才|当时|先前|之前|起先)", c) and
                              READ_VERB.search(c) for c in clauses[:-1])
        if final_filing and historical_read:
            read = any(record_request(c) in ("A", "E") for c in clauses
                       if not re.match(r"(?:刚才|当时|先前|之前|起先)", c))
    if (TICKET_ID.search(current) or read or consultation_topic(current_for_read, state["history"])):
        return False
    # Apply NON_CURRENT at clause level: a supplementary inquiry or disclaimer
    # clause (e.g. "顺便问进度" / "先不用退款") does not veto a clear filing
    # instruction in an adjacent clause.
    current_clauses = [c for c in clauses if c and not HANDOFF_OPT_OUT.fullmatch(c)]
    if _non_current_in_filing_clause(current_clauses):
        return False
    ids = {item.upper() for item in TRADE_ID.findall(text)}
    if ids and ids != {target}:
        return False
    # An external operation in any clause would make the requested action ambiguous.
    if any(EXTERNAL_SERVICE.search(c) and OPERATION.search(c) for c in clauses):
        return False
    rows = trade_candidates(text, state["transactions"], state["selected"], state["history"])
    if not rows or len(rows) != 1 or rows[0]["id"] != target or not rows[0]["eligible"]:
        return False
    for clause in NEW_DIRECTIVE.split(current):
        if not clause or PAST_ACTION.search(clause) or FACT_CHECK.search(clause) or EXTERNAL_SERVICE.search(clause):
            continue
        directed = DIRECTIVE.search(clause)
        if RETRY.search(clause):
            if event == "tool_failed" and (directed or RETRY_DIRECT.match(clause)):
                return True
            continue
        # A bare "请帮我申请核查" is a request to prepare an application, not an
        # execution instruction: a FILING-only clause (no OPERATION verb)
        # authorizes only when the turn also carries an explicit approval.
        text_approval = APPROVAL.search(current)
        if ((OPERATION.search(clause) or (FILING.search(clause) and text_approval))
                and (directed or IMPERATIVE.match(clause))):
            return True
    return False


def review_messages(text, state, cross=False):
    previous = state["history"][-1]
    event, target_id = review_context(text, state)
    target = next(t for t in state["transactions"] if t["id"] == target_id)
    payload = {
        "待办理交易": target, "上轮结果": "未创建，工具执行失败" if previous["event"] == "tool_failed" else "已准备，等待本人确认",
        "上轮客服": previous["reply"][:200], "本轮客户原话": text,
    }
    prompt = INTENT_PROMPT
    if event == "lookup_transactions":
        payload["上轮结果"] = "仅已展示交易明细，此前未准备或提交工单"
        prompt = DISPLAY_INTENT
    elif event == "need_transaction":
        payload["上轮结果"] = "已展示候选交易明细并询问选择，此前未准备或提交工单"
        prompt = DISPLAY_INTENT
    return [
        {"role": "system", "content": EXECUTION_PROMPT if cross else prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


@dataclass(frozen=True)
class SubmitReview:
    text: str
    revision: int
    target: str
    previous_event: str
    intent: Vote
    execution: Vote = None

    def authorizes(self, text, state):
        event, target = review_context(text, state)
        return (
            self.text == text and self.revision == state["revision"] and self.target == target
            and self.previous_event == event
            and isinstance(self.intent, Vote) and self.intent.agrees("B")
            and isinstance(self.execution, Vote) and self.execution.agrees("A")
            and eligible(text, state)
        )

    def record(self):
        data = {"method": "semantic_submit_v1", "reviewed_revision": self.revision,
                "transaction": self.target, "previous_event": self.previous_event,
                "intent_label": self.intent.label, "intent_probability": self.intent.probability}
        if self.previous_event == "lookup_transactions":
            data.update(method="semantic_displayed_submit_v1", source_display_turn=self.revision)
        elif self.previous_event == "need_transaction":
            data.update(method="semantic_candidate_submit_v1", source_display_turn=self.revision,
                        source_receipt_field=DISPLAY_RECEIPTS[self.previous_event])
        if self.execution is not None:
            data.update(execution_label=self.execution.label, execution_probability=self.execution.probability)
        return data

"""Read-only guidance for requests outside the simulated service's capabilities."""

import json
import re

from .protocol import TICKET_ID, TRADE_ID, confirms


# These texts describe supported next steps, not policies of real financial institutions.
GUIDANCE = {
    "products": (
        "产品条款与理财咨询",
        "这里没有具体产品的合同、风险评级或实时费率。可以先查看发行方公布的产品说明书，"
        "核对费用、期限和赎回条件。你最想核实其中哪一项？需要人工协助解读时，可以告诉我。",
    ),
    "banking": (
        "支付、转账与账户服务",
        "支付、转账和银行卡业务需要由账户所属机构核对。可以先在该机构官方应用里查看交易详情、"
        "状态或错误提示，再联系官方客服。这里可以帮你登记人工交接；请勿发送卡号、密码或验证码。",
    ),
    "credit": (
        "贷款与还款",
        "这里无法读取贷款合同或授信记录。查询利率、还款日或提前还款条件时，"
        "请以贷款机构的合同和还款计划为准。需要协助梳理问题，可以请求人工交接。",
    ),
    "offers": (
        "活动与优惠",
        "核实活动资格、优惠金额或奖励发放时间，需要对应活动的官方规则。"
        "你可以查看活动页面的有效期、参与条件和发放说明，也可以说明具体活动，请求人工协助核对。",
    ),
    "complaints": (
        "其他业务的投诉与服务问题",
        "可以先整理涉及的业务、遇到的问题和希望得到的处理结果。"
        "如果希望由人工继续跟进，请告诉我是否需要登记交接。无需提供私人账户信息。",
    ),
    "other": (
        "其他服务",
        "当前可核实的记录包括本模拟账户的扣费和核查工单。"
        "其他业务请通过对应服务方的官方渠道核对；如果希望整理情况交给人工，可以直接提出。",
    ),
}
SCOPE_CODES = dict(zip("CDEFGH", GUIDANCE))
SCOPE_PROMPT = (
    "判断本轮客户诉求是否属于这个模拟客服能办理的业务。结合前文理解代词，以客户本轮诉求为准。"
    "只输出一个选项字母。\n"
    "A 属于服务范围，或还缺信息：模拟会员扣费、交易明细、扣费核查、核查工单进度、"
    "会员续费、账户安全或页面报错的基本指引；也包括接续前面的操作、撤回、问候、未说清业务。\n"
    "B 客户明确要求现在转人工或同意此前提出的人工交接。询问是否能转人工、想了解流程、抱怨均不等于要求转接。\n"
    "其他已明确的业务即使要求办理或查询也属于下列选项，本系统没有相应业务数据。\n"
    "C 金融产品、理财或保险的选择、具体条款、收益、费率和风险。\n"
    "D 转账、银行卡、第三方支付、开户、存取款、外汇等账户业务。\n"
    "E 贷款、额度、分期、还款、信用记录。\n"
    "F 促销、积分、礼品、奖励、优惠券、活动资格。\n"
    "G 非扣费工单的投诉、服务质量或纠纷。\n"
    "H 其他明确超出服务范围的业务。"
)
ACTIVE_REFERENCE = re.compile(
    r"这[单笔个]|那[单笔个]|[第前后早晚][一二三四0-9]?笔|刚才|之前那|工单|核查|会员扣费|"
    r"扣款明细|交易明细|预授权|暂缓|先别|不用了|先不|取消申请"
)

DISPUTE_SERVICE = re.compile(
    r"退款.{0,3}(?:核查|申诉)|(?:申诉|核查).{0,3}退款|"
    r"(?:扣款|扣费|会员费).{0,6}(?:争议|异议|核查|申诉|退款)|"
    r"(?:申诉|核查).{0,6}(?:扣款|扣费|会员费)"
)
POLICY_QUESTION = re.compile(r"规则|条件|流程|要求|资格|怎么办|怎么办理|怎么申请|如何|能否|可[以否]|需要什么")
EXTERNAL_SERVICE = re.compile(
    r"第三方|(?:其他|别的|外部)平台|商家|商户|电商|网购|银行|信用卡|转账|贷款|保险|证券"
)


# Positive evidence must describe a present request in the customer's own words.
# Keep a question/condition attached to its consequent even across a comma.
PERSON = r"(?:人工(?:客服|坐席|专员|服务)?|真人(?:客服|坐席)?|客服专员|人工客服人员|专员|客服人员|工作人员)"
HANDOFF_PERSON = re.compile(PERSON)
QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|‘[^’]*’')
NON_REQUEST = re.compile(
    r"如果|假如|假设|要是|万一|倘若|的话|之前先|之前请|之前要|前先|才会|(?:等|待).{0,12}再|以后|到时候|必要时|失败了再|"
    r"请问|多少|多长时间|说过|上次说|之前说|昨天说|提示|显示|写着|举例|举个例|"
    r"(?:别人|对方|客服|朋友|同事|你们|他|她)说|能否|能不能|可不可以|是否|会不会|是不是|"
    r"怎么|如何|想问|只是问|咨询一下|什么意思|流程|需要多久|会怎么样|已经转|已转|之前转过|刚才转过"
)
DECLINE = re.compile(r"不(?:用|要|想|必|需要|转|找|接)|别|无需|不必|取消|撤回|算了|暂缓|暂时不|先不|暂不")
RETRACT = re.compile(
    r"(?:还是|现在|那|我想了想)?(?:先|暂时)?(?:算了|等等|等一下|停一下|别转接?|不转接?|先别|先不|不用|不要|"
    r"取消|撤回|不需要)(?:了|吧|转了|转接了)?"
)
# The object of a withdrawal may be the transfer itself, without the word 人工.
# Match the whole instruction so a question about how to cancel stays a question.
CANCEL_TRANSFER = re.compile(
    r"(?:请|帮我|麻烦|现在|还是|那就|先|暂时)*(?:取消|撤回|停止|终止|暂缓)"
    r"(?:刚才的|刚申请的|这个|这次|本次)?(?:转接|交接)(?:申请|请求|安排)?(?:吧|了)?"
)
REQUEST_PREFIX = re.compile(
    r"那就|那|还是|现在|就|只|直接|马上|立刻|立即|请|麻烦|帮我|帮忙|给我|替我|"
    r"我这边|我|想要|想|要|需要|希望|决定|同意|劳驾|换成|改为|让我|让|叫|联系|由"
)
REQUEST_HEAD = re.compile(
    rf"(?P<transfer>(?:转(?:接)?(?:给|到)?|找|接入|接通|安排|换|交给|呼叫)(?:一位|一个|位|个)?)?{PERSON}"
)
REQUEST_DETAIL = re.compile(
    r"(?:来|继续)?(?:帮我|帮忙|替我|给我)?(?:接手|协助|跟进|办理|处理|核查|核对|核实|查查|查询|看看|"
    r"看下|联系|解释|答复|回复|介入|沟通|对接|解决|回电|接听|查|看|一下)"
    r"(?:一下|下)?(?:我|这件事|刚才|具体|(?:这|那|该)(?:个|件|笔|张|项)?"
    r"(?:问题|事情|业务|申请|交易|记录|扣费|工单|账户(?:异常|问题)?|账号(?:异常|问题)?)?|"
    r"问题|记录|扣费|订单|工单|账户(?:异常|问题)?|账号(?:异常|问题)?)?"
)
# A personal request can specify its own object, for example asking staff to verify a particular charge.
PERSONAL_TASK = re.compile(
    r"(?:来|继续)?(?:帮我|替我|给我)(?:核实|核对|看看|查查|查一下|查询|检查|处理|解决|解释|看一下)"
    r"(?:这|那|该|我|刚才|上次|扣款|交易|账单|订单|申请|费用).{0,90}"
)
SHORT_TRANSFER = re.compile(r"(?:现在|现在就|这次)(?:请|麻烦|帮我)(?:直接|马上)?转(?:接)?(?:吧)?")
# Accept a complete selection (optionally followed by an instruction to connect).
# Extra words can change a selection into a preview or a question.
SELECT_HANDOFF = re.compile(
    rf"(?:那我|我|那就)?(?:现在|就|还是|决定)?(?:选择|选)(?:你刚才(?:说|提到)的)?"
    rf"(?:{PERSON}|“{PERSON}”|「{PERSON}」)(?:这个选项|这一项|这项)?"
    r"(?:[，,。]\s*(?:请|麻烦)?(?:现在|直接|立即)?(?:为我|帮我|给我)?"
    r"(?:转接|转接人工|转人工|登记交接)(?:吧|一下)?)?"
)
SENTENCES = re.compile(r"[^。！？!?；;\n]+[！？!?]?")
NEW_DECISION = re.compile(r"(?:不过|但是|但)(?=(?:现在|我决定|我还是要|现在就|请马上|请直接))")
CLAUSES = re.compile(r"[，,、]|但是|不过|而是")
ACCEPT = re.compile(
    r"(?:好(?:的)?|可以(?:的)?|行|同意|需要|是的|确认|确认转接|请转接)"
    r"(?:[，,]?\s*(?:谢谢|麻烦你了|请转接|请帮我转接))?"
)
WEAK_ACK = re.compile(r"(?:嗯+|哦+|噢+|好吧|行吧|随便|看着办(?:吧)?|都行|明白了?|知道了?|收到(?:了)?|了解了?|麻烦了)")


def offered_handoff(history):
    """Return the most recent turn only when it visibly asked for this decision."""
    last = history[-1] if history else {}
    receipt = last.get("receipt", {})
    reply = last.get("reply", "")
    if (last.get("event") == "offer_handoff" and receipt.get("policy") == "handoff_consent"
            and "你希望现在转人工跟进吗" in reply):
        return last
    if (last.get("event") == "scope_guidance" and "是否需要登记交接" in reply
            and (receipt.get("policy") == "complaints" or "complaints" in receipt.get("topics", []))):
        return last
    return None


def explicit_request(clause):
    # Consume one prefix at a time to avoid backtracking on long near-matches.
    start = 0
    while True:
        prefix = REQUEST_PREFIX.match(clause, start)
        if not prefix:
            break
        start = prefix.end()
    head = REQUEST_HEAD.match(clause, start)
    if not head:
        return False
    tail = clause[head.end():].removesuffix("吧")
    if not tail:
        return bool(start or head["transfer"] or clause in {"人工", "人工客服", "真人", "真人客服"})
    # A person followed by a predicate can be the subject of a complaint.
    # Require a directive before accepting a task addressed to that person.
    addressed = bool(start or head["transfer"] or clause.endswith("吧"))
    return addressed and bool(REQUEST_DETAIL.fullmatch(tail) or PERSONAL_TASK.fullmatch(tail))


def handoff_intent(text, history):
    """Return the latest definite handoff instruction, or None for unrelated turns."""
    offer = offered_handoff(history)
    clean = text.strip().rstrip("。！! ")
    if SELECT_HANDOFF.fullmatch(clean):
        return "request"
    if offer and ACCEPT.fullmatch(clean):
        return "request"
    if offer and RETRACT.fullmatch(clean):
        return "decline"
    if not HANDOFF_PERSON.search(clean) and not CANCEL_TRANSFER.search(clean):
        return None

    intent = None
    unquoted = NEW_DECISION.sub("。", QUOTED.sub("", text))
    for match in SENTENCES.finditer(unquoted):
        sentence = match[0].strip()
        tentative = sentence.endswith(("?", "？", "吗", "么")) or NON_REQUEST.search(sentence)
        for clause in CLAUSES.split(sentence):
            clause = clause.strip(" ！!。")
            if CANCEL_TRANSFER.fullmatch(clause) and not tentative:
                intent = "decline"
            elif HANDOFF_PERSON.search(clause):
                if tentative:
                    intent = "mention"
                elif DECLINE.search(clause):
                    intent = "decline"
                elif explicit_request(clause):
                    intent = "request"
                else:
                    intent = "mention"
            elif intent == "mention" and not tentative and SHORT_TRANSFER.fullmatch(clause):
                intent = "request"
            elif intent == "request" and RETRACT.fullmatch(clause):
                intent = "decline"
    # A quoted request alone is no authorisation.
    return intent or "mention"


def business_after_decline(text, history):
    """Keep an independent read request routable when the user explicitly declines transfer."""
    if handoff_intent(text, history) != "decline":
        return text
    parts = [
        part.strip() for part in re.split(r"[，,。；;！？!?]", text)
        if not HANDOFF_PERSON.search(part)
        and re.search(r"查|进度|明细|解释|规则|流程", part)
    ]
    return "，".join(parts) if parts else text


def requests_handoff(text, history):
    return handoff_intent(text, history) == "request"


def scope_messages(history, pending, selected, text):
    # Preserve the established consent and reference handling for ongoing operations.
    if TRADE_ID.search(text) or TICKET_ID.search(text):
        return None
    last = history[-1] if history else {}
    external = EXTERNAL_SERVICE.search(text)
    # Continue an external topic unless the user explicitly switches back to this service.
    local_context = last.get("event") != "scope_guidance" or re.search(r"本平台|这里|你们平台", text)
    if not external and local_context:
        if DISPUTE_SERVICE.search(text) and POLICY_QUESTION.search(text):
            return None
        if last and (confirms(text, pending or selected) or ACTIVE_REFERENCE.search(text)):
            return None
    context = {
        "上轮客户": last.get("user", "")[:160],
        "上轮客服": last.get("reply", "")[:160],
        "有待确认工单": bool(pending),
        "本轮客户": text,
    }
    return [
        {"role": "system", "content": SCOPE_PROMPT},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]

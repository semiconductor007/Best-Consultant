"""A deterministic, read-only choice of the primary communication move for one turn.

The returned plan contains only fixed vocabulary. Call select_strategy on the
same customer message, pre-turn state and completed event to audit the decision.
"""

import re
from dataclasses import dataclass

from .courtesy import ACK, GOODBYE, THANKS
from .guidance import FIELD_STEPS
from .dialogue_state import derive_context

# Published RoleCS/CSConv Chinese labels, verified against the training corpus.
STRATEGY_LABELS = {
    "GT": "策略1 礼貌问候", "PR": "策略4 细化问题", "EM": "策略5 情感管理",
    "PS": "策略6 提供建议", "ID": "策略7 信息传达", "FR": "策略9 反馈请求",
    "AC": "策略11 感谢与告别",
}

@dataclass(frozen=True)
class Strategy:
    code: str       # A CSC communication strategy, or "delegate" for the G renderer.
    move: str       # Determines which wording the renderer may use.
    detail: str = ""   # A fixed glossary key or diagnostic slot; never a customer value.


MEANING = re.compile(r"什么意思|啥意思|是什么意思|什么叫|什么是|指的是|指什么|是什么含义|怎么理解|解释一下|代表什么")
DOCUMENT = re.compile(r"合同|保单副本|协议副本|签约文件|签署文件")
DELIVERY = re.compile(r"快递|物流|包裹|运单|揽收|寄件|发货|发件|签收|配送|催件")
TECH = re.compile(r"报错|错误(?:码|代码)|闪退|黑屏|白屏|加载失败|超时|进不去|打不开|无响应|崩溃|卡死|频繁掉线|网络中断")
TRANSFER_DOCUMENT = re.compile(
    r"发给|发一份|寄给|重发|补发|发送|发我|发到|下载|导出|打印|拿到|要一份|调取|没收到|"
    r"(?:(?:我|我们)(?:现在|今天|马上|尽快)?(?:就)?(?:想要|需要|要)|请提供|请给我)(?:这份|那份|一份|一套|该份|这套|该笔|本次)?"
    r"(?:已经签署的|已签的|签好的)?(?:合同|保单副本|协议副本|签约文件)(?:副本|原件|文件)?(?=[。！!？，,？;；\s]|$)|"
    r"给我.{0,4}(?:合同|副本)|(?:合同|文件|副本).{0,6}(?:发来|寄出|何时发|什么时候发|还没到)|"
    r"(?:合同|协议|文件|副本|原件)(?:文件|副本)?(?:我)?(?:还|一直|至今|到现在)?没(?:有)?(?:看|见)到(?:[，,。！？?\s]|$)|"
    r"(?:还没|没能|一直没)(?:看|见)到(?:这份|那份)?(?:合同|签约文件|副本|原件)|"
    r"(?:尽快|赶紧|什么时候能|何时能)(?:发|寄|提供|给)给?我(?:[，,。！？?\s]|$)"
)
DECLINES_DOCUMENT = re.compile(r"(?:不要|先别|不需要|不用|取消|拒绝).{0,8}(?:发|寄|下载|导出|打印|调取)")
MOVED = re.compile(r"已(?:经)?(?:发出|发货|取件|揽收|运输)|正在运输|运输中|在途")
AWAITING = re.compile(r"待发货|待揽收|未发货|还[没未](?:有)?发货")
ARRIVED = re.compile(r"显示.{0,3}(?:已签收|已送达)|已签收.{0,6}(?:没|未)收到")
STATUS = re.compile(r"状态|进度|到哪|催|没收到|没[有]?到|没[有]?寄|还[没有]+|什么时候|何时|多久|几天|发货|揽收|更新|寄出|送达|签收|停在")
ATTEMPT = re.compile(r"(?:已[经]?|刚|也|我|都|全部|反复)(?:.{0,6})(?:试过|尝试过|重装[了过]|重启[了过]|换过|重新登录了)|(?:重装|重启|换网|换网络|刷新|重新登录)(?:了|过|后.{0,4}(?:仍|还))|(?:都|全)试了")
UNTRIED = re.compile(r"(?:没(?:有)?|还没|未|如果|假如|要是|需要|是否|建议|可不可以).{0,9}(?:试过|试了|重装|重启|换网|刷新|尝试)")
FRUSTRATED = re.compile(r"很着急|急[着用需]|太慢了|急死|太烦|太气|受不了|急用|一直拖|着急|已经等了")
PARTIALLY_FIXED = re.compile(r"现在能(?:打开|进去|登录)了|页面能打开了|能进去了|能登录了")
HAS_MORE = re.compile(r"不过|但是|还是|仍然|可.{0,2}(?:是|还)|没有|不行|失败|报错|[?？]")
CONTEXTUAL = re.compile(r"^(?:这|那|还|我(?:已经|已|也|都|刚|急|试|还是|现在|说)|刚|都|全|已经|试过|重[启装]|还是|又|可以|没有|现在|刚才|仍|显示|怎么|能|何时|什么时候|然后|邮件|邮箱|提示|页面|安卓|苹果|好|嗯)")
SWITCH = re.compile(r"另外|换个问题|换个话题|另一个|再问|先不说|我想问的是")
OUTSIDE = re.compile(r"退款|转账|积分|股票|基金|扣费|贷款额度|信用卡|保险理赔")
ADVICE = {"clarify", "policy", "scope_guidance"}
CONSENT_CONTEXT = {"await_confirmation", "need_transaction", "offer_handoff", "tool_failed"}
WORDS = re.compile(r"[\s，,。！!、；;～~]+")
CLOSING = re.compile(rf"(?:{THANKS}|{ACK}|{GOODBYE})+")

# These definitions use no provider-specific terms, timing or account data.
# Where the service already has a verified definition, use the same excerpt.
DEFINITIONS = {
    "installment": (r"分期(?!费|利|手续费|还款日|付款日)", FIELD_STEPS["installment"]["meaning"]),
    "prepayment": (r"提前还款(?!费|日|违约金)", FIELD_STEPS["prepay"]["meaning"]),
    "redemption": (r"赎回(?!费|率|金额|份额|日|手续费)", FIELD_STEPS["redemption"]["meaning"]),
    "waybill": (r"运单号|物流单号", "运单号是承运方用来识别一票包裹的编号，可以在订单的物流详情里用它核对配送记录。"),
    "pickup": (r"待揽收", "“待揽收”通常表示已生成寄件信息，物流记录还没显示承运方接到包裹。可以向发件方核对交寄时间。"),
    "timeout": (r"连接超时|请求超时|网络超时", "“超时”表示这次请求在等待时间内没有收到响应。若涉及支付或提交申请，先核实原记录再决定是否重试。"),
    "receipt": (r"电子回单", "电子回单是交易办理记录的电子凭证。查看回单上的处理状态，才能判断这笔业务到了哪个环节。"),
}


REFINEMENTS = {
    "ticket": (r"工单|受理号", "你想确认之前的申请有没有登记，还是想知道已有工单处理到了哪一步？"),
    "refund": (r"退款|退费|退钱", "你已经在订单里看到退款记录了，还是想先了解怎么申请退款？"),
    "transfer": (r"收款|转账|汇款", "付款方显示交易失败，还是显示已扣款、收款方却没收到？"),
    "loan": (r"还款|分期|贷款|借款", "你是在办理前想了解条件，还是已经有一笔借款，需要核对账单上的某一项？"),
    "membership": (r"会员|续费", "你是想关闭后续续费，还是想核对已经扣掉的那一笔？"),
    "debit": (r"扣款|扣费|账单", "这笔扣款是商户名称对不上、金额不符，还是出现了重复记录？"),
    "promotion": (r"积分|优惠券|红包|返现|奖励", "是没有找到这项权益，还是能看到它、在领取或使用时遇到了问题？"),
    "delivery": (r"快递|包裹|物流|发货", "你想确认商户有没有发货，还是包裹发出后物流记录一直没有更新？"),
    "insurance": (r"理赔|保险", "你想核对保单条款，还是已经申请理赔、卡在某个环节？"),
    "card": (r"银行卡|补卡|挂失", "你想了解这张卡的办理流程，还是已经提交申请、需要核对处理状态？"),
}


def subject(text):
    if TECH.search(text) and not TRANSFER_DOCUMENT.search(text):
        return "technical"
    if DOCUMENT.search(text):
        return "document"
    if DELIVERY.search(text):
        return "delivery"
    if TECH.search(text):
        return "technical"
    return ""


def advisory_context(text, history):
    """Take at most two adjacent, compatible customer turns; never import an old action."""
    topic = subject(text)
    turns = [text]
    for previous in reversed(history[-2:]):
        if previous["event"] not in ADVICE or SWITCH.search(turns[0]):
            break
        if not topic and (not CONTEXTUAL.search(text) or OUTSIDE.search(text)):
            break
        old = previous["user"]
        previous_topic = subject(old)
        if topic and previous_topic and previous_topic != topic:
            break
        if OUTSIDE.search(old) and not previous_topic:
            break
        if not previous_topic and not CONTEXTUAL.search(old):
            break
        turns.insert(0, old)
        topic = topic or previous_topic
    return topic, turns


def meaning(text, history):
    if not MEANING.search(text):
        return None
    def matches(sentence):
        return [key for key, (pattern, _) in DEFINITIONS.items() if re.search(pattern, sentence)]
    found = matches(text)
    # A specific unknown term must never acquire the meaning of the previous topic.
    context = text
    if not found and re.fullmatch(r"(?:请问|那|这个|这|那个|它|这话|这个词|您说的|你说的|是|到底|又|的|提示|状态|什么意思|啥意思|是什么意思|怎么理解|指什么|代表什么|啊|呢|[？?。！!，,\s])+", text):
        if history and history[-1]["event"] in ADVICE:
            prior = history[-1]
            context = prior["user"]
            label = prior.get("receipt", {}).get("scope_label", "")
            found = matches(label) or matches(prior["user"])
    if not found and re.search(r"(?:错误码|错误代码|异常代码|故障码)\s*(?:为|是|[:：])?\s*[A-Za-z0-9]{2,}", context):
        return Strategy("ID", "unknown_error_code")
    return Strategy("ID", "define", found[0]) if len(found) == 1 else Strategy("PR", "clarify_term")


def _advisory_move(context, event):
    """Choose only a read-only next step supported by this episode's observations."""
    has, topic = context.has, context.topic
    if context.blocked:
        return ""
    if topic == "app_crash" and (has("triggered") or has("isolated")):
        if has("restart") or has("current_version") or has("isolated"):
            return "crash_isolated" if has("isolated") else "crash_after_attempt"
        return "crash_scope"
    if topic == "upload":
        if has("recovered"):
            return "check_submission"
        if has("alternate"):
            return "alternate_channel"
        if has("submit"):
            if has("tried_network") or has("tried_browser") or has("tried_private"):
                return "submit_after_attempt"
            return "preview_submitted" if has("preview") else "check_submission"
        if has("no_preview"):
            return "check_preview"
        if has("tried_private") or has("tried_browser") or has("tried_network") or context.stalled:
            return "report_upload"
        if has("format") or has("size"):
            return "file_checked" if has("button") and has("unresponsive") else "file_stage"
        if has("button") and (has("unresponsive") or has("no_message")):
            return "check_picker"
        if has("preview"):
            return "preview_ready"
        if has("browser"):
            return "browser_check"
        return "upload_step"
    if topic == "renewal" and context.goal == "stop_renewal":
        return {
            "app_store": "apple_subscription", "play_store": "play_subscription",
            "store": "store_subscription", "merchant": "merchant_subscription",
        }.get(context.value("channel"), "billing_channel")
    if topic == "renewal" and context.goal == "review_charge":
        return "review_charge"
    if topic in {"debit", "renewal"} and has("processing") and has("count"):
        return "pending_entry"
    if topic in {"debit", "renewal"} and has("count"):
        return "compare_entries" if not has("target") else "verify_entry"
    if topic == "refund" and has("merchant_done") and has("missing_credit"):
        return "refund_path"
    if topic == "transfer" and has("missing_credit"):
        if has("payer_done"):
            return "transfer_proof"
        if event == "clarify":
            return "payer_status"
    if topic == "application":
        if has("supplement"):
            return "missing_materials"
        if has("no_reference") or has("check_received"):
            return "check_acceptance"
    for subject_key, evidence, detail in (
        ("contact", "unavailable", "alternative_verification"),
        ("receipt", "no_export", "get_proof"),
        ("autopay", "funded", "check_collection"),
        ("records", "limited_period", "period_filter"),
    ):
        if topic == subject_key and has(evidence):
            return detail
    if context.stalled and context.previous_question == "generic":
        return "clarify_options"
    return ""


def select_strategy(text, state, result, context=None):
    event, receipt = result["event"], result["receipt"]
    previous = state["history"][-1] if state["history"] else {}
    if event in {"created", "existing_ticket"}:
        if not all(receipt.get(key) for key in ("id", "trade", "status")):
            return Strategy("ID", "missing_receipt")
        return Strategy("RI" if event == "created" else "ID", "service_verbatim")
    if event == "handoff":
        if not all(key in receipt for key in ("用户诉求", "已查情况", "待办")):
            return Strategy("ID", "missing_receipt")
        return Strategy("RI", "service_verbatim")
    if event == "acknowledged":
        if re.search(rf"{THANKS}|{GOODBYE}", text):
            return Strategy("AC", "close")
        return Strategy("AC", "service_verbatim")
    if event not in ADVICE:
        if event in {"lookup_transactions", "lookup_tickets"}:
            if not isinstance(receipt.get(event.removeprefix("lookup_")), list):
                return Strategy("ID", "missing_receipt")
        if event == "lookup_tickets":  # G may add a safe query hint to an empty result.
            return Strategy("ID", "baseline")
        return Strategy("PR" if event in CONSENT_CONTEXT - {"tool_failed"} else "ID", "service_verbatim")
    if state.get("pending") or state.get("selected") or previous.get("event") in CONSENT_CONTEXT:
        return Strategy("PR" if event == "clarify" else "ID", "service_verbatim")
    if receipt.get("topics") or re.search(r".{3}(?:另外|还想问|还想知道|同时想问|另一个问题).{3}", text):
        return Strategy("ID" if event != "clarify" else "PR", "service_verbatim")
    policy = receipt.get("policy", "")
    if event == "policy" and policy not in {"support", "scope"}:
        return Strategy("ID", "service_verbatim")

    # Keep qualifiers, evidence and the original handoff invitation together.
    # Only these named read-only channels can use the specialised wording below.
    if event == "scope_guidance" and policy not in {"other", "credit", "banking"}:
        return Strategy("delegate", "baseline")
    document_request = DOCUMENT.search(text) and TRANSFER_DOCUMENT.search(text) and not DECLINES_DOCUMENT.search(text)
    if event == "scope_guidance" and not document_request and ("loan_guide" in receipt or receipt.get("scope_qualifiers")):
        return Strategy("ID", "service_verbatim")

    definition = meaning(text, state["history"])
    if definition:
        return definition
    episode = context
    topic, turns = advisory_context(text, state["history"])
    context = "。".join(turns)
    if not re.search(r"但是|不过|[？?]", text) and re.search(r"(?:都解决了|全好了|彻底解决了|没有其他问题了?|没别的问题了?|下次再聊|再见|拜拜)[。！!\s]*$", text):
        return Strategy("AC", "close")
    if PARTIALLY_FIXED.search(text) and not HAS_MORE.search(text) and topic == "technical":
        return Strategy("FR", "check_recovery")
    if CLOSING.fullmatch(WORDS.sub("", text)):
        return Strategy("AC", "close")
    if event == "clarify" or policy in {"support", "scope", "other"}:
        if episode is None:
            episode = derive_context(text, state)
        detail = _advisory_move(episode, event)
        if detail:
            asks = detail in {"upload_step", "file_stage", "preview_ready", "clarify_options", "payer_status", "crash_scope"}
            return Strategy("EM" if episode.pressure else "PR" if asks else "PS", "context_step", detail)
    if topic == "document" and TRANSFER_DOCUMENT.search(context) and not DECLINES_DOCUMENT.search(text):
        move = "get_document"
    elif topic == "delivery" and STATUS.search(context) and not re.search(r"改.{0,3}地址|收货地址", context):
        if event == "scope_guidance" and policy != "other":
            return Strategy("ID", "service_verbatim")
        move = "track_delivery"
    elif topic == "technical" and (event == "clarify" or policy in {"support", "scope", "other"}):
        tried = any(ATTEMPT.search(line) and not UNTRIED.search(line) for line in turns)
        if tried:
            move = "after_attempt"
        else:
            move = "diagnose_error"
    else:
        if event == "clarify" and re.fullmatch(r"(?:你好|您好|嗨|哈喽|在吗)[呀啊哦，。？?！!～~\s]*", text):
            return Strategy("GT", "greet")
        if event == "clarify" and not topic:
            if FRUSTRATED.search(text):
                return Strategy("EM", "acknowledge_pressure")
            for key, (pattern, _) in REFINEMENTS.items():
                if re.search(pattern, text):
                    return Strategy("PR", "business_question", key)
        return Strategy("delegate", "baseline")

    if move in {"get_document", "track_delivery"}:
        status = ""
        if move == "track_delivery":
            if not re.search(r"如果|假如|要是|万一", text):
                status = "awaiting" if AWAITING.search(text) else "arrived" if ARRIVED.search(text) else "moving" if MOVED.search(text) else ""
        else:
            status = "mail" if re.search(r"邮箱|邮件|收件箱|垃圾箱|垃圾信", context) else ""
        return Strategy("EM" if FRUSTRATED.search(text) else "PS", move, status)
    trigger = re.search(r"(?:一打开|一进|刚打开|每次打开|每次进入|点击|点开|点了|提交).{0,8}(?:就|后|时)", context)
    message = re.search(r"(?:错误码|错误代码)(?:为|是|[\s:：])?[A-Za-z0-9]|(?:提示|显示).{0,2}[“「]|连接超时|加载失败|没有.{0,3}提示", context)
    if trigger and message:
        detail = "already_described" if re.search(r"每次|总是|偶[尔发]|有时|一直", context) else "trigger_and_message"
    elif trigger:
        detail = "trigger_known"
    elif re.search(r"(?:登录|签约|订单|结算|支付|注册|详情|确认|账单|个人资料|合同|申请|导出|上传)(?:的)?(?:页|步骤|环节)", context):
        detail = "screen_known"
    else:
        detail = "message_known" if message else ""
    advice = move == "after_attempt" or detail == "already_described"
    return Strategy("EM" if FRUSTRATED.search(text) else "PS" if advice else "PR", move, detail)

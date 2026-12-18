"""Recognise read-only questions about this simulator's documented procedures."""

import re


# A business subject alone (e.g. “核查”) is insufficient to infer an inquiry.
SUBJECTS = {
    "security": re.compile(r"账户安全|账号安全|盗刷|盗用|被盗|冒用|泄露|诈骗|可疑(?:登录|短信)|陌生(?:设备|登录)|密码|验证码|动态口令"),
    "support": re.compile(r"登录|页面.{0,5}(?:出错|异常|报错)|闪退"),
    "progress": re.compile(r"工单(?:号|编号|进度|状态)|(?<!核)查(?:询)?.{0,4}(?:进度|工单)"),
    "dispute": re.compile(r"核查|扣费|扣款|重复扣|申诉|退款|预授权"),
    "membership": re.compile(r"会员|续费"),
    "scope": re.compile(r"模拟(?:账户|客服)|本平台.{0,4}业务"),
}
RULE_TERM = re.compile(
    r"流程|步骤|条件|规定|规则|要求|资格|材料|凭证|依据|标准|限制|时限|时效|"
    r"(?:怎么|如何)(?:办理|申请|提交|查询|查|操作|处理|发起|申诉)|"
    r"(?:能否|能不能|可否|可不可以|是否可以|可以).{0,8}(?:申请|办理|申诉|查询|核查|退款|查进度)|"
    r"(?:申请|受理|办理|提交|查询|申诉|退款).{0,5}(?:可以吗|行吗)|"
    r"(?:是否|是不是|会不会|必须|需要).{0,7}(?:确认|退款|提交|提供)|"
    r"(?:肯定|一定|保证).{0,5}(?:能退|退款)|"
    r"(?:没有|没带|不记得|忘了|缺少).{0,5}工单(?:号|编号).{0,9}(?:查|可以|怎么办)"
)
DURATION = re.compile(r"多久|多长时间|(?:多少|几)(?:个)?(?:工作日|小时|天)(?![之以]?[前后])|时限|时效")
CONFLICT = re.compile(r"(?:规则|说明|流程|条款|规定).{0,14}(?:不一[样致]|冲突|矛盾)|以哪.{0,6}为准")
CURRENT_RESULT = re.compile(
    r"(?:处理|办|批|退|提交|受理)(?:好|完|过|下来|了没)|"
    r"到哪(?:里|了|一步)|(?:进度|状态)(?:如何|怎样|怎么样)|"
    r"(?:我(?:的|这笔|那笔)|这笔|那笔|这张|目前|现在|已经|还要等|还得等).{0,12}"
    r"(?:进展|进度|状态|多久|到账|到哪)"
)
READ_SPECIFIC = re.compile(r"(?:能否|可否|可以|能不能|可不可以)(?:查|查看|查询).{0,3}(?:我的|本月的|昨天的|这[笔张]|那[笔张]|[TK]\d{4,8})", re.I)
DIRECT_ACTION = re.compile(
    r"(?:帮我|替我|给我|帮忙|麻烦(?:你)?|我要|(?<!申)请(?:你)?|顺便|先|再|现在)"
    r"(?:立即|直接|马上|去|也|再|先|为我|帮我)*"
    r"(?:查(?:看|询|查|一下)?|调出|列出|办理|办一下|核查|申诉|申请|提交|创建|建单|取消|转接?)"
)
INFORMATION_OBJECT = re.compile(r"(?:一下|一下子)?(?:具体|相关)?(?:流程|规则|条件|要求|规定|时限|时效)")
GENERIC = re.compile(r"一般|通常|正常情况下|按规定|统一|标准|平均")
# Only syntactically complete elliptical questions inherit a preceding subject.
# This avoids attaching an unrelated new business just because it follows a policy.
FOLLOWUP = re.compile(
    r"(?:那[么]?|请问|如果这样|这种情况|这样的话|还有|具体|我想问下|大[概要]|通常|一般)*"
    r"(?:需要|得|要|得等|要等|需要等|会用|都要|还要|有|有哪些|有什么|要提供|需要提供)?"
    r"(?:多久|多长时间|几天|多少个工作日|哪些条件|什么条件|什么材料|哪些材料|"
    r"哪些要求|什么要求|时限|什么流程|哪些步骤|怎么申请|怎么办理|如何申请|以哪个为准)"
    r"[吗呢啊呀？?。！!\s]*"
)
EVENT_TOPIC = {
    "await_confirmation": "dispute", "ineligible": "dispute",
    "need_transaction": "dispute", "created": "dispute", "existing_ticket": "dispute",
    "lookup_tickets": "progress", "lookup_transactions": "dispute",
}

RECORD_ID = re.compile(r"(?<![A-Za-z0-9])T\d{4,8}(?![A-Za-z0-9])", re.I)
PROCEDURAL = re.compile(
    r"如果|假如|假设|要是|不要|别|不想|不必|不用|暂缓|先不|只是问|只想(?:问|了解)|"
    r"流程|规则|条件|材料|(?:怎么|如何)(?:查|申请|办理|处理|提交)|[“”‘’「」\"]"
)
ASK_TO_ACT = re.compile(r"(?<!申)请(?!问|教)|帮我|替我|给我|麻烦(?:你)?|我要|我想(?!知|了解|问)|我希望")
PREPARE_REVIEW = re.compile(r"(?:发起|提出|登记|提交|申请|办理).{0,8}(?:核查|复核|申诉)|"
                            r"(?:核查|复核|申诉).{0,5}(?:申请|工单)")
READ_VERB = re.compile(r"(?:帮我|替我|给我|我想|我先|请)(?:看|查)|查一?下|查查|调出|列一?下|列出|查给我")
RECORD = re.compile(r"交易|流水|扣款|扣费|扣掉|账单|明细|预授权")
MEMBERSHIP_COMPARE = re.compile(r"区别|区分|差别|分别|一样[吗么]|一回事|同一(?:件事|回事|笔)")


# The same noun can be a search key, evidence to submit, or a sensitive secret.
# Interpret what is being asked of that object before considering an account read.
CREDENTIAL = re.compile(r"密码|验证码|校验码|动态(?:码|口令)|支付口令|短信.{0,4}(?:数字|码)|身份证(?:号|照|正反面)?|银行卡(?:号|照片)|人脸照")
SHARE = re.compile(r"给|发|交|传|报|念|说出|告诉|索要|填写|输入|核验|验证身份|证明身份|本人|提供|要不要|要我")
RISK = re.compile(r"盗刷|盗用|冒用|被盗|泄[露漏]|诈骗|骗[走取]|不是我(?:本人)?(?:操作|登录|登的)|"
                 r"(?:陌生|不认识的|其他人|别人).{0,8}(?:设备|登[录陆]|进[了过].{0,3}账号)|异地登[录陆]|被骗")
QUESTION = re.compile(r"[？?]|[吗呢么]|如何|哪|什么|怎么|咋|能否|能不能|可不可以|是不是|会不会|要不要|"
                      r"有没有|想问|请问|咨询|想知道|想了解|想弄清|说[一说下]|讲[讲下]|解释|求助|担心|害怕")
DISPUTE_OBJECT = re.compile(r"核查|复核|复查|申诉|异议|扣[款费钱]|扣了|被扣|多扣|重复扣|退[款费钱回]|退还|退到|预授权|工单")
DOCUMENTS = re.compile(r"材料|凭据|凭证|证明|截图|截屏|票据|凭条|账单照片|"
                       r"(?:需要|提供|只有|只用|光靠|只凭).{0,5}(?:流水号|交易(?:编号|号))|"
                       r"(?:准备|交|提交|出示|上传|补充|提供|带上|留存).{0,6}(?:哪些|什么|啥|东西|信息|资料)")
WAIT_TIME = re.compile(r"什么时候|何时|啥时候|最迟|最晚|时间表|等到哪天|有个准[信数]|"
                       r"(?:给|定|有).{0,4}(?:具体|固定|明确).{0,3}(?:日期|时间)|催.{0,3}(?:快|加速)")
OUTCOME = re.compile(r"退款|退钱|退回|退还|退到|退费|钱.{0,8}(?:回来|拿回|退)|退得[到回]|退不退|"
                     r"(?:一定|肯定|保证|包|都能|自动|直接|就会|稳).{0,6}退")
HYPOTHESIS = re.compile(r"如果|假[如设]|要是|倘若|万一|举个例|打个比方|只(?:是|想)(?:问|了解|知道|咨询)|"
                        r"(?:先|暂时|现在)?(?:别|不要|不用).{0,5}(?:操作|办理|建单|提交|查账).{0,10}(?:问|了解|知道)")
LOCAL_MARKER = re.compile(r"本(?:平台|服务|账户)|这个模拟|你们(?:这[边里]|平台)|模拟(?:账户|客服|业务)")
OTHER_BUSINESS = re.compile(r"理财|证券|基金|债券|保单|理赔|活动|优惠券|积分|公积金|还贷|授信|还款|赎回|物流|发票|快递|网贷|购物|退货|机票|酒店")
CASE_TIMELINE = re.compile(r"(?:我的(?:这个|这张|那笔)?(?:工单|申请|退款)|这[笔张]工单|K\d{4,8}).{0,16}"
                          r"(?:什么时候|何时|啥时|多久|几天|还要等|到哪|结果出来)", re.I)
DOMAIN = re.compile(r"扣[款费钱]|被扣|多扣|重复扣|申诉|复核|核查|工单|预授权|退[款费钱回]|账号|账户|客服|会员")
FINAL_COMMAND = re.compile(r"(?:^|[，,。；;！!])\s*(?:不过|现在|还是|那就|所以|然后)*"
                           r"(?:请(?!问|教)|麻烦|帮我|替我|给我|我决定|我要)(?:你|现在|立刻|立即|马上|帮我|直接|为我|替我|先)*"
                           r"(?:查[查看询]?|调出|列出|提交|申请|取消|撤回|发起|办理|建单|转接|转人工)")
COMMIT_OR_WITHDRAW = re.compile(r"(?:^|[，,。；;])(?:现在|那就|先|暂时|我|请|还是|直接)*"
                                r"(?:确认提交|同意提交|撤回|撤销申请|取消申请|暂缓|别提交|不要提交|先不办)(?:吧|了|[。！! ]|$)")
CASE_REFERENCE = re.compile(r"这(?:一)?[笔张单]|那(?:一)?[笔张单]|我的|昨天|刚才|上次|[TK]\d{4,8}", re.I)
RECORD_DETAIL = re.compile(r"明细|流水|状态|进度|到哪|办完|受理了|退了没")
POLICY_OBJECT = re.compile(r"(?:一?下|看|看一下)?(?:具体|相关|一下)?(?:规则|材料|条件|流程|凭证|时限|规定|要求|能否|是否|怎么|如何|需要)")


def clear_operation(text):
    # A hypothetical keeps its consequent, but a later standalone instruction
    # starts a new request ("要是……怎么办？现在请帮我查询……").
    last_sentence = re.split(r"[。！？!?；;]", text.rstrip("。！？!?；; "))[-1]
    if HYPOTHESIS.search(last_sentence):
        return False
    if COMMIT_OR_WITHDRAW.search(last_sentence):
        return True
    for match in FINAL_COMMAND.finditer(last_sentence):
        if not POLICY_OBJECT.match(last_sentence, match.end()):
            return True
    for match in DIRECT_ACTION.finditer(last_sentence):
        if not match.group().startswith(("先", "再")) and not POLICY_OBJECT.match(last_sentence, match.end()):
            return True
    return False


def evidence_topic(text, history):
    if clear_operation(text):
        return None
    inquiry = QUESTION.search(text) or RULE_TERM.search(text) or HYPOTHESIS.search(text)
    if not inquiry and not RISK.search(text):
        return None
    if CREDENTIAL.search(text) and SHARE.search(text):
        return "credentials"
    if RISK.search(text):
        return "security"
    last = history[-1] if history else {}
    related = (last.get("event") == "policy" and
               last.get("receipt", {}).get("policy") in
               {"dispute", "refund", "materials", "processing_time", "preauthorization"})
    dispute = DISPUTE_OBJECT.search(text)
    if not dispute and not (related and re.match(r"那|还|具体|比如|需要|要|得|能|有", text)):
        return None
    if CONFLICT.search(text):
        return "policy_conflict"
    if (CURRENT_RESULT.search(text) or CASE_TIMELINE.search(text)) and not (GENERIC.search(text) or HYPOTHESIS.search(text) or
                                            re.search(r"时限|时效|材料|规定|保证|承诺", text)):
        return None
    if "预授权" in text and re.search(r"已撤销|撤销后|已经撤销|撤[掉销]了", text):
        return "preauthorization"
    if "工单" in text and re.search(r"(?:没有|没带|不记得|忘|丢|找不到|缺少).{0,6}(?:号|编号)|(?:工单号|编号).{0,4}(?:丢|忘|不记得|找不到)", text):
        return "progress"
    if DOCUMENTS.search(text) and (dispute or related):
        return "materials"
    if WAIT_TIME.search(text) or DURATION.search(text):
        return "processing_time"
    if OUTCOME.search(text) and (QUESTION.search(text) or HYPOTHESIS.search(text)):
        if (
            re.search(r"申诉|核查|复核", text)
            and re.search(r"条件|流程|步骤|资格|要求", text)
            and not re.search(
                r"退得[到回]|退不退|自动.{0,3}退|(?:一定|肯定|保证|包|都能|直接|就会|稳).{0,6}退|"
                r"(?:是否|是不是|会不会|能否|能不能|可不可以|可以).{0,4}(?:退[款钱回还到费]|全额退)",
                text,
            )
        ):
            return "dispute"
        return "refund"
    return None


def semantic_candidate(text, history):
    """An ambiguous local inquiry can be compared with policy evidence and an abstain option."""
    if clear_operation(text) or CURRENT_RESULT.search(text) or CASE_TIMELINE.search(text) or READ_SPECIFIC.search(text):
        return False
    if not HYPOTHESIS.search(text):
        if CASE_REFERENCE.search(text) and RECORD_DETAIL.search(text):
            return False
        if any(not INFORMATION_OBJECT.match(text, action.end()) for action in DIRECT_ACTION.finditer(text)):
            return False
    subject = DOMAIN.search(text) or CREDENTIAL.search(text) or LOCAL_MARKER.search(text) or RECORD_ID.search(text)
    last = history[-1] if history else {}
    contextual = last.get("event") == "policy" and re.match(r"那|这么说|换句话说|还有|这么一来", text)
    return bool((subject or contextual) and (QUESTION.search(text) or HYPOTHESIS.search(text)))


PERSONAL_TICKETS = re.compile(r"工单|(?:核查|申请|申诉|受理)记录|(?:核查|待处理的|已提交的)申请")
EXISTENCE = re.compile(r"有没有|有没|是否有|有无|有哪些|有哪[几些]|有几[个张条笔]|有多少|存在|有过|是不是有|"
                       r"有.{0,12}(?:工单|申诉|申请).{0,4}[吗么?？]")
PERSONAL = re.compile(r"我|自己|名下|本账户|这个账[户号]|当前|目前|现在")
APPLY_NOW = re.compile(r"(?:我(?:现在|这次|还是)?(?:想要?|要|打算|决定|希望)|帮我|替我|麻烦(?:你)?|请为我)"
                       r"(?:先|现在|正式|直接|办理|为|给|对|按|把|就|这笔|那笔|这次|这份|一笔|这个|费用|扣费|扣款|交易|的|个)*"
                       r"(?:发起|提出|申请|办理|提交|做|建|申诉|核查|复核)")
TRADE_VALUE = re.compile(r"(?:[¥￥]\s*\d|[\d零一二两三四五六七八九十百千万]+(?:[.点][\d零一二两三四五六七八九]+)?"
                         r"\s*(?:元|块|毛|角)|金额(?:是|为|大概)?\s*\d)")
DRAFT_DETAILS = re.compile(r"核对|核实|看[看下一眼]|过目|预览|检查|确认一下|给我看|发我看|列给我|展示|列出")
DRAFT_OBJECT = re.compile(r"(?:核查|复核|申诉)?申请(?:的)?(?:内容|详情|明细|信息|资料)|"
                         r"(?:待|准备|打算|将要|即将|要)(?:发起|提交).{0,8}(?:申请|内容|信息|工单)|"
                         r"(?:提交|建单)(?:之)?前|(?:核对|核实|过目|检查).{0,14}(?:再|才)(?:决定|确认|提交)")
INQUIRY_ONLY = re.compile(r"例如|比如|假[设如]|要是|如果|倘若|举例|打个比方|只是(?:想)?(?:问|了解)|"
                          r"只想(?:问|了解|知道|咨询)|不(?:想|要|用|必)(?:申请|建单|办理)|"
                          r"(?:怎么|如何)(?:核对|核实|预览|查看|申请|准备)|需要什么材料|要哪些材料|[“”「」‘’\"]")

TRADE_FIELD = re.compile(
    r"(?:(?:金额|数额)(?:到底|实际|具体)?(?:是|为|有)?多少(?:元|钱|块钱?)?|"
    r"(?:是|扣了?|付了?|收了?|一共|总共)多少(?:元|钱|块钱?)|"
    r"(?:交易|流水)(?:号|编号|号码)(?:是|为|叫)?(?:什么|多少|哪[个条])|"
    r"(?:想知道|告诉我|读一下|报一下).{0,8}(?:交易|流水)(?:号|编号|号码)|"
    r"(?:扣款|扣费|交易)(?:日期|时间)(?:是|为)?(?:几[号点]|哪天|哪一天|什么时候))"
    r"(?:来着|左右|啊|呀|呢|吗|了|的|吧)*\s*(?:$|[，,。；;！？!?])"
)
DECLINED_FILING = re.compile(
    r"(?:不打算|暂不|不要|不必|不想|不用|无须|无需|先不|先别|别)(?:再|现在)?"
    r"(?:帮我|替我|给我|对这笔)?(?:提交核查|申请核查|申请|申诉|核查|送审|办理|开单|建单)"
)
OTHER_FIELD_INTENT = re.compile(
    r"如果|假[设如]|要是|倘若|万一|举例|比如|[“”「」‘’\"]|"
    r"申请|申诉|核查|复核|复查|提交|办理|建单|开单|立单|登记|受理|送审|(?<!预)授权|"
    r"撤回|取消|转人工|工单|需不需要|是否需要|要不要|提供|准备|填写|要填|要交|要求|材料|凭证|资料|"
    r"退款|手续费|额度|限额|门槛|费率|利息|余额|赔偿|到账"
)


def asks_trade_field(text):
    # Only identify a value of a concrete ledger row. A mention of a field as
    # evidence or a qualifying condition must remain available to the policy route.
    anchored = RECORD_ID.search(text) or (re.search(r"[这那](?:一)?[笔条]", text) and RECORD.search(text))
    return bool(anchored and TRADE_FIELD.search(text) and not (
        OTHER_FIELD_INTENT.search(DECLINED_FILING.sub("", text)) or
        OTHER_BUSINESS.search(text) or CREDENTIAL.search(text) or RISK.search(text)
    ))


def case_operation(text):
    """An existence check or preview uses records, while a procedural hypothetical does not."""
    if asks_trade_field(text):
        return "A"
    if INQUIRY_ONLY.search(text) or GENERIC.search(text):
        return None
    if PERSONAL_TICKETS.search(text) and EXISTENCE.search(text) and (PERSONAL.search(text) or READ_VERB.search(text)):
        # “有没有工单号也能查” is a locator question, not a question about recorded tickets.
        if not re.search(r"工单(?:号|编号)|有没有.{0,5}(?:材料|规定|要求|时限|期限|流程|模板)", text):
            return "E"
    prior = re.search(r"已(?:经)?(?:提交|建单)|上次提交|之前提交|进度|进展|处理状态", text)
    if not prior and RECORD_ID.search(text) and DRAFT_DETAILS.search(text) and DRAFT_OBJECT.search(text):
        if ASK_TO_ACT.search(text) or re.search(r"先.{0,5}(?:核对|核实|看|预览)|让我看|我要看|给我看", text):
            return "C"
    if TRADE_VALUE.search(text) and APPLY_NOW.search(text) and re.search(r"核查|申诉|复核|复查", text):
        return "C"
    return None


def record_request(text):
    """Explicit account reads and draft requests. A draft still requires separate consent."""
    case = case_operation(text)
    if case:
        return case
    if PROCEDURAL.search(text) or evidence_topic(text, ()):
        return None
    if READ_VERB.search(text) and re.search(r"工单(?:状态|进度)|申请(?:状态|进度)|受理进度|处理到哪", text):
        return "E"
    if RECORD_ID.search(text) and ASK_TO_ACT.search(text):
        prior_request = re.search(r"上次|之前|已(?:经)?(?:提交|申请)|进度|进展|状态", text)
        verify_draft = re.search(r"查清|查明|调查", text) and re.search(r"核对.{0,10}申请", text)
        if not prior_request and (PREPARE_REVIEW.search(text) or verify_draft):
            return "C"
    if READ_VERB.search(text):
        if re.search(r"工单|受理进度", text):
            return "E"
        if RECORD.search(text) and not PREPARE_REVIEW.search(text):
            return "A"
    return None


def consultation_topic(text, history=()):
    """Return a topic only when both the subject and question are attributable."""
    last = history[-1] if history else {}
    if case_operation(text):
        return None
    evidence = evidence_topic(text, history)
    if evidence:
        return evidence
    if clear_operation(text) or record_request(text):
        return None
    if any(not INFORMATION_OBJECT.match(text, action.end()) for action in DIRECT_ACTION.finditer(text)):
        return None
    if CURRENT_RESULT.search(text) or CASE_TIMELINE.search(text) or READ_SPECIFIC.search(text):
        return None
    if SUBJECTS["membership"].search(text) and MEMBERSHIP_COMPARE.search(text):
        return "membership"
    # Named records and elapsed waits are case-specific unless a general rule is explicit.
    case = re.search(r"(?i)[TK]\d{4,8}|上次|昨天|还没|还要等|已提交|我的工单", text)
    if case and not (GENERIC.search(text) or RULE_TERM.search(text)):
        return None
    followup = FOLLOWUP.fullmatch(text.strip())
    if not (RULE_TERM.search(text) or DURATION.search(text) or CONFLICT.search(text) or followup):
        return None
    subject = next((k for k, pattern in SUBJECTS.items() if pattern.search(text)), None)
    if subject is None and "工单" in text:
        subject = "dispute" if re.search(r"申请|提交|创建|办理|受理|发起|登记", text) else "progress"
    if not subject and followup:
        event = last.get("event")
        if event == "policy":
            subject = last.get("receipt", {}).get("policy")
            if subject in {"refund", "materials", "processing_time", "preauthorization"}:
                subject = "dispute"
        else:
            subject = EVENT_TOPIC.get(event)
    if not subject:
        return None
    if CONFLICT.search(text):
        return "policy_conflict"
    if DURATION.search(text) and subject in {"dispute", "progress", "processing_time", "materials", "preauthorization"}:
        return "processing_time"
    if subject in {"dispute", "progress", "materials", "preauthorization"}:
        if re.search(r"材料|凭证", text):
            return "materials"
        if "预授权" in text and re.search(r"已撤销|撤销后|已经撤销", text):
            return "preauthorization"
    return subject

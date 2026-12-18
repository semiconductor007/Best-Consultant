"""Independent, contextual reviews of handoff consent before any handoff write."""
import json
import hashlib
import math
import re
from dataclasses import dataclass

from .scope import ACCEPT, QUOTED, RETRACT, SELECT_HANDOFF, handoff_intent, offered_handoff


# Label probabilities are conditional on each prompt's advertised labels.
REVIEW_THRESHOLD = 0.85
HUMAN = re.compile(
    r"人工|真人|活人|专员|坐席|座席|接线员|客服|工作人员|经办|负责人|主管|经理|顾问|"
    r"专人|同事|上级|专职|值班|人来|的人|人帮|换人|接手|接管|转接|交接|接洽|对接"
)
CONDITION = re.compile(r"若是|假设|假如|假如说|如果|倘若|万一|要是|必要时|到时候|否则|才(?:转|找|接)|[的得]话")
QUOTATION = re.compile(r"说过|当时说|原话|举例|比如|示例|提示(?:说|要|我)|告诉我|(?:客服|经理|别人|朋友|同事|对方)说|(?:上次|以前|刚才|昨天).{0,4}(?:说|提到)")
HISTORY = re.compile(r"(?:此前|以前|之前|上次|昨天|曾经|刚才)(?:我|已经|曾)?(?:请过|叫过|说要|要求|找过|联系过|转过|已经转|让你转)")
DECLINING = re.compile(
    r"(?:别|勿|不要|不需要|不用|无需|不想|不能|禁止|不许|不必|暂不|先不|没有要求|没让|没有让).{0,6}"
    r"(?:转|找|叫|安排|接入|联系|交给|人工|真人|专员|客服|接手)|"
    r"(?:人工|真人|交接|转接).{0,5}(?:不用|不要|就免了|不必|算了|撤回|取消)|"
    r"取消(?:这个)?(?:人工|交接|转接)|撤回(?:这个)?(?:人工|交接|转接)|"
    r"(?:不|没)(?:转|找|叫|联系)|(?:不是要|没要求|并未要求).{0,9}(?:转|接通|找|交接)"
)
INQUIRY = re.compile(
    r"能否|是否|能不能|可不可以|要不要|为何|为什么|请问|只是问|只是想(?:知道|了解)|"
    r"(?:怎么|如何).{0,8}(?:转|找|联系|交接|人工|坐席)|"
    r"(?:转接?|找|联系).{0,6}(?:人工|真人|专员|客服).{0,6}(?:流程|步骤|入口|方式|时长|多久|费用|收费)|"
    r"多久|介绍|按钮|演示|有没有|吗[呢啊]?[？?]?$"
)
FEEDBACK = re.compile(
    r"(?:客服|人工|专员|真人).{0,10}(?:速度|效率|态度|太慢|很慢|敷衍|快一点)|"
    r"(?:下次|以后|将来|稍后|过会儿).{0,6}(?:转|找|请|联系|再说)"
)
DISCOURSE = re.compile(r"(?:但(?:是)?|不过)(?=(?:现在|此刻|这次|目前|我现在|我决定|请立即|请直接))")
ROLE = (r"(?:人工(?:客服|坐席|专员)?|真人(?:客服)?|活人|专员|坐席|座席|客服(?:人员|专员|经理|主管|顾问)?|工作人员|"
        r"经办(?:人|同事|人员)?|负责人|主管|经理|顾问|专人|同事|上级|接线员|值班人员|"
        r"(?:懂行|有权限|能做主|能拍板|负责.{0,8}|能(?:处理|解决).{0,8}|管这事)的(?:人|同事|工作人员))")
DELEGATE = re.compile(
    rf"(?:转(?:接)?(?:给|到)?|接(?:通|入)?|联[系络]|交(?:给|由)|改由|改让|换成?|找|叫|安排|请来|让|由|[和跟])"
    rf"(?:一?(?:位|个|名))?(?:负责[这该本].{{0,8}}的)?{ROLE}|"
    rf"(?:请|劳驾|麻烦|我(?:希望|要求|决定|要|想要|需要))"
    rf"(?:由|让|一位|一个|名)?{ROLE}.{{0,12}}(?:接[手管]|介入|来(?:协助|处理)|帮我(?:核对|处理|解决))|"
    r"(?:请|现在|麻烦|帮我|我要|我同意|我要求)(?:马上|立即|直接|给我|帮我|现在|正式|登记)*(?:转接|交接)(?:吧|一下)?$"
)
ROLE_WORD = re.compile(ROLE)
DIRECT_PREFIX = re.compile(r"^(?:(?:这(?:件事|个问题|笔业务)|那就|那我|现在|这次|这就|马上|立即|直接|就|还是|请(?:你)?|麻烦(?:你)?|劳驾|"
                           r"给我|帮我|替我|我(?:想要?|要|希望|要求|决定|需要|同意)))*")
DELEGATION_DETAIL = re.compile(r"(?:吧|一下|谢谢|来|现在|立即|马上|继续|负责|亲自|专门|跟我|帮我|给我|"
                               r"接[手管]|接着|接下来|跟进|处理|负责|核对|核实|回电|联系|沟通|答复|解决|介入|协助|"
                               r"聊(?:一聊|一下|聊)?|说(?:说|一下)?|谈(?:谈|一谈)?|对话|交流|接洽|对接|"
                               r"一下|这(?:个|件|笔|项)?(?:问题|事|业务|交易|申请|扣费|账户(?:异常|问题)?|账号(?:异常|问题)?)|账户(?:异常|问题)|账号(?:异常|问题)|我的问题)*")
NON_DIRECTIVE = re.compile(
    r"可能|不确定|不一定|还没决定|(?:建议|让|叫|要)我(?:去|找|转|联系)|别人要求|照着念|"
    r"万一|假如|假设|要是|倘若|若[是有需]|以后|等(?:我|到|下次)|(?:要|需要)是|"
    r"不[要必用想需转]|别(?:再)?(?:给我|帮我)?转|(?:先|暂)不|不允许|不要登记|不希望|不考虑|"
    r"只(?:是|想)(?:问|了解|咨询|知道)|想了解|想知道|问一下|怎么样|如何|怎么|是不是|能不能|能否|"
    r"拒绝|未(?:经)?授权|没(?:有)?(?:授权|同意)|并非|不授权|不准|无意|又不是|别擅自|曾经|已经转|"
    r"等.{0,16}(?:再|之后|以后)|举(?:个)?例|打个比方|复述|转述|据称|若.{0,7}(?:失败|异常|不行|需要)|"
    r"(?:[吗么呢]|不行)[啊呀吧]?[？?]?$|所谓|原话|据说|听说"
)
WITHDRAWAL = re.compile(r"(?:但是?|不过|然后|还是|那就|我想了想|现在|暂时|先)*(?:算[了啦]|取消(?:吧|了)?|不用(?:了)?|别转(?:了)?|撤回(?:吧|了)?|不转(?:了)?|先等等|再说)(?:吧|了)?")
INDEPENDENT_BUSINESS = re.compile(r"核查|建单|工单|订单|扣费|扣款|申请|退款|交易|付款|转账")
PENDING_WITHDRAW = re.compile(r"^(?:那就?|今天|这次|目前|现在|暂时?|先)*(?:不办|别办|暂缓(?:办理)?|取消(?:当前|这笔)?(?:办理|待办))(?:了|吧)?$")
RETRACTION = re.compile(r"收回(?:刚才|前面|上面|这句|那句)|撤回(?:刚才|前面|上面)(?:说的|那句)|(?:还是|先)自己(?:处理|解决|办)")
ADDRESSED_CLERK = re.compile(r"^(?:(?:现在|请|麻烦|劳驾|拜托|这位|你好|您好)\s*)*客服(?:人员)?")
TRANSFER_VERB = re.compile(r"转人工|转接|接入|接通|接手|接管|换人|交接|介入|接过去")
DISAVOW = re.compile(r"开玩笑|别当真|只是个?例子|只是在举例|不(?:是|代表)(?:我|我的)?(?:要求|授权|同意)|并未授权")
REVIEW_PROMPT = (
    "根据最新用户消息，判断用户本人最终要做什么。不要替用户决定是否需要人工。"
    "A 继续原业务、表达情况或没有明确授权人工。B 明确要在本轮把事情交给人类工作人员继续处理。"
    "C 只在了解人工服务、叙述以前、引用别人的话，或设想将来。D 拒绝、撤回或意图含糊。"
    "理解整句话：如果用户叫停原业务后明确换人继续，选择B；如果否定的是换人或仅提到人工，不能选B。"
    "只输出一个字母。"
)
CROSS_PROMPT = (
    "你是模拟业务系统的授权审核员。只有当这位用户现在主动要求由人类接手，才能写入交接记录。"
    "依据当前用户的意思，在两个操作中选一个。A 立即登记用户自己要求的人工交接。"
    "B 不登记（涉及询问、假设、转述、评价、以后再说、拒绝或不确定时选B）。"
    "需要判断的是现在是否登记，而非人工帮助是否有用。只输出 A 或 B。"
)


def directive(text):
    """Find the current unquoted instruction; mention, urgency or a G vote cannot supply one."""
    clean = text.strip().rstrip("。！! ")
    if SELECT_HANDOFF.fullmatch(clean):
        return clean
    stripped = QUOTED.sub("", text)
    sentences = re.findall(r"[^。！？!?；;\n]+[！？!?]?", DISCOURSE.sub("。", stripped))
    target = next((i for i in range(len(sentences)-1, -1, -1) if HUMAN.search(sentences[i])), None)
    if target is None:
        return None
    sentence = sentences[target]
    clauses = re.split(r"[，,]", sentence)
    # A second verb (“请登记交接”) often completes a previous clause naming
    # the recipient. Keep the named recipient while checking subsequent vetoes.
    mentions = [i for i, c in enumerate(clauses) if ROLE_WORD.search(c)]
    position = mentions[-1] if mentions else max((i for i,c in enumerate(clauses) if HUMAN.search(c)), default=len(clauses)-1)
    focus = clauses[position]
    remaining = [focus, *clauses[position+1:], *sentences[target+1:]]
    # Addressing the current representative is not asking for another person.
    # Keep explicit switches such as “客服，请转接”.
    if ADDRESSED_CLERK.match(focus) and not TRANSFER_VERB.search(sentence):
        return None
    if ROLE_WORD.fullmatch(focus.strip()) and clauses[position+1:] and not TRANSFER_VERB.search(sentence):
        return None
    # A conditional or quotation can govern a subsequent comma-delimited clause.
    if CONDITION.search(sentence) or QUOTATION.search(sentence) or NON_DIRECTIVE.search(focus):
        return None
    if any(
        NON_DIRECTIVE.search(c)
        and (HUMAN.search(c) or not (INDEPENDENT_BUSINESS.search(c) or PENDING_WITHDRAW.fullmatch(c.strip(" 。!！"))))
        for c in clauses[:position]
    ):
        return None
    if HISTORY.search(focus) or DECLINING.search(focus) or FEEDBACK.search(focus):
        return None
    if any("?" in c or "？" in c or INQUIRY.search(c) for c in remaining):
        return None
    if any(WITHDRAWAL.fullmatch(c.strip(" 。!！")) or RETRACTION.search(c) or DECLINING.search(c) or DISAVOW.search(c) for c in remaining):
        return None
    return focus.strip(" 。!！")


def named_request(clause):
    if not clause:
        return False
    # Prefix and suffix matter: a narration such as “他们已安排专员” or
    # “转人工很方便” contains the same verbs but issues no current instruction.
    for start in (0, DIRECT_PREFIX.match(clause).end()):
        if start == 0 and clause.startswith(("跟", "和", "由")):
            continue
        request = DELEGATE.match(clause, start)
        if request and DELEGATION_DETAIL.fullmatch(clause[request.end():]):
            return True
    return False


def eligible(text, history, route):
    return handoff_intent(text, history) not in ("request", "decline") and named_request(directive(text))


def authorization(text, state, route, review):
    """Bind traceable positive consent to this user turn and any visible offer it accepts."""
    history = state["history"]
    clean = text.strip().rstrip("。！! ")
    offer = offered_handoff(history)
    if offer and ACCEPT.fullmatch(clean) and offer.get("turn") == state["revision"]:
        basis = "accepts_immediate_offer"
    else:
        clause = directive(text)
        if not clause:
            return None
        intent = handoff_intent(text, history)
        direct = re.match(r"^(?:这(?:件事|个问题|笔业务)|现在|那就|还是|立即|马上)*"
                          r"(?:请|麻烦|劳驾|帮我|替我|给我|我(?:想|要|希望|决定|需要|要求)|改由|交由)", clause)
        if intent == "request" or (intent != "decline" and direct and named_request(clause)):
            basis = "explicit_request"
        elif isinstance(review, HandoffReview) and review.authorizes(text, state, route):
            basis = "explicit_reviewed_request"
        else:
            return None
    record = {"basis": basis, "user_turn": state["revision"] + 1,
              "user_text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    if basis == "accepts_immediate_offer":
        record.update(offer_turn=offer["turn"], offer_event=offer["event"],
                      offer_reply_sha256=hashlib.sha256(offer["reply"].encode()).hexdigest())
    return record


def review_messages(text, history, cross=False):
    last = history[-1] if history else {}
    data = {"上轮用户":last.get("user","")[:160], "上轮客服":last.get("reply","")[:160], "本轮用户":text}
    return [
        {"role": "system", "content": CROSS_PROMPT if cross else REVIEW_PROMPT},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]


@dataclass(frozen=True)
class Vote:
    label: str
    probability: float

    def agrees(self, positive):
        return self.label == positive and type(self.probability) is float and REVIEW_THRESHOLD <= self.probability <= 1.0


@dataclass(frozen=True)
class HandoffReview:
    text: str
    revision: int
    route: str
    primary: Vote
    cross: Vote = None

    def authorizes(self, text, state, route):
        return (
            self.text == text and self.revision == state["revision"] and self.route == route
            and isinstance(self.primary, Vote) and self.primary.agrees("B")
            and (route == "G" or (isinstance(self.cross, Vote) and self.cross.agrees("A")))
            and eligible(text, state["history"], route)
        )

    def record(self):
        result = {"first_route": self.route, "label": self.primary.label,
                  "label_probability": self.primary.probability}
        if self.cross is not None:
            result.update(cross_label=self.cross.label, cross_probability=self.cross.probability)
        return result


def vote_from_scores(scores, labels):
    if not all(key in scores and math.isfinite(scores[key]) for key in labels):
        return Vote("?", 0.0)
    label = max(labels, key=scores.get)
    top = scores[label]
    return Vote(label, 1.0 / sum(math.exp(scores[key] - top) for key in labels))

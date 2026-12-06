"""Independent, contextual reviews of handoff consent before any handoff write."""
import json
import math
import re
from dataclasses import dataclass

from .scope import QUOTED, RETRACT, handoff_intent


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


def eligible(text, history, route):
    # Known consent is already handled by the deterministic service. A refusal
    # with an independent later request is decided using that request's clause.
    intent = handoff_intent(text, history)
    if intent in ("request", "decline"):
        return False
    stripped = QUOTED.sub("", text)
    if stripped != text and not (HUMAN.search(stripped) and re.search(r"请|麻烦|劳驾|我(?:要|需要|希望)|帮我", stripped)):
        return False
    named = bool(HUMAN.search(stripped))
    if route != "G" and not named:
        return False

    # Evaluate the sentence that actually mentions personnel, and any following
    # change of mind. An unrelated earlier history or policy question is harmless.
    sentences = re.findall(r"[^。！？!?；;\n]+[！？!?]?", DISCOURSE.sub("。", stripped))
    if not sentences:
        return False
    target = max((i for i, s in enumerate(sentences) if HUMAN.search(s)), default=len(sentences)-1)
    sentence = sentences[target]
    clauses = re.split(r"[，,]", sentence)
    position = max((i for i,c in enumerate(clauses) if HUMAN.search(c)), default=len(clauses)-1)
    focus = clauses[position]
    remaining = [focus, *clauses[position+1:], *sentences[target+1:]]
    # A conditional or quotation can govern a subsequent comma-delimited clause.
    if CONDITION.search(sentence) or QUOTATION.search(sentence):
        return False
    if HISTORY.search(focus) or DECLINING.search(focus) or FEEDBACK.search(focus):
        return False
    if any("?" in c or "？" in c or INQUIRY.search(c) for c in remaining):
        return False
    return not any(RETRACT.fullmatch(c.strip(" 。!！")) or DECLINING.search(c) for c in remaining)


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

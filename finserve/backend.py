import re
from .policy_intent import consultation_topic, record_request
from .protocol import POLICIES, confirms


class Rules:
    """显式联调对照。模型运行使用 finserve.neural.Neural。"""

    name = "rules"
    metadata = {"backend": "rules"}

    def decide(self, history, pending, selected, text):
        if confirms(text, pending):
            return "D"
        if re.search(r"人工|转接|专员", text):
            return "G"
        record_action = record_request(text)
        if record_action:
            return record_action
        if consultation_topic(text, history):
            return "B"
        if re.search(
            r"进度|已有|有没有.*(?:申请|工单)|上次|昨天.*(?:处理|提交)|工单号|查.*工单|查.*状态",
            text,
        ):
            return "E"
        if re.search(
            r"别(?:办|提|建)|先不|暂缓|取消(?:申请|办理|待办)|算了|停一下|不用了", text
        ):
            return "F"
        if re.search(
            r"怎么|如何|能不能|可不可以|想了解|先问|条件|规则|能.*吗|是否可以|流程|安全|续费",
            text,
        ):
            return "B"
        if re.search(
            r"帮我(?:办|提交|申诉|申请)|申请|申诉|复核|提交|建单|我要核查|办理核查",
            text,
        ):
            return "C"
        if re.search(r"交易|明细|扣|账单|T\d{4}", text, re.I):
            return "A"
        return "H"

    def explain(self, text, evidence):
        return evidence


def grounded_answer(model, text, evidence):
    """Use model wording only when it can be traced verbatim to an offered policy sentence."""
    # Keep consent and outcome qualifications alongside the rule they qualify.
    # For a single sourced sentence there is no excerpt selection to make.
    if evidence == POLICIES["dispute"][1] or len(re.findall(r"[^。！？]+[。！？]?", evidence)) == 1:
        return evidence
    answer = model.explain(text, evidence).strip()
    allowed = {s.strip() for s in re.split(r"[。！？]", evidence) if s.strip()}
    parts = [s.strip() for s in re.split(r"[。！？]", answer) if s.strip()]
    if parts and all(part in allowed for part in parts):
        return answer if answer[-1] in "。！？" else answer + "。"
    return evidence

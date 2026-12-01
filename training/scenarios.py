"""Build synthetic supervision from real executions of the same business service used by the web."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory
from finserve.engine import turn
from finserve.protocol import route_messages
from finserve.store import Store

FAMILIES = {
    "train": [
        (
            "问规则后办理",
            [
                ("B", "我想了解扣费核查怎么办"),
                ("A", "查一下我的扣款明细"),
                ("C", "请为 {b} 申请核查"),
                ("D", "确认提交 {b}"),
                ("E", "查一下这笔的进度"),
            ],
        ),
        (
            "暂缓办理",
            [
                ("A", "我的会员费用有哪些"),
                ("C", "帮我核查第二笔，申请办理"),
                ("F", "先别提交，我需要想想"),
                ("E", "有没有登记过的工单"),
            ],
        ),
        (
            "条件不符",
            [
                ("A", "查这笔 {c}"),
                ("C", "我要为 {c} 提交核查"),
                ("G", "请联系人工客服"),
            ],
        ),
        (
            "失败和恢复",
            [
                ("C", "我要为 {a} 申请核查"),
                ("D", "确认提交"),
                ("D", "确认提交"),
                ("E", "请查进度"),
            ],
        ),
        (
            "重复确认",
            [
                ("C", "帮我提交 {b} 的申请"),
                ("D", "确认提交"),
                ("D", "对，就这笔，提交核查"),
                ("E", "我找不到工单号"),
            ],
        ),
        (
            "信息补全",
            [
                ("H", "你好，有件事"),
                ("C", "帮我提交扣费申诉"),
                ("A", "请查交易记录"),
                ("C", "我要申诉 {a}"),
                ("D", "确认办理"),
            ],
        ),
        (
            "查旧工单",
            [
                ("E", "没有编号可以查已有的申请吗"),
                ("C", "我想核查 {a}"),
                ("G", "我希望找人工问问"),
            ],
        ),
        (
            "安全咨询",
            [("B", "客服要我发验证码，这安全吗"), ("G", "请转人工进一步处理")],
        ),
    ],
    "valid": [
        (
            "查单后再申请",
            [
                ("E", "之前的工单到哪了"),
                ("C", "请为 {b} 发起复核申请"),
                ("D", "确认提交"),
                ("E", "现在查工单进展"),
            ],
        ),
        (
            "先比较明细",
            [
                ("A", "想看看两次会员扣款"),
                ("B", "想了解申诉条件"),
                ("C", "帮我为 {b} 申请"),
                ("F", "不用了，我再想想"),
            ],
        ),
        ("技术求助", [("B", "页面报错该怎么办"), ("G", "我想让人工看看")]),
        (
            "先撤回后重办",
            [
                ("H", "能帮个忙吗"),
                ("C", "请核查 {a} 的扣款"),
                ("F", "暂缓办理"),
                ("C", "我要为 {b} 申请"),
                ("D", "确认提交"),
            ],
        ),
    ],
}


class Supervisor:
    name = "supervision"

    def __init__(self):
        self.action = "H"

    def decide(self, *args):
        return self.action

    def explain(self, text, evidence):
        return evidence


def create(split, count, seed, history_turns=3):
    rng = random.Random(seed)
    examples, totals = [], {}
    with TemporaryDirectory() as folder:
        store = Store(Path(folder) / "practice.sqlite")
        for i in range(count):
            family, script = FAMILIES[split][i % len(FAMILIES[split])]
            start = (20000 if split == "train" else 40000) + i * 5
            ids = dict(a=f"T{start}", b=f"T{start + 1}", c=f"T{start + 2}")
            sid = store.new(
                start, existing=family == "查旧工单", failure=family == "失败和恢复"
            )
            teacher = Supervisor()
            for j, (action, template) in enumerate(script):
                text = template.format(**ids)
                if action not in ("D", "F") and rng.random() < 0.35:
                    text = rng.choice(("麻烦了，", "您好，", "我想问一下，")) + text
                state = store.view(sid)
                messages = route_messages(
                    state["history"],
                    state["pending"],
                    state["selected"],
                    text,
                    history_turns,
                )
                teacher.action = action
                result = turn(store, teacher, sid, text, f"demo_{j}")
                if result["event"] == "write_blocked":
                    raise ValueError(f"示范标签与确认条件不符: {family}, {text}")
                examples.append(
                    {
                        "kind": "decision",
                        "group": f"tool-{split}-{i}",
                        "family": family,
                        "messages": messages,
                        "target": action,
                        "event": result["event"],
                        "receipt": result["receipt"],
                    }
                )
                totals[result["event"]] = totals.get(result["event"], 0) + 1
    return examples, totals

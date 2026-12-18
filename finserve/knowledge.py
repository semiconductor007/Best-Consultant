"""Unified, versioned business knowledge base with lightweight Chinese retrieval.

Consolidates verified local service policies, external financial guidance,
loan checks, and glossary definitions into auditable KB-* entries without
introducing heavy runtime dependencies.
"""

from dataclasses import dataclass
import math
import re

from .communication_strategy import DEFINITIONS
from .guidance import FIELD_STEPS, SUBJECTS
from .loan_guidance import CHOOSING, SERVICING
from .protocol import POLICIES, TOPIC_HINTS

KB_VERSION = 1

LOCAL_LIMIT = "当前模拟客服仅支持查询本模拟账户扣费、解释核查规则、经确认提交核查工单、查询工单进度及登记人工交接；无法代办退款、关闭外部续费、修改密码或冻结账户。"
EXTERNAL_LIMIT = "当前模拟客服无法访问外部机构账户、合同或实时费率，不能代为办理外部业务，亦不会承诺具体审批结果、收益或到账日期。"


@dataclass(frozen=True)
class KBEntry:
    knowledge_id: str
    version: int
    domain: str
    topic: str
    source: str
    guidance: str
    permission_limits: str
    keywords: tuple[str, ...] = ()
    pattern: str = ""
    policy_key: str = ""


@dataclass(frozen=True)
class KBHit:
    entry: KBEntry
    score: float
    reason: str

    def as_record(self):
        return {
            "knowledge_id": self.entry.knowledge_id,
            "version": self.entry.version,
            "domain": self.entry.domain,
            "topic": self.entry.topic,
            "score": round(self.score, 3),
            "reason": self.reason,
        }


def _bigrams(text):
    clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", text.lower())
    if not clean:
        return set()
    grams = {clean[i : i + 2] for i in range(len(clean) - 1)} if len(clean) >= 2 else {clean}
    grams.update(re.findall(r"[a-z0-9]{2,}", clean))
    return grams


def _build_entries():
    entries = []
    # 1. Local simulated service policies (highest authority for local queries)
    for key, (title, body) in POLICIES.items():
        hints = TOPIC_HINTS.get(key, ())
        entries.append(
            KBEntry(
                knowledge_id=f"KB-LOCAL-{key.upper()}",
                version=KB_VERSION,
                domain="local",
                topic=title,
                source="模拟扣费客服业务手册",
                guidance=body,
                permission_limits=LOCAL_LIMIT,
                keywords=(title, *hints),
                policy_key=key,
            )
        )

    # 2. External financial subjects + field-level procedural steps
    for domain, cards in SUBJECTS.items():
        for card in cards:
            extra_steps = FIELD_STEPS.get(card.key, {})
            details = " ".join(extra_steps.values())
            guidance = card.step if not details else f"{card.step} {details}"
            entries.append(
                KBEntry(
                    knowledge_id=f"KB-{domain.upper()}-{card.key.upper()}",
                    version=KB_VERSION,
                    domain=domain,
                    topic=card.terms.split("|")[0],
                    source=card.source,
                    guidance=guidance,
                    permission_limits=EXTERNAL_LIMIT,
                    keywords=tuple(card.terms.split("|")[:8]),
                    pattern=card.terms,
                    policy_key=domain,
                )
            )

    # 3. Loan choosing & servicing guides
    for guide, title in ((CHOOSING, "贷款方案比较与选型"), (SERVICING, "已有贷款账单与还款调整")):
        combined = guide.default + " " + " ".join(c.step for c in guide.checks)
        kws = tuple(term for c in guide.checks for term in c.terms.split("|")[:4])
        entries.append(
            KBEntry(
                knowledge_id=f"KB-CREDIT-{guide.key.upper()}",
                version=KB_VERSION,
                domain="credit",
                topic=title,
                source=guide.source,
                guidance=combined,
                permission_limits=EXTERNAL_LIMIT,
                keywords=(title, "贷款", "借款", "还款", *kws),
                policy_key="credit",
            )
        )

    # 4. Verified glossary definitions
    for key, (pattern, text) in DEFINITIONS.items():
        entries.append(
            KBEntry(
                knowledge_id=f"KB-TERM-{key.upper()}",
                version=KB_VERSION,
                domain="glossary",
                topic=f"术语解释：{key}",
                source="通用金融与服务术语说明",
                guidance=text,
                permission_limits=EXTERNAL_LIMIT,
                pattern=pattern,
            )
        )

    # 5. High-frequency CSConv advisory domains (app troubleshooting, complaint handling, privacy)
    entries.extend(
        (
            KBEntry(
                knowledge_id="KB-SUPPORT-APP",
                version=KB_VERSION,
                domain="support",
                topic="应用闪退与页面上传排障",
                source="在线服务排障指引",
                guidance=(
                    "遇到应用闪退、卡顿、加载失败或上传附件无响应时，先确认出错的具体页面与操作步骤、"
                    "是否出现报错提示、手机系统或浏览器环境以及用户已经尝试过的办法（已试步骤不要重复建议）。"
                    "若重装、切换网络或更换浏览器后仍异常，建议记录出错时间、页面截图与系统版本并通过官方技术支持或人工渠道核查；"
                    "切勿重复提交支付或申请表单。"
                ),
                permission_limits=EXTERNAL_LIMIT,
                keywords=("闪退", "崩溃", "打不开", "加载失败", "上传", "附件", "图片", "报错", "卡死", "重装"),
                policy_key="support",
            ),
            KBEntry(
                knowledge_id="KB-SAFETY-PRIVACY",
                version=KB_VERSION,
                domain="local",
                topic="账户安全与敏感信息保护",
                source="安全合规准则",
                guidance=(
                    "切勿在聊天窗口索要或接收客户的登录密码、交易密码、短信验证码、身份证号、完整银行卡号或证件照片。"
                    "涉及账户被盗、异常扣款或需身份核验时，引导客户通过官方应用安全中心核对设备、修改密码并联系官方风控渠道。"
                ),
                permission_limits=LOCAL_LIMIT,
                keywords=("验证码", "密码", "身份证", "银行卡号", "盗刷", "诈骗", "被盗", "冻结", "风险"),
                policy_key="security",
            ),
        )
    )
    return tuple(entries)


CATALOG = _build_entries()
_COMPILED = {
    entry.knowledge_id: re.compile(entry.pattern)
    for entry in CATALOG
    if entry.pattern
}
_DOC_GRAMS = {
    entry.knowledge_id: _bigrams(f"{entry.topic} {' '.join(entry.keywords)} {entry.guidance}")
    for entry in CATALOG
}
_DF = {}
for _grams in _DOC_GRAMS.values():
    for _g in _grams:
        _DF[_g] = _DF.get(_g, 0) + 1
_N_DOCS = len(CATALOG)


def _query_text(text, history=(), context=None, receipt=None):
    parts = [text.strip()]
    receipt = receipt or {}
    if receipt.get("scope_label"):
        parts.append(str(receipt["scope_label"]))
    # For short follow-ups without topic switch, include the most recent advisory turn.
    if len(text.strip()) <= 28 and history and not (context and context.switched):
        last = history[-1]
        if last.get("event") in {"clarify", "policy", "scope_guidance"}:
            parts.append(last.get("user", "")[:80])
    return " ".join(p for p in parts if p)


def retrieve(text, history=(), context=None, event="", receipt=None, top_k=3, min_score=1.2):
    """Retrieve the most relevant versioned KB entries for grounding an advisory reply."""
    receipt = receipt or {}
    query = _query_text(text, history, context, receipt)
    q_grams = _bigrams(query)
    policy_key = receipt.get("policy", "")
    hits = []

    for entry in CATALOG:
        score = 0.0
        reasons = []

        if event == "policy" and policy_key and entry.domain == "local" and entry.policy_key == policy_key:
            score += 6.0
            reasons.append(f"exact_policy:{policy_key}")
        elif event == "scope_guidance" and policy_key and entry.domain == policy_key:
            score += 1.0
            reasons.append(f"scope_domain:{policy_key}")

        rx = _COMPILED.get(entry.knowledge_id)
        if rx and rx.search(query):
            score += 3.5
            reasons.append("pattern")

        kw_hits = [kw for kw in entry.keywords if kw and len(kw) >= 2 and kw in query]
        if kw_hits:
            score += min(4.0, 1.4 * len(set(kw_hits)))
            reasons.append("kw:" + ",".join(dict.fromkeys(kw_hits))[:32])

        if q_grams:
            overlap = q_grams & _DOC_GRAMS[entry.knowledge_id]
            if overlap:
                idf_sum = sum(math.log((_N_DOCS + 1) / (_DF.get(g, 1) + 1)) + 1.0 for g in overlap)
                norm = math.sqrt(len(q_grams) * max(1, len(_DOC_GRAMS[entry.knowledge_id])))
                lexical = 4.0 * idf_sum / max(1.0, norm)
                if lexical >= 0.35:
                    score += lexical
                    reasons.append("lexical")

        if score >= min_score:
            hits.append(KBHit(entry=entry, score=score, reason=";".join(reasons)))

    hits.sort(key=lambda h: (h.score, h.entry.domain == "local"), reverse=True)
    return hits[:top_k]


def format_evidence(hits, max_chars=520):
    """Render retrieved KB entries into a compact, traceable grounding block."""
    if not hits:
        return "（当前未检索到精确对应的业务条款，请基于常识给出通用核实路径并如实说明查询权限边界，切勿编造具体费率、时限或办理结果。）"
    lines = []
    used = 0
    for hit in hits:
        e = hit.entry
        snippet = f"[{e.knowledge_id}] {e.topic}（来源：{e.source}）：{e.guidance}"
        if used + len(snippet) > max_chars and lines:
            break
        lines.append(snippet)
        used += len(snippet)
    return "\n".join(lines)

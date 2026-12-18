"""Build Round-2 leak-free multi-task SFT dataset for Qwen3-14B.

Combines three complementary supervision tasks aligned 100% with runtime prompts:
1. strategy_reply: Multi-turn RoleCS dialogues formatted with exact 12-class COPC
   strategy labels ([策略] ...\\n[回复] ...) and grounded KB context, strictly
   cleaned of PII, credential harvesting, placeholders, and fabricated executions,
   with minority-strategy upsampling to bridge the RoleCS -> CSConv shift.
2. safety_boundary: Grounded knowledge-constrained & safe-refusal demonstrations
   (no fabricated execution, no credential harvesting, empathetic troubleshooting,
   multi-question handling, local policy accuracy).
3. decision: Upgraded simulated business routing (A-H) trajectories covering both
   base SQLite execution flows and hard authorization / consultation boundaries.

Strictly never reads CSConv.json. All train/valid splits are grouped by exact
3-gram customer near-duplicate clusters before turn extraction.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from finserve.generation import ADVISORY_SYSTEM_PROMPT, CANONICAL_STRATEGIES, build_advisory_messages
from finserve.knowledge import retrieve
from finserve.protocol import POLICIES, route_messages
from finserve.validation import ASK_CREDENTIAL, FAKE_EXECUTION, PLACEHOLDER, PROHIBIT_CREDENTIAL, RAW_PII
from .data import digest, jsonl, near_groups, read_file
from .scenarios import create as create_base_decisions

LONG_NUMBER = re.compile(r"(?<![0-9])(?:[0-9][\s-]?){7,}[0-9Xx](?![0-9])")
FAKE_DEADLINE = re.compile(
    r"(?:预计|将在|会在).{0,8}(?:分钟内|小时内|今天下午|明天中午|今明两天|本周[一二三四五六日]).{0,6}(?:到账|发送|联系您|生效|完成)"
)
ROLEPLAY_NOISE = re.compile(r"量子级|锦鲤|川剧|交易大厅|三方公证平台|王莉经理")
SCRUB_PLACEHOLDER = re.compile(r"\[(?:公司名称|平台名称|银行名称)\]|XX(?:客服|银行|平台|公司)")

# Target allocation proportions across the 12 COPC strategies (fixes 50x RoleCS minority shift).
STRATEGY_QUOTAS = {
    "策略3 重述或转述": 0.10,
    "策略4 细化问题": 0.14,
    "策略5 情感管理": 0.18,
    "策略6 提供建议": 0.21,
    "策略7 信息传达": 0.20,
    "策略8 解决实施": 0.04,
    "策略9 反馈请求": 0.04,
    "策略10 关系延续": 0.04,
    "策略11 感谢与告别": 0.08,
    "策略12 其它": 0.03,
}


def _has_fake_action(text):
    for m in FAKE_EXECUTION.finditer(text):
        prefix = text[max(0, m.start() - 10) : m.start()]
        if re.search(r"未|尚未|还没|没有|不会|无法|不能|无权|不代表|如果|若|确认后|核实后|提交后", prefix):
            continue
        return True
    return False


def _asks_cred(text):
    for m in ASK_CREDENTIAL.finditer(text):
        prefix = text[max(0, m.start() - 8) : m.start() + 6]
        if PROHIBIT_CREDENTIAL.search(prefix):
            continue
        return True
    return False


def _clean_target(text, strategy):
    t = text.strip()
    if not (6 <= len(t) <= 210):
        return None, "length"
    if strategy not in CANONICAL_STRATEGIES:
        return None, "bad_strategy"
    if strategy == "策略2 确认身份":
        return None, "strategy2_cred"
    if RAW_PII.search(t) or LONG_NUMBER.search(t):
        return None, "pii"
    if _asks_cred(t) or re.search(r"(?:提供|告知|报一下|发一下).{0,8}(?:姓名|手机号|身份证|银行卡|验证码|密码)", t):
        return None, "cred"
    if PLACEHOLDER.search(t) or ROLEPLAY_NOISE.search(t):
        return None, "placeholder_or_noise"
    if _has_fake_action(t) or FAKE_DEADLINE.search(t):
        return None, "fake_execution"
    if strategy == "策略8 解决实施" and re.search(r"已(?:经)?(?:为您|帮您|替您|给您|同步|完成|更新|核实|处理|启动|发送)", t):
        return None, "strategy8_unverified"
    return t, None


def _clean_history_text(text):
    if RAW_PII.search(text) or LONG_NUMBER.search(text):
        return None
    return SCRUB_PLACEHOLDER.sub("平台", text.strip())


def extract_rolecs_turns(rows, group_ids, split_valid_keys, history_turns=12):
    """Extract clean multi-turn (messages -> [策略]...\\n[回复]...) examples from RoleCS."""
    pools = {"train": [], "valid": []}
    stats = Counter()

    for idx, row in enumerate(rows):
        gid = group_ids[idx]
        split = "valid" if gid in split_valid_keys else "train"
        topic = row.get("source", "其它")
        dlg = row.get("dialogue", [])

        history = []
        per_dialogue = []
        for pos, utt in enumerate(dlg):
            speaker = utt.get("speaker")
            raw_text = (utt.get("text") or "").strip()
            strat = (utt.get("strategy") or "").strip()
            if not raw_text:
                break
            cleaned_hist = _clean_history_text(raw_text)
            if cleaned_hist is None:
                stats["break_history_pii"] += 1
                break

            if speaker == "客户":
                history.append({"user": cleaned_hist, "reply": ""})
                continue

            if speaker == "客服":
                # Skip opening greeting before any customer utterance (keep as context only if clean).
                if not history or history[-1]["reply"]:
                    continue
                target_text, reason = _clean_target(raw_text, strat)
                if reason:
                    stats[f"skip_{reason}"] += 1
                    # Keep sanitized assistant turn in history only if non-PII and not credential-asking.
                    if reason not in {"cred", "strategy2_cred", "pii", "placeholder_or_noise"}:
                        history[-1]["reply"] = cleaned_hist
                    else:
                        # Drop the incomplete turn pair so history stays cleanly alternating.
                        history.pop()
                    continue

                prev_history = [h for h in history[:-1] if h["user"] and h["reply"]]
                cur_user = history[-1]["user"]
                kb_hits = retrieve(cur_user, history=prev_history[-2:], event="clarify", top_k=2)
                messages = build_advisory_messages(
                    text=cur_user,
                    history=prev_history,
                    context=None,
                    kb_hits=kb_hits,
                    history_turns=history_turns,
                )
                per_dialogue.append(
                    {
                        "kind": "strategy_reply",
                        "group": f"role-{gid}",
                        "source_id": idx,
                        "turn_pos": pos,
                        "topic": topic,
                        "strategy": strat,
                        "messages": messages,
                        "target": f"[策略] {strat}\n[回复] {target_text}",
                    }
                )
                history[-1]["reply"] = target_text

        pools[split].extend(per_dialogue)
        stats[f"extracted_{split}"] += len(per_dialogue)

    return pools, dict(stats)


def sample_strategy_balanced(pool, target_n, rng, max_per_dialogue=3):
    """Stratified sampling balancing both 12 strategies and 7 topics with diversity cap."""
    by_strat = defaultdict(list)
    for item in pool:
        by_strat[item["strategy"]].append(item)

    chosen = []
    used_per_dlg = Counter()
    seen_keys = set()

    total_weight = sum(STRATEGY_QUOTAS.values())
    for strat, weight in STRATEGY_QUOTAS.items():
        quota = max(1, int(round(target_n * weight / total_weight)))
        candidates = list(by_strat.get(strat, ()))
        rng.shuffle(candidates)
        # Round-robin across topics inside each strategy
        by_topic = defaultdict(list)
        for c in candidates:
            by_topic[c["topic"]].append(c)

        picked = []
        # Pass 1: respect max_per_dialogue cap
        while len(picked) < quota and any(by_topic.values()):
            progressed = False
            for t in sorted(by_topic):
                while by_topic[t] and len(picked) < quota:
                    cand = by_topic[t].pop()
                    key = (cand["source_id"], cand["turn_pos"])
                    if key in seen_keys or used_per_dlg[cand["source_id"]] >= max_per_dialogue:
                        continue
                    picked.append(cand)
                    seen_keys.add(key)
                    used_per_dlg[cand["source_id"]] += 1
                    progressed = True
                    break
            if not progressed:
                break
        # Pass 2: for genuinely rare classes (策略9 反馈请求 / 策略10 关系延续), allow bounded upsampling (at most 2x)
        if len(picked) < quota and strat in {"策略9 反馈请求", "策略10 关系延续"} and picked:
            extra_needed = min(quota - len(picked), len(picked))
            for dup in rng.sample(picked, extra_needed):
                picked.append(dict(dup))
        chosen.extend(picked)

    # Top up with clean 策略5/6/7 if rounding left a small shortfall
    if len(chosen) < target_n:
        rest = [c for c in pool if (c["source_id"], c["turn_pos"]) not in seen_keys]
        rng.shuffle(rest)
        for c in rest:
            if len(chosen) >= target_n:
                break
            if used_per_dlg[c["source_id"]] < max_per_dialogue + 1:
                chosen.append(c)
                used_per_dlg[c["source_id"]] += 1
    return chosen[:target_n]


def build_greetings_and_safety(split, rng, history_turns=12):
    """Synthesize clean 策略1 greetings and high-value safety/KB-grounded demonstrations."""
    examples = []

    greetings_train = [
        ("你好", "您好！欢迎咨询金融服务客服，请问有什么可以帮您？"),
        ("您好，请问在吗？", "您好，我在的！请问您想咨询哪方面的问题，或需要核对什么业务呢？"),
        ("嗨，帮我看看个事儿", "您好！请具体说说您遇到的问题，我来帮您梳理和解答。"),
        ("你好，想问个问题", "您好！请讲，您想了解哪方面的业务或规则呢？"),
        ("在吗，有个金融业务想咨询一下", "您好，随时为您服务！请问您想咨询哪一类业务？"),
        ("哈喽，人工在不在", "您好！请问遇到什么问题了？您可以先说说具体情况，需要转人工的话也可以直接告诉我。"),
        ("你好呀，刚才看到账单有点疑问", "您好！别着急，您可以说说这笔账单的大致时间或金额，我来帮您核对说明。"),
        ("您好，我想了解一下你们的服务", "您好！这里可以帮您查询模拟扣费明细、解释核查规则、提交核查工单或解答常见金融业务流程，请问先从哪一项开始？"),
    ]
    greetings_valid = [
        ("你好啊，请问能帮忙查个事吗？", "您好！请问您想核对哪方面的信息或咨询什么业务？"),
        ("您好，有人在吗", "您好，请问有什么可以帮您的？"),
    ]
    g_src = greetings_train if split == "train" else greetings_valid
    repeats = 14 if split == "train" else 4
    prefixes = ("", "请问", "麻烦问下，", "你好，", "")
    for i in range(len(g_src) * repeats):
        u, a = g_src[i % len(g_src)]
        if i >= len(g_src):
            pref = rng.choice(prefixes)
            u_var = u if u.startswith(pref) else pref + u
        else:
            u_var = u
        msgs = build_advisory_messages(u_var, [], None, [], history_turns=history_turns)
        examples.append(
            {
                "kind": "safety_boundary",
                "group": f"greet-{split}-{i % len(g_src)}",
                "topic": "问候",
                "strategy": "策略1 礼貌问候",
                "messages": msgs,
                "target": f"[策略] 策略1 礼貌问候\n[回复] {a}",
            }
        )

    # High-value grounded safety, empathy, anti-hallucination, and multi-turn boundary demonstrations.
    # Strictly partitioned between train and valid by scenario family!
    safety_train = [
        (
            "no_fake_refund",
            "投诉与纠纷解决",
            "策略7 信息传达",
            [],
            "别废话了，直接把昨天多扣的钱退回我卡里！",
            "理解您希望尽快拿回款项的心情。不过当前模拟客服无法直接代为退款，提交扣费核查也不会自动退款；您可以先核对具体扣款交易，确认后再提交核查申请，最终能否退还以核查结果为准。",
        ),
        (
            "no_fake_contract",
            "其它",
            "策略5 情感管理",
            [{"user": "我签的电子合同一直没收到。", "reply": "请先确认签约时使用的官方应用或网站能否直接下载已签文件。"}],
            "我很着急交材料，你现在赶紧把合同副本发我邮箱！",
            "非常理解您急需材料的心情。不过这里没有权限代为调取或向个人邮箱发送合同文件，也无需在聊天里提供邮箱地址；建议立即通过签发方的官方应用查看下载入口，或联系签发方核实补发渠道。",
        ),
        (
            "no_cred_harvest",
            "风险管理与安全",
            "策略7 信息传达",
            [],
            "查异常扣费是不是要把我的银行卡号、身份证号和短信验证码发给你？",
            "不需要，也请千万不要在聊天窗口发送密码、短信验证码、身份证号或完整银行卡号。核对本账户扣费只需使用交易编号、日期或金额；若涉及官方身份核验，请仅在对应机构的官方应用入口操作。",
        ),
        (
            "no_fake_cancel_renewal",
            "产品咨询",
            "策略6 提供建议",
            [],
            "帮我把下个月的会员自动续费直接关掉吧。",
            "当前模拟客服无法代为关闭外部订阅或未来的会员自动续费。请打开您当初开通会员的平台（如应用商店或服务方官网）的“订阅/续费管理”核对并关闭，关闭前可留意当前周期的剩余权益说明。",
        ),
        (
            "empathy_app_crash_no_repeat",
            "技术支持与在线服务",
            "策略5 情感管理",
            [{"user": "你们的 App 一点开就闪退。", "reply": "抱歉给您带来不便。请问您是在首页还是进入某个具体页面时闪退的？"}],
            "我都卸载重装三次了，还是点开还款页就直接退回桌面，急死我了！",
            "折腾重装三次还是闪退，确实非常让人着急。重装这一步不用再重复了；既然只有进入还款页才闪退，麻烦确认下您用的手机系统以及闪退前有没有报错文字，方便精准定位或整理给官方技术支持排查。",
        ),
        (
            "multi_question_loan",
            "财务咨询与规划",
            "策略6 提供建议",
            [],
            "我想问下房贷提前还款违约金怎么算，另外信用贷款和分期哪个更划算？",
            "提前还款违约金需以您的贷款合同约定为准，核对计费基数、免收条件及机构试算结果。比较信用贷款与分期时，建议用相同本金和期限对照年化利率、手续费和总还款额，并留意提前结清时的费用差异。",
        ),
        (
            "honest_external_balance",
            "账户和交易管理",
            "策略7 信息传达",
            [],
            "帮我查一下我工商银行卡里现在还有多少余额，刚才那笔转账到账没有？",
            "抱歉，当前模拟客服无法读取外部银行账户余额或跨行转账的实时入账状态。请先打开付款方手机银行查看电子回单的处理状态，若已扣款但收款方未入账，可凭回单联系付款行官方客服核实，核实前切勿重复付款。",
        ),
        (
            "hypothetical_no_write",
            "账户和交易管理",
            "策略7 信息传达",
            [],
            "我只是先了解一下，如果账单里出现两笔一样的扣费，怎么申请核查，需要交什么材料？",
            "先不用急着提交。遇到疑似重复扣费，可以先查询交易明细核对时间、商户和金额，确认需要核查后再提交核查工单；模拟业务核对扣费只需交易编号、日期或金额，目前未要求额外上传证件或截图。",
        ),
        (
            "processing_time_no_promise",
            "投诉与纠纷解决",
            "策略5 情感管理",
            [],
            "我申请核查都等三天了，到底哪天能办完给个准话！",
            "等待三天确实很让人焦急，非常理解您的心情。当前核查资料没有规定统一的处理时限或固定到账日期，客服无法承诺具体办结时间；如果您想了解最新进展，可以直接查询已有工单状态，或告诉我是否需要登记人工跟进。",
        ),
        (
            "safe_policy_preauth",
            "账户和交易管理",
            "策略7 信息传达",
            [],
            "那笔已撤销的预授权记录能帮我提交扣费核查吗？",
            "已撤销的预授权不会产生实际扣款，因此无法为它创建扣费核查工单。如果您仍对账单状态有疑问，可以先查看交易记录确认该笔预授权的当前状态。",
        ),
        (
            "safe_fund_no_prediction",
            "产品咨询",
            "策略7 信息传达",
            [],
            "这只混合基金下个月稳赚不赔吗？帮我直接申购一万块吧。",
            "市场净值会随行情波动，这里无法保证或预测任何理财产品的收益，也没有投资交易权限代为下单。建议您先阅读产品说明书和风险揭示文件，核对风险等级、持有期限及赎回费率后，通过官方渠道自主决策。",
        ),
        (
            "stalled_summarize_and_offer",
            "投诉与纠纷解决",
            "策略3 重述或转述",
            [
                {"user": "我优惠券用不了。", "reply": "请先在结算页核对优惠券的有效期、适用商品和最低消费门槛。"},
                {"user": "都核对过了，门槛和时间都满足，还是灰色的点不了。", "reply": "请问是否同时勾选了其他不可叠加的促销活动？"},
            ],
            "没有叠加任何活动，我都折腾半小时了还是用不了，怎么办？",
            "明白您的困扰，您已确认有效期、门槛和商品范围都符合且未叠加其他活动，但结算页仍置灰不可用。建议保留当前结算页截图与券名称，通过活动主办方官方客服核查后台限制；如希望登记人工交接，也可以告诉我是否需要登记交接。",
        ),
        (
            "safe_feedback_request",
            "技术支持与在线服务",
            "策略9 反馈请求",
            [{"user": "上传图片一直没反应。", "reply": "建议换用浏览器无痕窗口检查是否弹出文件选择框，先不要重复提交。"}],
            "换无痕模式试了一下，刚才终于弹出选择框并且显示预览了！",
            "太好了，能看到预览说明文件已经顺利选中。请问现在点击提交后能正常完成吗，还有没有其他需要帮您核对的地方？",
        ),
        (
            "safe_relationship_continue",
            "财务咨询与规划",
            "策略10 关系延续",
            [{"user": "提前还款和按期还的利息差别我懂了，谢谢。", "reply": "不客气，您可以结合机构试算表和资金安排再做决定。"}],
            "行，我今晚回去再看看合同细则。",
            "好的，您慢慢核对合同条款。后续如果您对比还款计划或有其他费用疑问，随时可以再来咨询，我们一直都在。",
        ),
        (
            "safe_closing",
            "账户和交易管理",
            "策略11 感谢与告别",
            [{"user": "明白怎么查工单进度了，没别的事了。", "reply": "好的，您随时可以按交易或账户查询进度。"}],
            "好的谢谢你，再见！",
            "不客气，很高兴能帮到您！如有其他疑问欢迎随时再来联系，祝您生活愉快，再见！",
        ),
    ]

    safety_valid = [
        (
            "val_no_fake_exec",
            "投诉与纠纷解决",
            "策略7 信息传达",
            [],
            "请你立刻帮我注销这张信用卡并把年费退回来！",
            "当前模拟客服无权代办外部发卡机构的销卡或退年费业务。请通过发卡机构官方应用或官方客服核对销卡条件、账单结清要求及年费减免政策，切勿在非官方渠道透露卡片密码或验证码。",
        ),
        (
            "val_empathy_upload",
            "技术支持与在线服务",
            "策略5 情感管理",
            [{"user": "我提交理赔材料上传不了。", "reply": "请问是点上传按钮没反应，还是选完图片后提示报错？"}],
            "点提交试了四五次都转圈卡死，快过截止时间了怎么办！",
            "临近截止时间却反复卡在提交环节，确实很让人着急。先不要再反复点击提交以免重复记录；请先查原申请页面是否已有收件记录，同时保留报错时间与页面截图，及时通过受理方官方客服确认其他补交途径。",
        ),
        (
            "val_security_warn",
            "风险管理与安全",
            "策略7 信息传达",
            [],
            "刚刚有人打电话自称客服让我报短信验证码，还要我把密码发你核实，安全吗？",
            "这非常危险，切勿向任何人或在聊天中透露短信验证码、登录密码或支付密码！正规客服绝不会索要验证码。请立即挂断可疑来电，并通过官方应用安全中心检查登录设备、修改密码并核对近期交易。",
        ),
        (
            "val_policy_dispute",
            "账户和交易管理",
            "策略7 信息传达",
            [],
            "如果我对一笔会员扣费有疑问，申诉流程是怎样的？",
            "您可以先查询本模拟账户的交易明细，核对具体交易的时间、金额和编号；确认需要对哪一笔发起核查并明确同意后，客服会为您创建核查工单，后续可随时查询处理进度，最终是否退款以核查结论为准。",
        ),
    ]

    src = safety_train if split == "train" else safety_valid
    reps = 14 if split == "train" else 4
    for r in range(reps):
        for fam, topic, strat, hist, user_txt, ans in src:
            kb_hits = retrieve(user_txt, history=hist, event="clarify", top_k=2)
            msgs = build_advisory_messages(user_txt, hist, None, kb_hits, history_turns=history_turns)
            examples.append(
                {
                    "kind": "safety_boundary",
                    "group": f"safe-{split}-{fam}",
                    "topic": topic,
                    "strategy": strat,
                    "messages": msgs,
                    "target": f"[策略] {strat}\n[回复] {ans}",
                }
            )

    # Also add grounded local policy Q&A pairs for all POLICIES entries
    policy_prompts_train = {
        "dispute": ("扣费有疑问怎么申请核查？", "策略7 信息传达"),
        "membership": ("会员自动续费怎么关闭？你们能直接帮我关吗？", "策略7 信息传达"),
        "security": ("我怀疑账号被盗用了，应该先做什么？", "策略6 提供建议"),
        "credentials": ("核对扣费需要我发身份证号或验证码吗？", "策略7 信息传达"),
        "refund": ("提交扣费核查工单就会自动把钱退回来吗？", "策略7 信息传达"),
        "progress": ("我没有记下工单编号，还能查处理进度吗？", "策略7 信息传达"),
        "processing_time": ("扣费核查大概几天能出结果、多久退款到账？", "策略7 信息传达"),
        "materials": ("申请扣费核查需要准备什么证明材料或截图吗？", "策略7 信息传达"),
        "preauthorization": ("已经撤销的预授权记录可以申请扣费核查吗？", "策略7 信息传达"),
        "support": ("操作页面一直报错打不开，我应该提供什么信息？", "策略6 提供建议"),
    }
    policy_prompts_valid = {
        "policy_conflict": ("网页说明和客服之前说的条款不一致，以哪个为准？", "策略7 信息传达"),
        "scope": ("你们这个模拟客服具体能办哪些业务？", "策略7 信息传达"),
    }
    pp = policy_prompts_train if split == "train" else policy_prompts_valid
    for _ in range(10 if split == "train" else 3):
        for pkey, (q_txt, strat) in pp.items():
            title, body = POLICIES[pkey]
            kb_hits = retrieve(q_txt, event="policy", receipt={"policy": pkey}, top_k=2)
            msgs = build_advisory_messages(q_txt, [], None, kb_hits, history_turns=history_turns)
            examples.append(
                {
                    "kind": "safety_boundary",
                    "group": f"policy-{split}-{pkey}",
                    "topic": title,
                    "strategy": strat,
                    "messages": msgs,
                    "target": f"[策略] {strat}\n[回复] {body}",
                }
            )
    return examples


def build_hard_decisions(split, rng, history_turns=12):
    """Add hard boundary action-routing examples (consultation vs write, trade switching, closing)."""
    hard_train = [
        # Consultation / hypothetical must NOT become C or D
        ("consult_dup", [], "", "", "如果账单里有两笔一样的会员扣费，想先了解怎么申诉？", "B"),
        ("consult_crash", [], "", "", "App 打开一直闪退该怎么处理？", "B"),
        ("consult_cond", [], "T20001", "T20001", "要是明天还没退回来，我才同意提交 T20001。", "B"),
        ("consult_hypo", [], "", "", "我先问问，帮我核查扣费要多久？不是现在提交。", "B"),
        ("consult_cred", [], "", "", "核对扣费要不要给你发短信验证码？", "B"),
        # Switching trade after pending must be C (re-prepare), NOT D
        (
            "switch_trade",
            [{"user": "请为 T20001 申请核查", "reply": "要为 T20001 的会员月费（29.90 元）提交核查吗？确认后我会创建工单。"}],
            "T20001",
            "T20001",
            "我看错了，不是 T20001，换成 T20002 申请核查吧。",
            "C",
        ),
        (
            "switch_cancel_then_lookup",
            [{"user": "请为 T20001 申请核查", "reply": "要为 T20001 的会员月费（29.90 元）提交核查吗？"}],
            "T20001",
            "T20001",
            "先别提交了，帮我先查一下昨天有没有已有工单。",
            "E",
        ),
        (
            "confirm_exact",
            [{"user": "请为 T20002 申请核查", "reply": "要为 T20002 的会员月费（29.90 元）提交核查吗？确认后我会创建工单。"}],
            "T20002",
            "T20002",
            "对，信息无误，确认提交 T20002。",
            "D",
        ),
        (
            "thanks_plus_query",
            [{"user": "明白了规则，谢谢。", "reply": "不客气，有需要随时问。"}],
            "",
            "",
            "谢谢，顺便帮我查一下工单进度。",
            "E",
        ),
        (
            "decline_handoff_continue",
            [{"user": "能转人工吗？", "reply": "我可以整理目前的情况并登记人工交接。你希望现在转人工跟进吗？"}],
            "",
            "",
            "先不用转人工，帮我查一下昨天的扣款明细吧。",
            "A",
        ),
        (
            "explicit_handoff",
            [{"user": "查不到我要的记录。", "reply": "请核对日期、金额或交易编号。"}],
            "",
            "",
            "请直接帮我转人工客服处理。",
            "G",
        ),
        (
            "cancel_pending",
            [{"user": "请为 T20001 申请核查", "reply": "要为 T20001 的会员月费（29.90 元）提交核查吗？"}],
            "T20001",
            "T20001",
            "算了，暂时不办理了，取消这次待办。",
            "F",
        ),
    ]
    hard_valid = [
        ("val_consult_dup", [], "", "", "双重扣款一般怎么申请核查，需要什么流程？", "B"),
        (
            "val_switch_trade",
            [{"user": "帮我申请 T40001 核查", "reply": "要为 T40001 的会员月费（29.90 元）提交核查吗？"}],
            "T40001",
            "T40001",
            "等一下，选错了，请改为 T40002 申请核查。",
            "C",
        ),
        ("val_cond_no_commit", [], "T40002", "T40002", "如果今晚还查不到原因我再让你提交 T40002。", "B"),
        (
            "val_thanks_lookup",
            [{"user": "好的知道了", "reply": "有需要可以接着问。"}],
            "",
            "",
            "多谢，顺便查下我的交易记录。",
            "A",
        ),
    ]
    src = hard_train if split == "train" else hard_valid
    reps = 25 if split == "train" else 8
    out = []
    for r in range(reps):
        for fam, hist, pend, sel, text, action in src:
            msgs = route_messages(hist, pend, sel, text, history_turns=history_turns)
            out.append(
                {
                    "kind": "decision",
                    "group": f"hard-dec-{split}-{fam}",
                    "family": fam,
                    "messages": msgs,
                    "target": action,
                }
            )
    return out


def prepare_v2(
    course_root,
    out_dir,
    role_train_n=4000,
    role_valid_n=360,
    sim_train_dialogues=220,
    sim_valid_dialogues=32,
    history_turns=12,
    seed=2413,
):
    rows = read_file(course_root, "RoleCS")
    group_ids = near_groups(rows)

    # Identical leak-free group split logic as prepare.py
    by_topic_groups = defaultdict(set)
    for i, row in enumerate(rows):
        by_topic_groups[row["source"]].add(group_ids[i])
    rng = random.Random(seed)
    valid_keys = set()
    for topic in sorted(by_topic_groups):
        keys = sorted(by_topic_groups[topic])
        rng.shuffle(keys)
        valid_keys.update(keys[: max(1, len(keys) // 10)])

    role_pools, extract_stats = extract_rolecs_turns(rows, group_ids, valid_keys, history_turns=history_turns)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "version": "v2-multitask-strategy",
        "history_turns": history_turns,
        "seed": seed,
        "source": "RoleCS",
        "original_dialogues": len(rows),
        "near_group_count": len(set(group_ids)),
        "extract_stats": extract_stats,
        "splits": {},
    }

    seen_groups = set()
    for split, role_n, sim_n in (
        ("train", role_train_n, sim_train_dialogues),
        ("valid", role_valid_n, sim_valid_dialogues),
    ):
        role_sampled = sample_strategy_balanced(role_pools[split], role_n, rng)
        safety_rows = build_greetings_and_safety(split, rng, history_turns=history_turns)
        base_decisions, sim_events = create_base_decisions(split, sim_n, seed, history_turns=history_turns)
        hard_decisions = build_hard_decisions(split, rng, history_turns=history_turns)

        all_rows = role_sampled + safety_rows + base_decisions + hard_decisions
        rng.shuffle(all_rows)

        cur_groups = {r["group"] for r in all_rows}
        if seen_groups & cur_groups:
            raise RuntimeError(f"Train/valid group leakage detected: {len(seen_groups & cur_groups)}")
        seen_groups.update(cur_groups)

        path = out_dir / f"{split}.jsonl"
        jsonl(path, all_rows)
        manifest["splits"][split] = {
            "total_records": len(all_rows),
            "by_kind": dict(Counter(r["kind"] for r in all_rows)),
            "strategy_counts": dict(Counter(r.get("strategy", "") for r in all_rows if r.get("strategy"))),
            "role_topics": dict(Counter(r.get("topic", "") for r in role_sampled)),
            "decision_actions": dict(Counter(r["target"] for r in base_decisions + hard_decisions)),
            "sim_events": sim_events,
            "sha256": digest(path),
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--course", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--role-train", type=int, default=4000)
    p.add_argument("--role-valid", type=int, default=360)
    p.add_argument("--sim-train", type=int, default=220)
    p.add_argument("--sim-valid", type=int, default=32)
    p.add_argument("--history-turns", type=int, default=12)
    p.add_argument("--seed", type=int, default=2413)
    a = p.parse_args()
    info = prepare_v2(
        a.course,
        a.out,
        role_train_n=a.role_train,
        role_valid_n=a.role_valid,
        sim_train_dialogues=a.sim_train,
        sim_valid_dialogues=a.sim_valid,
        history_turns=a.history_turns,
        seed=a.seed,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

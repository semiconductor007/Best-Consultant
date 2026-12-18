"""Rebuild a read-only, bounded advisory context from visible conversation turns.

No free text, account identifiers or authorisation signals are carried forward.
Customer claims are not receipts. This module has no tool or database access.
"""
import re
from dataclasses import asdict, dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Fact:
    key: str
    turn: int
    source: str = "customer"
    value: str | int = "reported"


@dataclass(frozen=True)
class DialogueContext:
    turn: int
    topic: str = ""
    goal: str = ""
    previous_question: str = ""
    facts: tuple[Fact, ...] = ()
    corrected: bool = False
    switched: bool = False
    blocked: bool = False
    missing: tuple[str, ...] = ()
    stalled: bool = False
    pressure: bool = False
    pending: bool = False
    selected: bool = False
    completed_actions: tuple[Fact, ...] = ()

    def has(self, key):
        return any(f.key == key for f in self.facts)

    def value(self, key):
        return next((f.value for f in self.facts if f.key == key), None)

    def as_record(self):
        record = asdict(self)
        for key in ("facts", "completed_actions", "missing"):
            record[key] = list(record[key])
        return record


# A concrete problem with the upload control takes priority over the page name.
UPLOAD = re.compile(r"上传|(?:传|发送|添加|附上|选择|选取|提交).{0,5}(?:附件|材料照片|凭据|图片|文件|截图|相片|照片|凭证)|(?:附件|图片|截图|照片|文件).{0,5}(?:传不|发不|无法传|传上|选不了|加不上)")
FILE_STAGE = re.compile(
    r"(?:选[好完中定了]?|勾选|附加|补交|添加|挑选|拍好|加不上|选不了|附不上).{0,5}(?:照片|图片|附件|文件|扫描件|截图|相片|影像)"
    r"|(?:缩略图|文件预览|图片预览).{0,18}(?:提交|发送|选中)"
)
CRASH = re.compile(r"闪退|崩溃|(?:跳|退|回)到?(?:了)?(?:手机)?(?:桌面|主屏)|自动退出")
CHANNELS = {
    "app_store": r"app\s*store|苹果(?:的)?(?:商店|订阅|应用市场)|苹果(?:账户|账号).{0,5}订",
    "play_store": r"google\s*play|谷歌商店",
    "store": r"应用(?:商店|市场)|手机商店",
    "merchant": r"官网|官方网站|官方应用|商家自己的|服务商网站",
}
TRANSFER = re.compile(
    r"转[账帐]|转出|转过去|转给|汇款|汇[给过出]|收款[人方]|打款|打[给过]去|汇了|"
    r"(?:付款|付了|付完|付过|支付|钱付).{0,10}(?:对方|商户|卖家|他|她).{0,7}(?:没|未|收不到)"
)
SWITCH = re.compile(r"另外|再问|换个(?:问题|话题)|改问|先不说|别的事|顺便问|另一(?:笔|个问题)")
CORRECTION = re.compile(r"说错|记错|搞错|更正|纠正|不对[，,。]|不是.{0,15}(?:而是|[，,]是)|准确[地的]?说")
OTHER = re.compile(r"合同|理赔|保险|贷款|工单|积分|股票|挂失|快递|物流|验证码|忘记密码|催收|信用卡|分期|利率|基金")
PROTECTED = {"await_confirmation", "need_transaction", "offer_handoff", "tool_failed"}
GOALS = {
    "app_crash": "diagnose_crash", "upload": "diagnose_upload", "refund": "trace_refund", "transfer": "trace_transfer",
    "debit": "reconcile_charge", "renewal": "check_subscription",
    "application": "check_application", "contact": "recover_access",
    "receipt": "get_proof", "autopay": "check_collection", "records": "find_records",
}
TOPICS = (
    ("contact", r"(?:换|改|更换|绑定|解绑|更新).{0,8}(?:手机号|电话号码|联系方式|预留号码|旧号)"),

    ("records", r"流水|(?:交易|收支)(?:明细|记录)|对账单"),
    ("receipt", r"电子凭证|付款凭证|电子回单|交易凭证|支付凭证"),
    ("refund", r"退款|退费|退钱|没退回|退回来|退到原|原路退"),
    ("renewal", r"会员|续费|续订|订阅"),
    ("autopay", r"自动(?:划|扣|还|代扣)|代扣|补扣|约定还款"),
    ("debit", r"扣[款费]|付过|支付了|付了|扣了|扣[过掉]"),
    ("application", r"受理|补[交充]材料|申请|资料.{0,6}交|材料.{0,6}交"),
)
# A visible question selects a slot, never supplies its answer.
QUESTIONS = (
    ("upload_step", r"选.{0,5}文件|预览|上传|选择框"),
    ("renewal_target", r"续费|取消下次|今后|下次的"),
    ("debit_count", r"数额|两[条笔]|重复记录"),
    ("merchant_status", r"商家|商户|退款记录"),
    ("payer_status", r"付款端|付款方|转出方"),
    ("acceptance", r"受理|补资料|编号|登记"),
    ("old_contact", r"短信|旧号|旧的|原绑定"),
    ("export", r"保存|导出|下载"),
    ("crash_scope", r"其他页面|其他功能|别的页面"),
    ("reason", r"原因|提示"),
    ("period", r"哪个月|时间范围|月份|哪段时间"),
    ("generic", r"卡在哪|希望最后|最耽误|想办理|想咨询|说说|具体.*问题"),
)
# Only categorical observations. Keep all patterns local to their topic.
SIGNALS = {
    "app_crash": {
        "triggered": r"(?:进入|打开|点进|点开|点击|切到|切换到|跳转|访问).{1,14}(?:闪退|崩溃|退回|自动退出|桌面)|(?:页面|界面|页签|栏目|模块|中心|详情).{0,6}(?:闪退|崩溃|自动退出)",
        "launched": r"(?:正常|可以|能|顺利)(?:打开|启动|登录|进入首页)|(?:启动|登录|首页).{0,4}(?:正常|没问题)",
        "isolated": r"(?:别的|其他|其余|其它).{0,9}(?:正常|能用|没问题|没事|没毛病|能开)|(?:只有|仅在|就这).{0,6}(?:页|功能|模块)",
        "device": r"安卓|android|苹果|ios|鸿蒙|iphone",
        "restart": r"(?:已|刚|试过).{0,4}重启|重启(?:手机|设备|系统)?(?:过|了|后)",
        "current_version": r"最新(?:版|版本)|(?:已|刚).{0,4}(?:更新|升级)|(?:升级|更新)(?:过|了|到)",
    },
    "upload": {
        "submit": r"(?:点|按|点击|确认|最后|到|已|完成|卡在).{0,4}提交|提交(?:时|后|了|没|无|卡|这一步)",
        "preview": r"(?:能|有|已经|正常|出现|显示|看到|看得见).{0,4}(?:预览|缩略图)|(?:预览|缩略图).{0,5}(?:正常|能看|显示了|看得见|看得到|可见|出来了)",
        "button": r"(?:点|按|点击|按下).{0,5}(?:上传|添加|附件|选文件|选择文件)|(?:上传|添加附件).{0,3}按钮",
        "unresponsive": r"没(?:有)?(?:任何)?(?:反应|动静|响应|反馈)|无反应|无响应|不动|卡住|点不动|点不了|没弹出",
        "no_message": r"(?:没有?|无)(?:任何)?(?:错误|报错)?提示",
        "tried_network": r"(?:换成|切换到|换了|换过|改用).{0,6}(?:网络|流量|无线|wifi|wi-fi|热点|[45]g)|换网(?:了|过|后)",
        "browser": r"浏览器|chrome|firefox|edge|safari|谷歌|火狐",
        "format": r"png|jpe?g|heic|webp|pdf|bmp|gif|格式.{0,3}(?:符合|正确)",
        "size": r"\d\s*(?:[km]b|兆|[km](?![a-z]))|大小.{0,3}(?:符合|没超)",
        "alternate": r"(?:备用|备选|其他|别的|替代|另外的).{0,4}(?:链接|入口|途径|方法|渠道|方式)",
        "recovered": r"(?:已|终于|现在|可以|成功).{0,3}(?:上传成功|传上去|传好了)|上传成功了",
    },
    "renewal": {
        "future": r"只[^，。！,]{0,5}(?:今后|以后|往后|下次|未来|后续)|(?:关|停|取消|别再|不再|不要).{0,6}(?:续|扣|订阅)|不想再.{0,4}(?:扣|续)|不希望.{0,6}(?:续|扣)|到期不续",
        "keep_period": r"剩余|剩下|有效期|用到|到期前|当前周期|本期权益",
        "past": r"只[^，。！,]{0,5}(?:已经?扣|之前|刚才|昨天|上次)|不(?:要|想|用)?取消|保留续费",
    },
    "debit": {
        "processing": r"处理中|待处理|在途|未入账|还在处理|待入账",
        "same": r"同额|金额相同|都一样|一模一样|相同金额",
    },
    "refund": {
        "merchant_done": r"(?:商家|卖家|商户|订单|店|平台|对方).{0,9}(?:已退|已原路|退了|退完|成功|已完成)",
        "missing_credit": r"未到账|没(?:有)?(?:入账|到账|收到|退回|看到|到卡)|查不到|没退回",
    },
    "transfer": {
        "payer_done": r"转出(?:了|去)|(?:付款|转出|这边|我方|我这里|银行|回单|显示).{0,8}(?:成功|已完成|已扣|已汇出)",
        "missing_credit": r"没(?:有)?(?:到[账帐]|入账|收到|看见|看到)|未(?:到账|收到)|(?:对方|那边|收款人).{0,5}没有",
    },
    "application": {
        "supplement": r"待补|需补|要求补|通知补|提示补|缺材料|材料不[全齐]",
        "no_reference": r"(?:没|无|找不到|不知).{0,7}(?:编号|单号|受理号|回执|凭证)",
        "check_received": r"(?:有没|是否|想知道|想确认|怎么查|怎么确认).{0,9}(?:收|受理|登记)|收到了?没",
    },
    "contact": {"unavailable": r"销户|注销|停机|停用|作废|丢了|收不到|不能用|用不了|不能接收|没法收"},
    "receipt": {"no_export": r"只能?看|只能?查|仅能查|不能保存|下不[了来]|(?:没|不能|无法|找不到|不让).{0,6}(?:导出|下载|保存|打印)"},
    "autopay": {"funded": r"(?:补|转|存|充).{0,5}(?:足|够|进|上|钱|款|了)|余额.{0,3}(?:够了|足够|充足)"},
    "records": {"limited_period": r"只.{0,6}(?:月|年|天|周)|(?:月|年|周).{0,6}(?:空|没|查不到|看不到)|(?:查不到|看不到).{0,5}(?:月|年|周)"},
}
FOLLOWUP = re.compile(r"^(?:还是|仍然|就是|是的|没用|不行|不清楚|不知道|找不到|然后呢|那怎么办|怎么办|接下来|我试|我都试|都试|已经试|没有|没看到|用的|刚才|怎么弄|没明白|不懂|我不知道|我也不|我没法)")
HYPOTHETICAL = re.compile(r"如果|假如|要是|万一|假设|比如|是否会|会不会")


def _topic(line):
    upload = UPLOAD.search(line) or FILE_STAGE.search(line)
    if upload and not re.search(r"不是.{0,3}上传|不用上传|不想上传|已(?:经)?上传.{0,8}(?:成功|完成)|上传成功", line):
        return "upload"
    if CRASH.search(line) and not re.search(r"(?:没|不再|不会|没有|并未|未发生).{0,3}(?:闪退|崩溃|退出|退回)", line):
        return "app_crash"
    if TRANSFER.search(line):
        return "transfer"
    return next((k for k, pattern in TOPICS if re.search(pattern, line)), "")


def _facts(line, topic, turn):
    if HYPOTHETICAL.search(line):
        return {}
    facts = {key: Fact(key, turn) for key, rx in SIGNALS.get(topic, {}).items() if re.search(rx, line, re.I)}
    if topic == "app_crash":
        if re.search(r"(?:一|刚)?(?:打开|启动)(?:应用|软件|程序|app).{0,3}(?:闪退|崩溃|退出|退回)", line, re.I):
            facts.pop("triggered", None)
        if re.search(r"(?:没|未|需要|要不要|试试|能否).{0,5}重启|重启.{0,6}吗", line):
            facts.pop("restart", None)
        if re.search(r"(?:没|未|不是|需要|要不要).{0,5}(?:更新|升级|最新)|(?:更新|升级).{0,5}吗", line):
            facts.pop("current_version", None)
        if re.search(r"(?:其他|别的|其余).{0,8}(?:不正常|不能用|也闪退)", line):
            facts.pop("isolated", None)
    if topic == "renewal":
        for key, rx in CHANNELS.items():
            if (re.search(rx, line, re.I) and not re.search(r"(?:不是|不在|没在|没有通过|并非|是否|是不是).{0,8}(?:" + rx + ")", line, re.I)
                    and not re.search(r"(?:订购|订的|购买|开的|办理|续费).{0,3}[吗么]", line)):
                facts["channel"] = Fact("channel", turn, value=key)
                break
    if topic == "upload":
        if re.search(r"(?:看不到|没有|无法|不能|没显示|没出现|不显示|没看到).{0,5}(?:预览|缩略图)|(?:预览|缩略图).{0,5}(?:不可见|看不见|看不到|不显示|没有|无法)", line):
            facts.pop("preview", None)
            facts["no_preview"] = Fact("no_preview", turn)
        if re.search(r"(?:还没|没有|未|不能|没点|没按|没到|没法).{0,5}提交", line):
            facts.pop("submit", None)
        if re.search(r"(?:没|未|要不要|需要).{0,4}(?:换|切换|改用)|换.{0,9}吗", line):
            facts.pop("tried_network", None)
    if "past" in facts:
        facts.pop("future", None)
    if topic == "upload" and not re.search(r"没.{0,3}试|要不要试|没用过|还未|是否|试试|试.{0,8}吗", line):
        if (re.search(r"(?:换过|换了|切换了|改用|换成).{0,6}(?:浏览器|火狐|谷歌|chrome|edge|safari)|浏览器.{0,4}(?:换了|换过|试过|试了)", line, re.I)
                and not re.search(r"没.{0,4}换|还未换|要不要换|换.{0,8}吗", line)):
            facts["tried_browser"] = Fact("tried_browser", turn)
        if re.search(r"(?:试过|试了|用过|换过|打开了).{0,5}(?:无痕|隐私)|(?:无痕|隐私).{0,7}(?:试过|试了|不行|没用)", line):
            facts["tried_private"] = Fact("tried_private", turn)
        if re.search(r"试了|试过|尝试过|换过|反复", line):
            facts["attempted"] = Fact("attempted", turn)
    if topic in {"renewal", "debit"}:
        for key, rx, values in (
            ("date", r"前天|昨天|今天", {"前天":"two_days_ago", "昨天":"yesterday", "今天":"today"}),
            ("count", r"(?<!第)(?:[两二2](?:笔|条|次)|重复扣)", None),
            ("target", r"第[一二12]笔", {"第一笔":1, "第二笔":2, "第1笔":1, "第2笔":2}),
        ):
            matches = re.findall(rx, line)
            if matches:
                facts[key] = Fact(key, turn, value=values[matches[-1]] if values else 2)
        amount = re.search(r"(?<![\d.])(\d{1,7}(?:\.\d{1,2})?)\s*元", line)
        if amount:
            facts["amount_cents"] = Fact("amount_cents", turn, value=int(Decimal(amount[1]) * 100))
    return facts


def _advisory(row):
    receipt = row.get("receipt", {})
    return (not row.get("pending") and not row.get("selected") and not receipt.get("topics")
            and (row.get("event") == "clarify"
                 or row.get("event") == "policy" and receipt.get("policy") in {"support", "scope", "membership"}
                 or row.get("event") == "scope_guidance" and receipt.get("policy") in {"other", "banking", "credit"}))


def _question(reply):
    if not re.search(r"[？?]|请说明|请问|方便说|说说你希望", reply):
        return ""
    return next((key for key, rx in QUESTIONS if re.search(rx, reply)), "")


def _completed(previous, n):
    event = previous.get("event")
    record = previous.get("receipt", {})
    if event in {"lookup_tickets", "lookup_transactions"} and isinstance(record.get(event[7:]), list):
        return (Fact(event, n, "receipt"),)
    if event == "created" and all(record.get(k) for k in ("trade", "id", "status")):
        return (Fact(event, n, "receipt"),)
    if event == "handoff" and all(k in record for k in ("用户诉求", "已查情况", "待办")):
        return (Fact(event, n, "receipt"),)
    return ()


def derive_context(text, state):
    """Fold a contiguous advisory episode. Recompute on refresh, never trust cached summaries."""
    history = state.get("history", [])
    previous = history[-1] if history else {}
    turn = state.get("revision", len(history)) + 1
    pending, selected = bool(state.get("pending")), bool(state.get("selected"))
    blocked = pending or selected or previous.get("event") in PROTECTED
    if blocked:
        return DialogueContext(turn, blocked=True, pending=pending, selected=selected,
                               completed_actions=_completed(previous, turn - 1))
    rows = []
    # A read-only display can interrupt a correction to a reported amount or date.
    # Only carry the customer's words across unselected lists, never amounts/IDs
    # returned by the database. Limit the exception to a matching billing episode.
    billing_detail = (_topic(text) in {"", "renewal", "debit"} and not SWITCH.search(text)
                      and bool(_facts(text, "debit", turn)))
    for row in reversed(history[-12:]):
        if (billing_detail and row.get("event") == "lookup_transactions"
                and not row.get("selected") and not row.get("pending")
                and isinstance(row.get("receipt", {}).get("transactions"), list)):
            prior = row.get("user", "")
            if _topic(prior) in {"renewal", "debit"}:
                rows.append(row)
                break
            if _topic(prior) or not _facts(prior, "debit", turn):
                break
            rows.append(row)
            continue
        if not _advisory(row):
            break
        rows.append(row)
    topic, facts, question, stalled = "", {}, "", 0
    for n, row in enumerate([*reversed(rows), {"user": text}], turn - len(rows)):
        line = row.get("user", "").strip()
        corrected = bool(CORRECTION.search(line))
        if corrected:
            line = CORRECTION.split(line)[-1] or line
        direct = _topic(line)
        if topic == "renewal" and direct == "debit" and not SWITCH.search(line):
            direct = ""
        found = _facts(line, direct or topic, n)
        if topic == "upload" and not direct and question == "upload_step" and "unresponsive" in found and re.search(r"点|按|弹出", line):
            found["button"] = Fact("button", n)
        if (topic == "renewal" and question == "renewal_target" and not direct
                and re.fullmatch(r"(?:就|只要|我要|是|选)?(?:前|后)(?:一个|一种|一项|者)[。，！! ]*", line)):
            # The order differs across questions. Infer it only from the actual visible choices.
            choices = rows[turn - n].get("reply", "")
            future = re.search(r"续费|取消下次|今后|下次的", choices)
            past = re.search(r"已扣|已经扣|昨天|上一笔", choices)
            if future and past:
                key = "future" if ("前" in line) == (future.start() < past.start()) else "past"
                found[key] = Fact(key, n)
        switched = bool(SWITCH.search(line) or (direct and topic and direct != topic)
                        or (topic and not direct and (OTHER.search(line) or not (found or FOLLOWUP.search(line) or corrected))))
        if switched:
            topic, facts, question, stalled = direct, {}, "", 0
            found = _facts(line, direct, n)
        topic = direct or topic
        if "future" in found or "past" in found:
            facts.pop("future", None)
            facts.pop("past", None)
        if "no_preview" in found:
            facts.pop("preview", None)
        if "preview" in found:
            facts.pop("no_preview", None)
        if corrected and topic == "upload" and {"button", "submit", "preview"} & found.keys():
            for key in ("button", "submit", "preview", "unresponsive", "no_message"):
                facts.pop(key, None)
        progress = any(k not in facts or facts[k].value != v.value for k, v in found.items())
        facts.update(found)
        if n < turn:
            question = _question(row.get("reply", ""))
            stalled = stalled + 1 if row.get("event") == "clarify" and not progress else 0
    goal = GOALS.get(topic, "")
    missing = ()
    if topic == "upload":
        if not {"button", "preview", "submit"} & facts.keys():
            missing = ("upload_step",)
        elif "submit" in facts:
            missing = ("submission_record",)
        elif not {"unresponsive", "no_message"} & facts.keys():
            missing = ("feedback",)
    elif topic == "app_crash":
        if "triggered" not in facts:
            missing = ("trigger",)
        elif "isolated" not in facts:
            missing = ("crash_scope",)
    elif topic == "transfer" and "missing_credit" in facts and "payer_done" not in facts:
        missing = ("payer_status",)
    elif topic in {"renewal", "debit"} and "future" in facts:
        goal = "stop_renewal"
        missing = ("renewal_status", "validity") if "channel" in facts else ("billing_channel",)
    elif topic == "renewal" and "past" in facts:
        goal, missing = "review_charge", ("verified_transactions",)
    elif topic in {"renewal", "debit"} and "count" in facts:
        goal, missing = "reconcile_charge", ("verified_transactions", "consent")
    elif topic == "application" and "supplement" in facts:
        goal, missing = "identify_required_materials", ("notice",)
    return DialogueContext(turn, topic, goal, question, tuple(facts.values()), corrected, switched,
                           missing=missing, stalled=stalled >= 2 and not progress,
                           pressure=bool(re.search(r"着急|急用|赶紧|太慢|急着|受不了", text)),
                           completed_actions=() if switched else _completed(previous, turn - 1))

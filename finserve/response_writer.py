"""Render an already decided service event. This module has no model, store or tool access."""

import re

from .courtesy import ACK, GOODBYE, THANKS
from .communication_strategy import DEFINITIONS, REFINEMENTS, select_strategy


CRASH = re.compile(r"闪退|黑屏|白屏|崩溃|卡死|打不开|进不去|加载失败|一直.{0,3}(?:加载|转圈)")
ACCESS = re.compile(r"(?:登录|登陆|登不进|账号|账户|密码|验证).{0,9}(?:失败|锁|不了|不进|忘|找回)|忘记.{0,4}密码|收不到.{0,4}验证码|无法登[录陆]|登[录陆]不上|登不进")
CONTACTS = re.compile(r"催收|催款|骚扰电话|电话骚扰|骚扰.{0,6}(?:亲友|家人|同事)|爆通讯录|暴力催")
ADDRESS = re.compile(r"收[件货]地址|寄送地址|收件信息|账单地址|邮寄地址|改.{0,4}地址|搬家")
COMPLAINT = re.compile(r"投诉|服务态度|一直.{0,3}推诿|踢皮球")
TOPICS = (("crash", CRASH), ("access", ACCESS), ("contacts", CONTACTS), ("address", ADDRESS), ("complaint", COMPLAINT))
FOLLOWUP = re.compile(r"^(?:我|这个|那个|就是|是|不|没|有|那|对|嗯|还|已经|都|可|试|重[启装]|换|刚|目前|现在|之前|昨天|今天|直接|一|每次|打开|启动|进|点|苹果|安卓|鸿蒙|华为|小米|三星|iOS|Android|iPhone|系统|型号|版本|报错|提示|录音|截图|亲友|家人|同事|发货|找不到|看不到|怎么办|然后呢)", re.I)
CHANGE = re.compile(r"另外|换个问题|算了.{0,4}问|再问|说错了|先不说|说的是|我想问的是")
FINANCIAL = re.compile(r"退款|还款|转账|扣[款费]|贷款|理财|保险|积分|利率|余额|信用卡|工单")
DEVICE = re.compile(r"安卓|苹果手机|鸿蒙|华为|小米|三星|iPhone|Android|iOS", re.I)
APP_STEP = re.compile(r"一(?:点|打)开|一启动|启动时|启动就|刚打开|打开(?:之|以)?后|打开.{0,3}(?:黑屏|闪退)|点(?:进|开).{1,8}(?:页|按钮)|进(?:到|入).{1,8}页")
REINSTALL = re.compile(r"(?:已经?|刚|也|又|都|试过).{0,8}(?:重装|重新安装)|(?:重装|重新安装)(?:了|过|后)|卸载.{0,5}(?:再装|重装|装回)|(?:重装|重新安装).{0,4}(?:还是|依[旧然])")
CONTACT_PEOPLE = re.compile(r"家人|亲友|亲戚|父母|朋友|同事|单位|通讯录|联系人")
CLOSE = re.compile(rf"(?:{THANKS}|{ACK}|{GOODBYE})+")
PUNCT = re.compile(r"[\s，,。！!、；;～~]+")
# All rendered terms are a finite vocabulary. Arbitrary customer text, device IDs
# and contact details are never interpolated into a response.



def _topic(text):
    return next((key for key, pattern in TOPICS if pattern.search(text)), None)


def _conversation(text, history):
    """Inherit only adjacent customer detail on the same advisory issue."""
    topic = _topic(text)
    lines = [text]
    for old in reversed(history[-2:]):
        if CHANGE.search(lines[0]) or old.get("event") not in {"clarify", "scope_guidance", "policy"}:
            break
        previous = old.get("user", "")
        previous_topic = _topic(previous)
        if topic and previous_topic and topic != previous_topic:
            break
        if not previous_topic and (FINANCIAL.search(previous) or not FOLLOWUP.search(previous)):
            break
        if not topic and (FINANCIAL.search(text) or not FOLLOWUP.search(text)):
            break
        topic = topic or previous_topic
        lines.insert(0, previous)
    return topic, "。".join(lines)


def _technical(context, clarify):
    if APP_STEP.search(context):
        question = ("当时有报错文字，还是直接退回手机桌面？" if DEVICE.search(context)
                    else "方便说一下你用的是哪种手机系统吗？")
    else:
        question = "是在打开应用时就出问题，还是进入某个页面后才出现？"
    known_message = re.search(r"(?:没有|没显示|没有任何|没有出现).{0,3}(?:报错|提示)|直接退[回到].{0,3}桌面|(?:提示|显示)(?:为|是|了|“|「)|错误码", context)
    if known_message and APP_STEP.search(context) and DEVICE.search(context):
        question = "这个问题从更新应用后就出现了，还是之前也遇到过？"
    if REINSTALL.search(context) and not re.search(r"(?:还没|没有|未|不想|如果|要是|假如|需要|建议).{0,9}(?:重装|重新安装)|(?:重装|重新安装).{0,7}(?:吗|行不行|有没有用)", context):
        return "重装这一步先不用重复。" + question
    if clarify:
        return question
    return "可以先记下最后一个能正常打开的页面，方便定位出错的环节。" + question


def _contacts(context, clarify):
    people = CONTACT_PEOPLE.search(context)
    if not re.search(r"催[收款]|欠款|贷款|借款", context):
        return ("是想核实来电方的身份，还是希望对方停止来电？" if clarify else
                "可以保留来电时间和短信内容。如果对方自称来自某家机构，通过该机构公开的渠道核实并反映情况，不用在这里提供任何人的电话号码。")
    if people:
        intro = "能理解你对亲友联系方式的顾虑。"
        next_step = "可以通过借款机构公布的投诉入口，说明你希望对方只通过哪些方式联系你。"
    else:
        intro = ""
        next_step = "如果要反映催收方式，可以向借款机构的官方投诉渠道说明联系时间、频次，以及你希望对方怎样联系你。"
    if clarify:
        return intro + ("你最想先解决的是停止联系亲友，还是核实对方所说的欠款？" if people
                        else "你希望先核实来电方身份、核对欠款，还是投诉对方的联系行为？")
    return intro + next_step + "可以保留已有的通话记录或短信，这里不用发送任何人的电话号码。"


def _address(context, clarify):
    if re.search(r"账单地址", context):
        return ("你要改的是今后寄送账单的地址，还是一份已经寄出的账单？" if clarify else
                "可以在发卡机构的官方账户服务中核对账单寄送设置。如果账单已寄出，请向机构确认这一次能否改寄。")
    if not re.search(r"收[件货]|订单|包裹|快递|发货|物流", context):
        return "你要改的是某一笔订单的收货地址，还是账户资料里以后使用的默认地址？"
    if re.search(r"已经?发货|发出去了|已寄出|在途|运输中", context):
        return ("你的订单里还能看到修改地址的入口吗？" if clarify else
                "包裹发出后，先从这笔订单联系商户或承运方，凭运单确认能否改派。只改账户的默认地址可能不会更新这票包裹。")
    if re.search(r"未发货|还没.{0,2}发货|待发货", context):
        return ("订单里是没有修改入口，还是点进去后保存失败？" if clarify else
                "趁订单还没发货，可以先查看这笔订单能否修改收货地址。若页面不能改，直接从订单联系商户确认。")
    return "这笔订单现在显示待发货，还是已经有运单？是否已发出，会影响该联系商户还是承运方。"


def _access(context):
    if re.search(r"收不到.{0,4}验证码", context):
        return "验证码不要发到聊天里。页面提示发送失败，还是显示已发送、手机却没收到？"
    if re.search(r"忘记|忘了|找回|重置", context):
        return "你还能通过原绑定的手机号或邮箱完成验证吗？只需说明能否使用，不用提供号码或验证码。"
    return "登录时页面提示账号受限、密码不符，还是一直没有提示？描述提示文字就可以，请略去个人信息。"


def _baseline_reply(text, state, result):
    event, reply, receipt = result["event"], result["reply"], result["receipt"]
    if event not in {"clarify", "lookup_tickets", "policy", "scope_guidance"}:
        return reply
    previous = state["history"][-1] if state["history"] else {}
    if state.get("pending") or state.get("selected") or previous.get("event") in {"offer_handoff", "await_confirmation", "tool_failed", "need_transaction"}:
        return reply
    if event == "lookup_tickets":
        if receipt.get("tickets") != []:
            return reply
        words = PUNCT.sub("", text)
        if CLOSE.fullmatch(words):
            closing = "不客气。" if re.search(THANKS, words) else "好的。"
            return closing + reply
        if re.search(r"工单|进度|受理|处理到哪|\bK[0-9]{4,8}\b", text, re.I):
            return reply + "如果之前收到了工单号，可以用编号核对；没有编号也可以按对应的扣费记录查。"
        if CRASH.search(text):
            return reply + _technical(text, True)
        if ACCESS.search(text):
            return reply + _access(text)
        return reply
    policy = receipt.get("policy")
    if event == "policy" and policy != "support":
        return reply
    if receipt.get("topics") or re.search(r".{3}(?:另外|还想问|还想知道|同时想问|另一个问题).{3}", text):
        # A multipart answer may have a single receipt policy.
        return reply
    topic, context = _conversation(text, state["history"])
    clarify = event == "clarify"
    # Specialised wording only for a matching *already selected* advisory policy.
    if topic == "crash" and (clarify or policy == "support"):
        return _technical(context, clarify)
    if topic == "access" and (clarify or policy == "support"):
        return _access(context)
    if topic == "contacts" and (clarify or policy == "complaints"):
        tailored = _contacts(context, clarify)
        # Existing consent logic recognises the exact invitation in the last reply.
        if "是否需要登记交接" in reply:
            tailored += "如果希望由人工继续跟进，请告诉我是否需要登记交接。"
        return tailored
    if topic == "address" and (clarify or policy == "other"):
        return _address(context, clarify)
    if not clarify:
        return reply
    if topic == "complaint":
        return "你希望对方具体怎样处理这件事？如果已经投诉过，也可以直接说还有哪一点没解决。"
    for pattern, question in REFINEMENTS.values():
        if re.search(pattern, text):
            return question
    if re.search(r"着急|太慢|气[死坏]|失望|不耐烦|说过.{0,4}遍", text):
        return "听起来这件事已经耽误你不少时间了。现在哪一步最需要帮你弄清楚？"
    if re.fullmatch(r"(?:你好|您好|嗨|哈[啰喽]|在[吗么])(?:[呀啊哦，。？?！!～~\s])*", text):
        return "你好，你想咨询什么？"
    words = PUNCT.sub("", text)
    if CLOSE.fullmatch(words):
        if re.search(GOODBYE, words):
            return "好的，再见。"
        return "不客气，需要再核对时可以告诉我。" if re.search(THANKS, words) else "好的，有需要可以接着问。"
    if previous.get("event") == "clarify":
        return "可以先用一句话说说你希望最后做到什么；暂时不知道业务名称也没关系。"
    return "你具体卡在哪一步？可以说说刚才尝试做什么，以及当时看到了什么。"


# The keys refer to advisory moves, not customer values. No link or handling
# result can be invented from a customer's description of an external service.
CONTEXT_STEPS = {
    "crash_scope": "进入特定页面就退出，先判断影响范围。除这个页面外，其他功能能正常打开吗？",
    "crash_after_attempt": "已经检查过的步骤不用重复。请记下触发闪退的操作和发生时间，看看其他页面是否正常，方便向应用的官方支持说明故障范围。",
    "crash_isolated": "其他页面能用，排查可以集中在触发闪退的页面。先不用重复已做的排查，请把进入该页的步骤、发生时间、系统和应用版本提供给官方技术支持，方便复现。",
    "check_preview": "文件还没有显示预览，先检查所选附件的格式和大小是否符合当前页面要求，再核对页面是否有读取失败的提示。",
    "submit_after_attempt": "换过环境仍卡在提交环节，先别重复提交。请核对原申请的受理记录，若没有明确结果，向官方客服提供提交时间和页面现象，确认材料是否已收件。",
    "upload_step": "先定位附件上传卡在哪一步。点上传时能打开文件选择框吗？如果能打开，选好文件后留意有没有预览。",
    "browser_check": "浏览器设置或扩展可能影响上传，版本新也不能排除。点上传后有弹出文件选择框吗？如果没有，可先检查该网站是否有被拦截的提示。",
    "check_picker": "点上传没有反应时，先看有没有被遮住的文件选择窗口。若没有，在官方页面用无痕窗口检查能否打开选择框即可，先别重复提交。",
    "file_checked": "你补充了文件信息。如果点上传连选择框都不出现，文件还没被选中，先不用改图。可从官方应用检查同一笔业务是否支持添加附件。",
    "file_stage": "文件格式和大小要以页面要求为准。现在是选好文件后看不到预览，还是预览正常、提交时出错？",
    "preview_ready": "能预览说明已经选到了文件。现在是无法点提交，还是提交后没有反馈？先别重复提交。",
    "preview_submitted": "能看到预览只说明文件已选好。提交后没有明确结果，先核对原申请的提交记录或回执，确认前不要重复提交。",
    "check_submission": "请先核对这笔申请的提交记录或回执。页面没有明确结果时，向受理方核实是否收件，先别重复提交。",
    "alternate_channel": "我无法核实备用上传链接。请从服务方官方应用或官网进入原业务，查看是否有补交材料的入口。找不到时向官方客服核实渠道，不要把截图发到陌生链接。",
    "report_upload": "上传仍受阻，先不用重复已试的操作。请记下发生时间、页面和最后能完成的步骤，向服务方的官方客服核实其他交件方式。",
    "apple_subscription": "你提到是通过 App Store 订的，请在原 Apple 账户的订阅管理中找到这项会员，核对下次续订和当前有效期。关闭续订前先看生效说明，剩余权益能否继续使用以页面条款为准。",
    "play_subscription": "请用订阅时的 Google 账户，在 Google Play 的订阅管理中核对会员的下次续订和当前有效期。关闭续订前先确认何时生效以及剩余权益如何处理。",
    "store_subscription": "请从订阅时使用的应用商店账户进入订阅管理，核对续订状态、有效期和取消生效时间。剩余权益如何处理以该订阅的说明为准。",
    "merchant_subscription": "请在服务方官网或官方应用的会员订阅管理中核对续订状态和当前有效期。操作前先确认取消何时生效，能否保留剩余权益以该会员的说明为准。",
    "billing_channel": "只处理后续续订的话，先从订阅记录确认扣费渠道，再到对应平台的订阅管理中查看取消方式。操作后核对下次续订状态。",
    "review_charge": "先核对已扣的这一笔，保留原有续订设置。请从订阅订单对照账单里的商户、扣款时间和金额。",
    "compare_entries": "同一项费用出现两次还不能判断是否重复扣款。请先对照两条记录的时间、订单号和最终状态，再确定需要核查哪一笔。",
    "verify_entry": "先按账单中的时间和顺序核对你指的那一笔。仅凭顺序还不能确定实际交易，需要对上交易记录后再申请核查。",
    "pending_entry": "有一笔还在处理中，两条记录不一定都已扣款。请对照交易时间、订单号和最终入账状态，若两笔都已入账再向支付机构核实。",
    "refund_path": "商户显示已退，原支付账户还没看到入账。请从订单核对退款去向和退款凭据，再通过原支付渠道核实处理状态。",
    "payer_status": "对方还没收到钱，先不要重复付款。请看付款端这笔交易的详情，现在显示成功、处理中还是失败？",
    "transfer_proof": "付款端显示成功，收款方还没看到入账。先别再次付款，核对转账回单上的收款信息和处理状态，再通过付款机构的官方渠道查证。",
    "missing_materials": "待补充的具体项目要看受理方的通知。请核对申请详情和补件通知，若都没有列明，先向受理方确认缺哪项，再补交。",
    "check_acceptance": "可以先在原提交渠道查看申请记录或收件通知。没有编号也可以凭提交时间和业务类型向受理方核实是否收件。",
    "alternative_verification": "旧号无法接收短信时，请从官方账户服务查看是否有其他身份核验方式。若只能用旧号验证，请通过官方客服核实换绑流程，不用在这里发号码或验证码。",
    "get_proof": "记录能查看但无法导出时，可以从付款机构的官方帮助中核对电子回单的获取方式。若页面只支持查看，请向该机构确认如何申请凭证副本。",
    "check_collection": "补足余额后先核对是否已经补扣，或有扣款仍在处理中。结果不明确时，先向扣款机构核实补扣安排，避免重复付款。",
    "period_filter": "先看流水的起止日期是否覆盖要查的月份，再确认选中的是当时使用的账户。页面空白还不能说明那段时间没有交易。",
    "clarify_options": "目前还没能确定问题出在哪。可以从两个方向选一个：核对已经发生的记录，或了解接下来如何操作。只说其中一个方向就可以。",
}


def _render_strategy(plan, text, state, result):
    if plan.move == "context_step":
        intro = "知道你急着处理。" if plan.code == "EM" else ""
        return intro + CONTEXT_STEPS[plan.detail]
    if plan.move == "service_verbatim":
        return result["reply"]
    if plan.move == "baseline":
        return _baseline_reply(text, state, result)
    if plan.move == "missing_receipt":
        return "目前缺少可核对的回执，无法确认办理结果。"
    if plan.move == "greet":
        return "你好，你想咨询什么？"
    if plan.move == "close":
        if re.search(GOODBYE, text):
            return "好的，再见。"
        return "不客气，有需要可以再来问。" if re.search(THANKS, text) else "好的，有需要可以接着问。"
    if plan.move == "check_recovery":
        return "能打开就好。之前卡住的那一步，现在能正常完成了吗？"
    if plan.move == "define":
        return DEFINITIONS[plan.detail][1]
    if plan.move == "unknown_error_code":
        return "错误代码的含义取决于具体产品和页面。可以在该服务的官方帮助中按原代码查询，或把代码和出错步骤一并提供给官方客服。"
    if plan.move == "clarify_term":
        return "你指的是哪个词或哪条提示？可以只写那几个字，略去姓名、号码等个人信息。"
    if plan.move == "business_question":
        return REFINEMENTS[plan.detail][1]
    if plan.move == "acknowledge_pressure":
        return "听得出你希望事情尽快处理。现在哪一步最耽误你？知道具体卡点后，才好确定下一步。"

    if plan.move == "get_document":
        intro = "知道你急用这份文件。" if plan.code == "EM" else ""
        if plan.detail == "mail":
            checked = re.search(
                r"(?:收件箱|邮箱|垃圾(?:邮件|箱|信)).{0,15}(?:查|找|翻|搜|看|核对)(?:过|了|遍)"
                r"|(?:查|找|翻|搜|看|核对)(?:过|了|遍).{0,12}(?:收件箱|邮箱|垃圾(?:邮件|箱|信))"
                r"|(?:收件箱|垃圾(?:邮件|箱|信)).{0,8}(?:都没|也没|找不到|空的)", text)
            if checked and not re.search(r"如果|假如|要是|还没查|还没看|没查过|没找过|未查|需要查|已经收到|已经找到", text):
                return intro + "邮箱里没找到的话，可以从签发方的官方应用或官网查看已签文件能否自行下载，或请签发方核实投递渠道和发送记录。这里不能代发或催办，不用提供邮箱地址。"
            return intro + "先从签发机构的官方渠道核实是否已发送，以及登记的接收方式是否正确。若已发送，再查邮箱的垃圾邮件和过滤规则。这里不能代发文件，不用提供邮箱地址。"
        return intro + "可以先从签约时使用的官方应用或网站查看该笔业务的已签文件能否下载。找不到原件时，请签发方告知副本获取方式。这里不能代为调取或发送。"
    if plan.move == "track_delivery":
        intro = "等着收件却没有明确进展，确实让人着急。" if plan.code == "EM" else ""
        if plan.detail == "arrived":
            return intro + "在订单里打开签收详情，核对代收点或签收凭证。仍找不到时，可从订单联系承运方查询投递记录。"
        if plan.detail == "awaiting":
            return intro + "先通过订单联系发件方，核实是否已把包裹交给承运方。已有运单号也可能还没有揽收记录。"
        if plan.detail == "moving":
            return intro + "可以查看运单最近一次扫描的时间和地点。如果长时间没有更新，用运单号向承运方核实包裹在哪个环节。"
        return intro + "请先看订单的最新物流记录。有揽收记录就按运单联系承运方，只有订单或待揽收状态则先找发件方核实。"
    if plan.move in {"after_attempt", "diagnose_error"}:
        if plan.code == "EM":
            intro = "操作一直受阻，确实容易着急。"
        else:
            intro = ""
        if plan.move == "after_attempt":
            intro += "已试过的步骤先不用重复。可以记下出错时间和当时的操作，供服务方从对应记录里定位。"
        if plan.detail == "already_described":
            return intro + "触发操作和页面提示都清楚了。可将这两项一并交给服务方的官方帮助渠道，省去重复描述问题的时间。"
        if plan.detail == "trigger_and_message":
            return intro + "这一步每次都会出现同样提示，还是偶尔发生？"
        if plan.detail == "trigger_known":
            return intro + "当时页面出现了什么提示，还是没有任何文字？可以只说提示内容。"
        if plan.detail == "screen_known":
            return intro + "在这个页面上，是刚进入就出错，还是点了某个按钮后才发生？"
        if plan.detail == "message_known":
            return intro + "看到这个提示前，你最后进行的是哪一步操作？不用发送账户、密码或验证码。"
        return intro + "问题出现在哪个页面或操作环节？可以描述提示文字，把个人信息略去。"
    raise ValueError(f"Unknown reply move: {plan.move}")


def resolve_reply(text, state, result, context=None):
    """Return (customer reply, private decision) without mutating any input."""
    plan = select_strategy(text, state, result, context=context)
    reply = _render_strategy(plan, text, state, result)
    if result["event"] == "scope_guidance" and "是否需要登记交接" in result["reply"] and "是否需要登记交接" not in reply:
        # The service consumes this previously visible invitation on the next turn.
        reply += "如果希望由人工继续跟进，请告诉我是否需要登记交接。"
    if plan.move in {"service_verbatim", "missing_receipt"}:
        source = "business_receipt"
    elif plan.move == "baseline":
        source = "baseline"
    else:
        source = "strategy"
    audit = {"source": source, "strategy": plan.code if source == "strategy" else None,
             "move": plan.move, "detail": plan.detail}
    return reply, audit


def write_reply(text, state, result):
    return resolve_reply(text, state, result)[0]

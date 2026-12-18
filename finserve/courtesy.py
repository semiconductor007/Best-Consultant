"""Whole-turn acknowledgements and explicit endings before action routing."""

import re


THANKS = r"(?:非常|十分|太)?(?:谢谢|多谢|感谢)(?:你|您)?(?:的(?:帮助|解答|说明|提醒|回复))?(?:啦|了)?|辛苦(?:你|您)?了"
GOODBYE = r"再见|拜拜|就(?:先)?到这里(?:吧|了)?|(?:那就|先|就)这样吧|没有(?:别的|其他)问题了|没(?:有)?问题了|问题解决了"
ACK = r"明白(?:了)?|了解了|知道了|收到(?:了)?|好的?|好嘞|嗯"

# The response and strategy modules also use the three expressions above.
# Keep the extra vocabulary local to whole-turn action selection.
_THANKS = rf"{THANKS}|(?:谢谢|感谢)(?:你|您)?(?:的)?(?:提醒|帮助|解答|回复|建议|指导)"
_END = (
    rf"{GOODBYE}|回头见|(?:那就|就|那)?先这样(?:吧|了)?|"
    r"(?:那|咱们)?(?:今天)?(?:就|先|就先)?(?:说|聊|问|咨询)?到这(?:里|儿)?(?:吧|了|啦)?|"
    r"(?:下次|回头|改天)再(?:说|聊|见)|(?:都|已经)?(?:清楚|弄明白)了|"
    r"(?:我|那)?(?:暂时|目前|现在)?没(?:有)?(?:(?:别的|其他|其它|什么)?(?:问题|疑问|事))?了|"
    r"(?:这个)?(?:问题|事情)?(?:已经|都)?解决了(?:就行了?)?"
)
_DECLINE = r"(?:那|我)?(?:暂时|现在)?不(?:用|需要)了"
_LATER = (
    r"(?:那|好)?我(?:先|会|再|自己)?(?:去)?(?:等(?:等)?(?:看|一等|一下)?|"
    r"(?:看|查|检查)(?:一下)?(?:邮件|短信|通知|消息)(?:再决定)?|"
    r"(?:按照你说的|照着)?试试(?:看)?)|有(?:进展|需要|问题)我(?:会|再)(?:主动)?联系(?:你|您)?"
)
_ACK = (
    rf"{ACK}|{_LATER}|我?(?:明白|了解|知道|收到|懂|清楚)(?:了|啦)|行(?:了|的|吧)?|"
    r"(?:那)?我(?:先|再)?(?:去)?(?:试试(?:看)?|试一下|看看)|"
    r"(?:处理|回复|解决)(?:得|的)?(?:挺|很|真|非常)快(?:的|了)?"
)
COURTESY = re.compile(rf"(?:{_THANKS}|{_END}|{_DECLINE}|{_ACK}){{1,6}}")
ANSWERED = {
    "policy", "scope_guidance", "lookup_transactions", "lookup_tickets",
    "created", "existing_ticket", "ineligible", "handoff", "aborted", "acknowledged",
}


def closing_reply(text, state):
    history = state["history"]
    if state["pending"] or not history:
        return None
    last = history[-1]
    clarifying = last["event"] in {"clarify", "need_transaction"}
    if not clarifying and last["event"] not in ANSWERED:
        return None
    if last["event"] == "scope_guidance" and "是否需要登记交接" in last["reply"]:
        return None
    words = re.sub(r"[\s，,。！!、；;～~]+", "", text)
    if len(words) > 80 or not COURTESY.fullmatch(words):
        return None
    # A refusal can concern a previously selected transaction, even without a draft.
    declined = re.search(_DECLINE, words)
    if declined and (state.get("selected") or last["event"] == "need_transaction"):
        return None
    thanks = re.search(_THANKS, words)
    ending = re.search(_END, words)
    if clarifying and not (thanks or ending or declined or re.search(_LATER, words)):
        return None
    if ending:
        return "不客气，再见。" if thanks else "好的，再见。"
    return "不客气。" if thanks else "好的。"

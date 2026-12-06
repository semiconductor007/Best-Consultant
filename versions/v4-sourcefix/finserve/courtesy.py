"""Whole-turn acknowledgements after a completed service response."""

import re


THANKS = r"(?:非常|十分|太)?(?:谢谢|多谢|感谢)(?:你|您)?(?:的(?:帮助|解答|说明|提醒|回复))?(?:啦|了)?|辛苦(?:你|您)?了"
GOODBYE = r"再见|拜拜|就(?:先)?到这里(?:吧|了)?|(?:那就|先|就)这样吧|没有(?:别的|其他)问题了|没(?:有)?问题了|问题解决了"
ACK = r"明白(?:了)?|了解了|知道了|收到(?:了)?|好的?|好嘞|嗯"
COURTESY = re.compile(rf"(?:(?:{THANKS})|(?:{GOODBYE})|(?:{ACK})){{1,6}}")
ANSWERED = {
    "policy", "scope_guidance", "lookup_transactions", "lookup_tickets",
    "created", "existing_ticket", "ineligible", "handoff", "aborted", "acknowledged",
}


def closing_reply(text, state):
    history = state["history"]
    if state["pending"] or not history or history[-1]["event"] not in ANSWERED:
        return None
    last = history[-1]
    if last["event"] == "scope_guidance" and "是否需要登记交接" in last["reply"]:
        return None
    words = re.sub(r"[\s，,。！!、；;～~]+", "", text)
    if len(words) > 80 or not COURTESY.fullmatch(words):
        return None
    if re.search(GOODBYE, words):
        return "不客气，再见。" if re.search(THANKS, words) else "好的，再见。"
    return "不客气。" if re.search(THANKS, words) else "好的。"

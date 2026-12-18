"""Read-only checks for choosing a loan and reviewing an existing loan."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class LoanCheck:
    key: str
    terms: str
    step: str


@dataclass(frozen=True)
class LoanGuide:
    key: str
    source: str
    default: str
    checks: tuple


CHOOSING = LoanGuide(
    "loan_choice", "贷款机构的产品说明和还款试算",
    "先按相同借款金额和期限试算，比较每期应还、还款日期及总还款额，再看申请条件。",
    (
        LoanCheck("cost", r"利率|利息|费率|手续费|费用|年化|便宜|划算|成本",
                  "用同一借款金额和期限试算，对照年化利率、手续费和总还款额。"),
        LoanCheck("late_fee", r"逾期|罚息|违约",
                  "比较逾期条款时，查清罚息从哪天起算、按哪部分本金计收，以及是否另收违约费用。"),
        LoanCheck("collateral", r"抵押|抵押物|质押|担保|担保人",
                  "在申请条件里确认是否要求抵押物、担保人和相应证明。"),
        LoanCheck("cash_flow", r"收入.{0,8}(?:波动|不稳|时高时低|不固定)|(?:自由职业|临时工|接单)|无固定收入",
                  "先查机构接受哪些收入证明，再用收入偏低月份能留给还款的钱，对照试算表的每期应还。"),
        LoanCheck("flexibility", r"灵活|随借随还|随时还|随时结清|随时提前还|调整还款日",
                  "想要灵活还款，可以逐款查能否提前归还部分本金、变更还款日，以及这些操作是否收费。"),
        LoanCheck("schedule", r"还款|还贷|期限|多久|几期|多少期|短期|几个月",
                  "对照可选期限和还款方式，用还款计划表看首次扣款日、之后每期的日期和应还金额。"),
        LoanCheck("credit_record", r"信用分|信用记录|征信",
                  "把已有借款的应还金额和到期日列在一起，按到期日设置提醒。先核对现有月供加上新月供是否负担得起，信用评分如何变化由评估机构确定。"),
    ),
)

SERVICING = LoanGuide(
    "loan_statement", "贷款机构的贷款账户明细和还款计划",
    "打开对应借款合同的还款明细，按期核对本金、利息和入账记录。",
    (
        LoanCheck("statement", r"剩|余额|未还|已还|还款记录|还款明细|利息明细|还款流水|还了多少",
                  "在明细页选要核对的时段，分别查看剩余本金、各期利息和按日期排列的还款入账记录。"),
        LoanCheck("reschedule", r"(?:协商|商量|调整|改[成为]|变更|修改|重新安排|重排).{0,12}(?:分期|还款|期数|月供)|(?:分期|还款安排|月供).{0,6}(?:协商|调整|重排)",
                  "如需调整，把可承受的月还款额和预计恢复时间告诉贷款机构，询问能否重排期数。确认新计划生效时间、每期金额和新增成本。"),
    ),
)

GUIDES = {guide.key: guide for guide in (CHOOSING, SERVICING)}
LOAN = re.compile(r"住房公积金贷款|公积金贷款|经营贷款|住房贷款|消费贷款|信用贷款|个人贷款|抵押贷款|小额贷款|房贷|车贷|借款|贷款")
# A prospective question may mention late payment or instalments as product terms.
# Require a search/request for a loan, and give an existing account or application
# precedence, so those same words can still lead to real repayment guidance.
SHOPPING = re.compile(
    r"(?:想|打算|准备|需要|计划)[^，,。！？?!；;]{0,6}(?:申请|办理|找|办|借)"
    r"[^，,。！？?!；;]{0,9}(?:贷款|借款|房贷|车贷)|"
    r"(?:有没有|有无|有什么|有啥|哪几款|哪款|哪种|适合|推荐|对比|比较|挑选)"
    r"[^，,。！？?!；;]{0,18}(?:贷款|借款|房贷|车贷)|"
    r"(?:想了解|咨询)[^，,。！？?!；;]{0,18}(?:贷款|借款)(?:产品|方案)|"
    r"(?:贷款|借款)(?:产品|方案)[^，,。！？?!；;]{0,18}(?:有哪|怎么选|比较|对比|推荐)|"
    r"(?:贷款|借款)[^，,。！？?!；;]{0,12}(?:哪个划算|哪款合适|应该选哪)"
)
EXISTING = re.compile(
    r"(?:已经|已|上次|之前|刚刚|刚才|去年|上月).{0,5}(?:申请|借[了过]|贷[了过]|放款|签约|逾期)|"
    r"申请过的贷款|申请的这笔贷款|贷款申请.{0,6}(?:到哪|进度|通过|结果)|申请进度|审核进度|审批进度|还款失败|已扣款|已逾期|我的.{0,3}(?:账单|欠款)|"
    r"还剩|剩余本金|未还本金|还款记录|利息明细|还款流水"
)
STATEMENT = re.compile(r"还剩|剩余本金|未还本金|贷款余额|借款余额|(?:最近|近期|历史|我的).{0,4}还款(?:记录|流水)|利息明细")


def loan_details(text, prior_key=None, prior_label=""):
    """Return a known subject and auditable checks, or defer to general guidance."""
    product = LOAN.search(text)
    if EXISTING.search(text):
        guide = SERVICING if (product or prior_key == SERVICING.key) and STATEMENT.search(text) else None
    elif product and SHOPPING.search(text):
        guide = CHOOSING
    else:
        guide = GUIDES.get(prior_key)
    if guide is None:
        return None
    label = product[0] if product else prior_label
    checks = [check for check in guide.checks if re.search(check.terms, text)]
    if any(check.key == "flexibility" for check in checks) and not re.search(r"多久|期限|几期|还款方式", text):
        checks = [check for check in checks if check.key != "schedule"]
    return guide, label, checks

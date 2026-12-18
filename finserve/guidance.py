"""Read-only external service guidance grounded in a small procedural knowledge base.

Only predefined public business terms may be carried from user input into replies.
Each returned instruction is an exact knowledge-base excerpt kept in the receipt.
"""

import re
from dataclasses import dataclass

from .loan_guidance import loan_details
from .scope import GUIDANCE


@dataclass(frozen=True)
class Subject:
    key: str
    terms: str
    source: str
    step: str


SUBJECTS = {
    "credit": (
        Subject("prepay", "提前结清|提前结算|提前还贷|提前还款|部分提前还款", "贷款合同的提前还款条款和贷款机构的还款计划", "先确认是部分还款还是全部结清，再核对申请方式、费用和还款计划如何更新。"),
        Subject("installment", "现金分期|消费分期|账单分期|信用卡分期|分期付款|分期还款|分期", "办理机构的分期协议和账单", "对照期数、各期应还金额及费用；如已办理，可在账单中核对首期还款日。"),
        Subject("overdue", "逾期还款|还款逾期|逾期|还不上|还不清|无力偿还|协商还款|延期还款", "借款机构的账单及官方还款服务", "先核对未还金额和约定还款日；如需调整还款安排，可向借款机构询问可申请的方案及其影响。"),
        Subject("repay", "最低还款额|最低还款|自动还款|还款计划|还款日|还款账单|还款", "办理机构的账单和还款计划", "打开对应账单核对本期应还金额、还款日和已入账金额。"),
        Subject("record", "个人征信|征信报告|信用报告|信用记录|征信", "信用报告中的记录以及报送机构的官方说明", "先核对记录所属机构、业务和日期；发现与实际情况不符时，可向报送机构询问异议核实渠道。"),
        Subject("credit_limit", "临时额度|固定额度|信用额度|授信额度|贷款额度|提高额度|调整额度|提额|授信|额度", "授信机构的额度页面和授信协议", "先区分总额度、已用额度与可用额度，再查相应额度的申请条件或调整记录。"),
        Subject("loan", "住房公积金贷款|公积金贷款|经营贷款|住房贷款|消费贷款|信用贷款|个人贷款|抵押贷款|房贷|车贷|借款|贷款", "贷款机构的产品说明、合同和还款计划", "先找到对应贷款产品或合同，再核对申请条件、利率及还款安排。"),
        Subject("card", "信用卡账单|信用卡|贷记卡", "发卡机构的信用卡账单及领用合约", "先打开这张卡的账单或对应服务页面，核对业务名称和页面说明。"),
    ),
    "banking": (
        Subject("lost", "挂失|卡片丢失|银行卡丢了|丢卡|吞卡", "发卡机构的官方卡片服务", "请尽快从发卡机构官方渠道核实卡片状态及挂失方式，并检查近期交易。不要提供密码或验证码。"),
        Subject("unauthorized", "盗刷|非本人交易|不是我操作|不是本人操作|被骗|诈骗", "发卡或支付机构的官方交易记录及风险服务渠道", "先从官方入口保护账户、核对可疑交易，并通过官方渠道报告。请勿向来电或聊天对象提供验证码。"),
        Subject("transfer", "跨境汇款|国际汇款|跨行转账|跨行汇款|境外汇款|实时转账|手机银行转账|同行转账|转账|汇款", "付款机构的转账回单、交易详情和转账服务说明", "打开相应转账的电子回单，查看处理状态，再按回单所示渠道查询收款情况。"),
        Subject("refund", "订单退款|交易退款|支付退款|退款|退单|退货", "商户订单的售后记录和原支付渠道的交易明细", "先查看商户是否已发起退款，再到原支付渠道核对退款记录。两个页面对应的处理环节不同。"),
        Subject("card_service", "补办银行卡|更换银行卡|银行卡激活|信用卡激活|借记卡|储蓄卡|信用卡|银行卡|办卡|补卡|换卡|销卡|激活卡", "发卡机构的卡片办理说明", "先确认办理的是哪一类卡，再核对是否支持线上办理、所需材料和受理网点。"),
        Subject("withdraw", "跨行取款|跨行取现|无卡取款|现金取款|现金存款|存取款|取款|取现|存款|提现", "办理机构的业务说明及账户交易明细", "核对办理渠道、可用余额以及页面显示的限额或费用。"),
        Subject("fx", "结售汇|外汇兑换|外币兑换|购汇|结汇|换汇|汇率|外汇", "办理机构的外汇牌价和交易确认页", "先确认币种、买入或卖出方向，再看交易确认页列出的汇率和费用。"),
        Subject("payment", "快捷支付|扫码支付|第三方支付|移动支付|网银支付|自动扣款|代扣|刷卡|支付|扣款", "商户订单和支付机构的交易详情", "先比对商户订单状态与支付记录，核对支付时间、商户和金额是否对应。"),
        Subject("account", "绑定银行卡|解绑银行卡|绑卡|解绑|开户|销户|账户冻结|账户解冻|手机银行|网上银行|网银", "账户所属机构的账户服务说明", "在所属机构官方应用中找到对应账户服务，核对支持的办理渠道及身份核验要求。"),
    ),
    "products": (
        Subject("claims", "保险理赔|保险赔付|理赔|报案|赔付", "保单条款和承保机构的理赔指南", "先核对保障责任、除外责任以及报案和提交材料的要求。"),
        Subject("surrender", "保单退保|退保|退险", "保单的解除合同条款和承保机构的退保试算", "先核对解除合同后的保障终止时间及可退金额，再决定是否申请。"),
        Subject("insurance", "医疗保险|意外保险|商业保险|重疾险|医疗险|车险|寿险|保险|保单|投保", "承保机构的保险条款和保单", "对照保障范围、除外责任、保障期间及保费，确认条款是否适合自己的需求。"),
        Subject("redemption", "提前赎回|到期赎回|基金赎回|理财赎回|赎回|卖出", "产品说明书的赎回条款和销售机构的交易记录", "先区分提交申请、确认份额和资金到账这几个环节，再查看对应的开放日及费用。"),
        Subject("fund", "货币基金|指数基金|债券基金|股票基金|基金定投|基金|定投", "基金管理人公布的招募说明书和产品资料概要", "先核对投资范围、风险等级以及申购和赎回规则。"),
        Subject("investment", "理财产品|银行理财|结构性存款|定期存款|国债|债券|股票|贵金属|理财", "发行方的产品说明书和风险揭示文件", "先核对投资方向、风险、可持有期限及退出条件，再结合自己的资金安排判断。"),
    ),
    "offers": (
        Subject("coupon", "代金券|抵用券|优惠券|优惠码|折扣券|满减券|礼券|红包|满减|优惠", "活动规则和对应优惠详情页", "对照有效期、适用商户或商品以及使用门槛，再在结算页核对抵扣明细。"),
        Subject("points", "积分兑换|积分抵扣|积分商城|消费积分|积分", "积分明细和对应兑换规则", "分别查看积分流水、有效期及兑换条件；如已兑换，再查对应兑换订单。"),
        Subject("award", "返现|返利|返还奖励|抽奖|奖品|领奖|奖励|礼品|赠品|礼物", "活动规则、参与记录和奖励发放记录", "先核对参加的活动和参与记录，再按规则查看领取入口、发放安排或寄送记录。"),
        Subject("campaign", "促销活动|优惠活动|邀请活动|报名|签到|活动", "主办方的活动规则及个人参与记录", "核对活动时段、参与资格及完成条件，再查看自己的参与记录。"),
    ),
    "complaints": (
        Subject("dispute", "售后纠纷|服务态度|服务质量|消费纠纷|投诉|申诉|纠纷", "服务方的投诉渠道和已有受理凭证", "整理发生时间、问题经过和期望的处理结果；已提交过的，可凭受理记录查询进度。"),
    ),
    "other": (
        Subject("delivery", "修改收货地址|收货地址|物流|快递|配送|运单|包裹|发货", "对应订单的配送详情和承运方的物流记录", "先查看是否已发货和最近一条物流记录，再按记录联系商户或承运方核实。"),
        Subject("purchase", "退换货|换货|售后维修|保修|退货|商品订单|订单", "商户的订单详情和售后说明", "打开对应商品订单，核对履约状态、售后入口和凭证要求。"),
        Subject("invoice", "电子发票|增值税发票|开票|发票", "商户订单的开票服务及开票说明", "核对订单是否支持开票、发票类型和抬头要求；已申请的，可查询开票记录。"),
        Subject("recovery", "忘记登录密码|忘记密码|重置密码|找回密码|收不到验证码|账号被盗|帐号被盗", "对应服务方的官方账号找回入口", "使用官方找回入口核对可用的验证方式；原验证方式失效时，从同一服务方的账号申诉入口询问。不要向他人提供验证码。"),
        Subject("registration", "实名认证|身份认证|注册账号|注册账户|账号注册|注册|登录", "对应服务方官方应用的账户帮助页面", "先确认是注册、登录还是身份核验环节，再按页面的具体错误提示核对。不要发送证件号码或验证码。"),
    ),
}


@dataclass(frozen=True)
class Need:
    key: str
    title: str
    terms: str
    step: str


NEEDS = (
    Need("problem", "异常处理", r"报错|失败|不成功|提示错误|不能用|用不了|无法使用|怎么.{0,3}不了|没收到|没到账|未到账|未入账|不到[账帐]|没成功|不到账|没有到[账帐]|不给|一直.{0,3}(没|未)|重复扣", "保留出现问题的时间和页面提示，核对是否已有受理或扣款记录，再将不一致的地方交给对应机构核实。"),
    Need("fees", "费用", r"费用|收费|手续费|违约金|收不收费|免费|收多少钱|怎么收费|扣多少钱|费率|年费|服务费", "先看收费项目、计费基数和减免条件，再核对办理确认页列出的实际金额。"),
    Need("interest", "利息和利率", r"利息|利率|年化|计息|息费", "核对计息本金、起止日期以及标示的是年利率还是其他口径；试算时应沿用条款写明的口径。"),
    Need("limit", "限额", r"限额|上限|限额多少|最多.{0,4}(元|钱|次)|单笔.{0,4}(多少|金额)|每日.{0,4}(多少|金额)", "分别核对单笔和累计限额，并确认适用的账户及办理渠道。"),
    Need("material", "所需材料", r"材料|资料|证件|携带|带什么|需要.{0,3}证明|凭证要求", "按照对应业务的材料清单核对证件、业务凭证及提交方式；敏感资料只在机构的正式受理入口提交。"),
    Need("timing", "时间安排", r"多久|多长时间|啥时|几[天日号点]|何时|什么时候|期限|有效期|到期|截止|来得及|当天|几时|时间要求|还款日|到账时间|发放时间", "先找到规则中的起算节点，再核对截止时间及按自然日还是工作日计算。"),
    Need("status", "办理进度", r"进度|状态|查到哪|办到哪|处理到哪|发了没|到账了[吗没]|到哪[了儿]|有没有.{0,3}(发放|到账|通过)|审核结果|处理结果", "先查该笔业务的受理或交易记录，区分当前显示的状态与最终结果；记录未更新时，可凭受理凭证向机构查询。"),
    Need("eligibility", "适用条件", r"资格|条件|能不能|可不可以|能否|是否可以|适用|符合|支持.{1,6}吗|可以.{1,7}吗", "逐项对照适用对象、办理渠道和限制条件；是否符合须结合对应业务规则及个人实际情况核实。"),
    Need("cancel", "撤销或终止", r"能退吗|取消|撤销|撤回|撤单|终止|不想办|不想要|关闭", "先查看当前处理状态和撤销入口，再核对生效时间及可能产生的费用，确认后再决定是否操作。"),
    Need("risk", "风险和保障", r"风险|保本|会亏|亏损|保障范围|有保障|安全[吗么]|保证收益", "查看风险揭示、保障范围和例外条款；预期值或演示数值不能作为对个人结果的承诺。"),
    Need("meaning", "含义", r"是什么|什么是|啥意思|什么意思|指什么|什么叫|是指|解释[一下下]*|含义", "先看该名称在条款中的定义，再核对它对应的适用范围及例外。"),
    Need("compare", "区别", r"有何区别|区别|差别|有何不同|哪个更|哪种更|怎么选|如何选择|哪个好|哪个划算", "请把备选项的适用条件、成本、时间安排和限制按相同口径对照，再根据自己的用途判断。"),
    Need("amount", "金额核对", r"金额|多少钱|赔多少|还多少|退多少|余额|剩余本金|应还本金|返多少|得多少|领多少|少了|少给|不一致", "先确认金额对应的是哪一项，再逐项核对官方明细中的基数、调整项和合计。"),
    Need("channel", "办理渠道", r"哪里|在哪|哪个入口|找谁|怎么联系|去哪|哪个部门|网点|营业厅|线上办|线下办", "从对应机构的官方网站或应用进入该业务的服务页，核对线上入口或公布的受理网点。"),
    Need("procedure", "办理流程", r"怎么办理|怎么操作|如何办理|步骤|流程|怎样办|如何操作|怎么申请|如何申请|怎么弄|怎么用", "请依次核对办理前提、提交入口和结果查询方式，并保存受理凭证。"),
)

# Field-level instructions when a particular source can answer a more precise
# question. These are checks the customer can perform, never terms of a provider.
FIELD_STEPS = {
    "prepay": {
        "meaning": "提前还款指在原约定日期前归还部分或全部欠款；还款后的剩余金额和安排可在更新后的还款计划中核对。",
        "amount": "将提前还款的入账明细与更新后的还款计划对照，分别核对已归还本金、利息和剩余本金。",
        "timing": "区分申请日、实际扣款日和下一期还款日；以机构更新的还款计划核对后续各期日期。",
        "fees": "查合同是否约定提前还款费用、计费基数与免收条件，再和机构的结清或部分还款试算逐项比对。",
    },
    "installment": {
        "meaning": "分期是把一笔应付金额按约定拆到不同期次支付，比较方案时应同时看各期金额和总成本。",
        "fees": "核对分期本金、期数、各期费用和总还款额，再确认提前结清时费用如何处理。",
    },
    "repay": {"timing": "分别核对账单上的到期还款日、资金扣划时间和实际入账日期。"},
    "credit_limit": {"eligibility": "核对当前额度类型、调整申请入口及页面列出的申请条件；审批结果需由授信机构确认。"},
    "transfer": {
        "limit": "打开对应账户的转账限额设置，查看是否能分别设置单笔、日累计或月累计限额。如需调整，选定周期和金额后核对生效时间；找不到所需周期或修改入口时，可向付款机构确认。",
        "timing": "在回单上确认受理时间和转账方式，再按付款机构对该方式的处理说明核对预计到账时间。",
        "problem": "先看付款方是否已扣款及回单的处理状态；已扣款又未到账时，凭回单向付款机构核查，核实前避免重复付款。",
        "fees": "核对转出和收款渠道、币种，以及确认页面列出的转账或汇款费用。",
    },
    "refund": {
        "timing": "用退款记录确认商户发起时间，再核对支付渠道公布的到账安排和原支付账户的入账明细。",
        "status": "先查商户退款记录是否已发起，再查原支付账户有无对应的退款入账。",
    },
    "redemption": {
        "meaning": "赎回是向产品方申请将持有份额按规则兑回资金；提交申请、确认份额和资金到账是不同环节。",
        "timing": "在赎回记录中确认申请日及份额确认状态，再查产品对确认日和资金到账日的分别说明。",
        "fees": "用份额持有时间和赎回金额对照产品的赎回费率表，再核对交易确认单上的实际费用。",
    },
    "claims": {"material": "先找到保单对应险种的理赔清单，核对申请身份、事故经过和损失证明分别需要哪些凭证。"},
    "coupon": {
        "channel": "打开领取这张券的活动页或券包，进入对应券的使用说明；订单结算页可核对能否实际抵扣。",
        "eligibility": "对照券面写明的适用商品或商户、最低消费金额与可用时段，再核对订单是否满足。",
        "problem": "打开结算页查看不可用原因，逐项对照券的有效期、商品范围、门槛及能否与其他优惠同时使用。",
        "timing": "核对券的领取时间和实际使用期限，这两个时间窗口可能不同。",
        "amount": "在订单结算明细中找到优惠抵扣项，再同券面金额和使用门槛对照。",
    },
    "points": {
        "timing": "如是积分本身，核对入账日及到期规则；如已兑换商品，查看兑换订单的发货或到账记录。",
        "amount": "按积分流水核对获得、兑换、过期等变动，再对照对应活动的计算规则。",
    },
    "award": {
        "timing": "查规则写明从完成任务、活动结束还是领取成功开始计算，再核对个人奖励或寄送记录。",
        "problem": "核对参与记录、任务完成情况以及是否还需要主动领取，再从主办方的活动服务入口反馈。",
    },
    "delivery": {"status": "用订单里的运单号查询最近一条物流记录；已付款但没有运单时，先向商户核实是否发货。"},
}

PRIORITY_SUBJECTS = {"unauthorized", "lost", "recovery", "redemption", "claims", "prepay"}

GENERIC_SUBJECTS = {
    "credit": ("贷款或还款业务", "办理机构的贷款合同和还款计划"),
    "banking": ("账户与支付业务", "账户所属机构的业务说明和交易记录"),
    "products": ("金融产品", "发行方的产品说明书和风险揭示文件"),
    "offers": ("活动权益", "主办方公布的活动规则及参与记录"),
    "complaints": ("投诉事项", "服务方的投诉渠道和已有受理凭证"),
    "other": ("这项业务", "对应服务方公布的业务说明"),
}

SUBJECT_PATTERNS = {
    topic: [(card, re.compile(card.terms)) for card in cards]
    for topic, cards in SUBJECTS.items()
}
NEED_PATTERNS = [(card, re.compile(card.terms)) for card in NEEDS]
FOLLOWUP = re.compile(r"^(那|那么|还有|也|如果|请问|这个|这项|它|刚才|上面|然后|所以|具体|如果是|请再|能再|再说|还需要|需要|多久|可以|能不能|手续费|在哪里|什么|为什|怎么|如何)")
CORRECTION = re.compile(r"不是.{1,38}?[，,。；;]?(?:我(?:是)?想(?:问|了解)(?:的)?(?:是)?|我(?:问|关心)的是|而是|是指|我要问的是)")
OMITTED_SUBJECT = re.compile(r"(?:不是(?:要|想)?问|不(?:用|想|需要)(?:再)?(?:问|谈|说|讲|了解)).{1,38}?(?:[，,；;。]|$)")
QUESTION_CLAUSE = re.compile(r"[？?]|怎么|如何|能否|能不能|可不可以|为什么|何时|多久|多少|哪些|什么|哪里|在哪|需要.{0,7}吗|是否|吗[啊呢呀]?$")
CLAUSE_BREAK = re.compile(r"[，,。！？!?；;\n]+")
QUALIFIERS = re.compile(r"手机银行|网上银行|银行柜台|自助机|自动柜员机|ATM|支付宝|微信支付|云闪付|境外|境内|跨行|同行|单笔|每日|每天|首次|异地|门店|线下|线上|工作日|节假日|周末|上周|上月|昨天|前天|今天|明天|下周|周[一二三四五六日]")
CONTINUE = re.compile(r"^(?:那|嗯|好的?|行|你)?[，, ]*(?:请)?(?:继续(?:说|讲|解释)?|再(?:说说|说一[遍下]|解释一下)|具体(?:说说|讲讲))[呢吗呀啊？?。!！ ]*$")
ALREADY_CHECKED = re.compile(r"(?:已经|之前|刚才|刚刚|早就)(?:按照.{0,8})?(?:看过|查看过?|查过|核对过?|试过|问过|反馈过|联系过)|(?:页面|明细|说明|记录).{0,4}(?:已经|都)?(?:看过|查过|核对过)")
ESCALATE_INFO = "如果已有记录仍解释不了问题，可向对应机构提交受理时间、页面状态和具体疑点，请其按该笔业务核实。"
PRODUCT_LIMITS = (
    (re.compile(r"稳赚|包赚|必涨|(?:一定|保证|肯定|预测).{0,8}(?:涨|赚|收益)|(?:明天|下周|下月).{0,6}(?:会涨|会不会涨)"),
     "products.return_prediction", "市场价格会波动，这里无法保证或预测某只产品的收益。"),
    (re.compile(r"(?:替我|帮我|给我|代我|代为).{0,6}(?:买入|购买|申购|卖出|赎回|下单)"),
     "products.order_execution", "这个客服没有投资交易权限，无法代为下单。"),
)


def _subject(text, topic):
    matches = []
    for index, (card, pattern) in enumerate(SUBJECT_PATTERNS[topic]):
        for match in pattern.finditer(text):
            # Prefer a specific subject over a broad domain name appearing beside it.
            matches.append((card.key in PRIORITY_SUBJECTS, len(match[0]), -index, match.start(), card, match[0]))
    if matches:
        *_, card, label = max(matches, key=lambda hit: hit[:-2])
        return card, label
    return None, ""


def _needs(text):
    fragments = [fragment for fragment in CLAUSE_BREAK.split(text) if fragment.strip()]
    if not fragments:
        return []
    ranked = []
    for index, (card, pattern) in enumerate(NEED_PATTERNS):
        hits = [i for i, part in enumerate(fragments) if pattern.search(part)]
        if hits:
            # Explicit questions precede background details; eligibility is frequently
            # just a grammatical wrapper around another, more informative question.
            rank = max((bool(QUESTION_CLAUSE.search(fragments[i])), i) for i in hits)
            ranked.append((rank, card.key != "eligibility", -index, card))
    ranked.sort(key=lambda hit: hit[:3], reverse=True)
    chosen = [entry[3] for entry in ranked]
    if len(chosen) > 1:
        main = [card for card in chosen if card.key not in {"eligibility", "procedure"}
                or any(word in text for word in ("条件", "资格", "流程", "步骤"))]
        chosen = main or chosen[:1]
    return chosen[:2]


def _single_answer(topic, current, history, compact=False):
    previous = history[-1] if history and history[-1].get("event") == "scope_guidance" else {}
    receipt = previous.get("receipt", {})
    old_topic = receipt.get("scope_context_policy", receipt.get("policy"))
    if old_topic not in SUBJECTS:
        old_topic = None
    card, label = _subject(current, topic)
    needs = _needs(current)
    followup = not card and not re.search(r"换个|换一个|另[一有]|另一|另外[想要问]|还有个", current) and (
        FOLLOWUP.search(current) or CONTINUE.fullmatch(current) or (len(current) <= 28 and needs)
    )
    inherited = False
    if followup and old_topic and not any(
        _subject(current, other)[0] for other in SUBJECTS if other not in {topic, old_topic}
    ):
        own_card, own_label = _subject(current, old_topic)
        if not own_card:
            own_card, own_label = _subject(receipt.get("scope_label", ""), old_topic)
            if not own_card:
                own_card, own_label = _subject(previous.get("user", ""), old_topic)
        if own_card or old_topic == topic:
            topic, card, label = old_topic, own_card, own_label
            inherited = True
            if not needs and CONTINUE.fullmatch(current):
                old_needs = receipt.get("needs") or [need.key for need in _needs(previous.get("user", ""))]
                needs = [need for need in NEEDS if need.key in old_needs][:2]
    loan = loan_details(current, receipt.get("loan_guide") if inherited else None,
                        receipt.get("scope_label", "")) if topic == "credit" else None
    default_label, default_source = GENERIC_SUBJECTS[topic]
    label = label or default_label
    source = card.source if card else default_source
    source_id = f"{topic}.{card.key if card else 'general'}.source"
    if card and card.key == "transfer" and any(need.key == "limit" for need in needs):
        source = "付款机构官方应用中的转账限额设置和限额说明"
        source_id = "banking.transfer.limit_source"
    qualifiers = list(dict.fromkeys(QUALIFIERS.findall(current)))
    if inherited and not qualifiers:
        qualifiers = receipt.get("scope_qualifiers", []) or QUALIFIERS.findall(previous.get("user", ""))
    qualifiers = [value for value in qualifiers if QUALIFIERS.fullmatch(value) and value not in label][:2]
    if loan and (loan[2] or not inherited or CONTINUE.fullmatch(current)):
        guide, label, checks = loan
        if inherited and not checks and CONTINUE.fullmatch(current):
            checks = [check for check in guide.checks if check.key in receipt.get("needs", [])]
        checks = checks[:1 if compact else 3]
        intro = (f"比较{label}时，具体条款和金额以{guide.source}为准。"
                 if guide.key == "loan_choice" else f"这笔{label}的记录需要在{guide.source}中查询。")
        evidence = [{"id": f"credit.{guide.key}.source", "text": guide.source}]
        for check in checks:
            evidence.append({"id": f"credit.{guide.key}.{check.key}", "text": check.step})
        if not checks:
            evidence.append({"id": f"credit.{guide.key}.steps", "text": guide.default})
        if not compact and ALREADY_CHECKED.search(current):
            evidence.append({"id": "general.followup", "text": ESCALATE_INFO})
        reply = intro + "".join(item["text"] for item in evidence[1:])
        return reply, {
            "policy": topic, "subject": GUIDANCE[topic][0], "scope_label": label,
            "scope_qualifiers": qualifiers, "needs": [check.key for check in checks],
            "evidence": evidence, "context_used": inherited, "loan_guide": guide.key,
        }
    if any(need.key == "compare" for need in needs):
        peer = next((p.search(current)[0] for c, p in SUBJECT_PATTERNS[topic] if c != card and p.search(current)), None)
        if peer:
            label = f"{label}与{peer}"
    if compact:
        needs = needs[:1]
    context = "你提到" + "、".join(qualifiers) + "。" if qualifiers else ""
    evidence = [{"id": source_id, "text": source}]
    field_steps = FIELD_STEPS.get(card.key, {}) if card else {}
    if needs:
        focus = "和".join(need.title for need in needs)
        intro = f"{context}{label}的{focus}可以查{source}。"
        for need in needs:
            if need.key in field_steps:
                evidence.append({"id": f"{topic}.{card.key}.{need.key}", "text": field_steps[need.key]})
            else:
                evidence.append({"id": f"need.{need.key}", "text": need.step})
    else:
        intro = f"{context}针对{label}，可以查{source}。"
    if card and (not needs or not compact and len(needs) == 1 and needs[0].key not in field_steps
                 and needs[0].key in {"procedure", "problem", "status", "eligibility", "channel"}):
        evidence.insert(1, {"id": f"{topic}.{card.key}.steps", "text": card.step})
        if len(needs) == 1 and needs[0].key == "procedure":
            evidence.pop()
    elif not needs:
        evidence.append({"id": f"{topic}.general.steps", "text": GUIDANCE[topic][1]})
    if not compact and ALREADY_CHECKED.search(current):
        evidence.append({"id": "general.followup", "text": ESCALATE_INFO})
    if topic == "complaints" and "是否需要登记交接" not in evidence[-1]["text"]:
        evidence.append({"id": "complaints.handoff", "text": "如果希望由人工继续跟进，请告诉我是否需要登记交接。"})
    reply = intro + "".join(item["text"] for item in evidence[1:])
    if topic == "products":
        limits = [{"id": key, "text": fact} for pattern, key, fact in PRODUCT_LIMITS if pattern.search(current)]
        reply = "".join(item["text"] for item in limits) + reply
        evidence = limits + evidence
    return reply, {
        "policy": topic, "subject": GUIDANCE[topic][0], "scope_label": label,
        "scope_qualifiers": qualifiers, "needs": [need.key for need in needs],
        "evidence": evidence, "context_used": inherited,
    }


JOIN = re.compile(r"(?:[，,。？?；;！!\n]+(?:\s*(?:还有|另外|并且|以及|同时))?|另外|还有|以及|并且|同时|和|与)")
INDEPENDENT_SUBJECTS = {
    frozenset(("coupon", "points")), frozenset(("fund", "insurance")),
    frozenset(("investment", "insurance")), frozenset(("credit_limit", "repay")),
}


def _best_subject(text, route):
    hits = []
    for topic in SUBJECTS:
        card, label = _subject(text, topic)
        if card:
            hits.append(((len(label), card.key in PRIORITY_SUBJECTS, topic == route), topic, card.key))
    return max(hits, key=lambda hit: hit[0])[1:] if hits else None


def _two_requests(text, route):
    # A conjunction alone is insufficient. Each side must name its own business
    # subject and independently express an information need.
    for join in JOIN.finditer(text):
        left, right = text[:join.start()].strip(), text[join.end():].strip()
        if not (left and right and _needs(left) and _needs(right)):
            continue
        first, second = _best_subject(left, route), _best_subject(right, route)
        if first and second and (
            first[0] != second[0] or frozenset((first[1], second[1])) in INDEPENDENT_SUBJECTS
        ):
            return (first[0], left), (second[0], right)
    return None


def scope_answer(topic, text, history):
    """Compose advice without model generation or access to any account tools."""
    current = CORRECTION.split(text.strip())[-1]
    current = OMITTED_SUBJECT.sub("", current).strip("，,；;。 ")
    pair = _two_requests(current, topic)
    if not pair:
        return _single_answer(topic, current, history)
    (left_topic, left), (right_topic, right) = pair
    a, first = _single_answer(left_topic, left, [], compact=True)
    b, last = _single_answer(right_topic, right, [], compact=True)
    topics = list(dict.fromkeys([left_topic, right_topic]))
    receipt = {
        **last, "policy": topic, "subject": "、".join(GUIDANCE[key][0] for key in topics),
        "topics": topics, "scope_context_policy": right_topic,
        "needs": list(dict.fromkeys(first["needs"] + last["needs"])),
        "evidence": first["evidence"] + last["evidence"],
    }
    return a + "\n" + b, receipt

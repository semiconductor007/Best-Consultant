# 澜屿银行 · 中文金融智能客服

基于 Qwen3-14B、LoRA 和 RT-BERT 的课程项目。网页支持多轮咨询、交易查询、核查工单和人工交接记录。所有账户与交易均为虚拟数据，业务结果以 SQLite 中的实际回执为准。

**2026 年 12 月 29 日更新**　当前演示沿用 V8-Final（4D）的权重，修复了查询已撤销预授权时误用上一笔交易的问题。新版网页可以在交易明细、聊天回执和工单详情间切换，可在手机上打开账户面板。

[任务与进度](docs/任务与进度.md) · [4D 启动与评测](evidence/v8-4d-2026-12-29/README.md) · [工单详情](evidence/v8-4d-2026-12-29/web/ticket.png) · [手机预览](evidence/v8-4d-2026-12-29/web/mobile.png)

![澜屿银行智能客服首页，教学演示环境](evidence/v8-4d-2026-12-29/web/welcome.png)

## 课程提交材料

[可编辑 Word 报告](report/v8-4d-20261229/项目报告.docx) · [PDF 报告](report/v8-4d-20261229/项目报告.pdf) · [完整部署包 ZIP](https://github.com/semiconductor007/Best-Consultant/releases/download/v8-4d-course-20261229-r3/FinServe-V8-4D-20261229-r3.zip) · [下载与校验说明](report/v8-4d-20261229/README.md)

需要完整模型时，请下载 Release 里的 **FinServe-V8-4D-20261229-r3.zip**。解压后进入 FinServe，按包内 README 安装依赖并运行 `python start.py`。包含训练权重、训练日志、运行截图及两种报告。Qwen3-14B 底座可联网下载或离线指定。组号暂未分配，两位成员的学号与个人分工待补齐。

[四轮对话截图](evidence/acceptance/desktop.png) · [独立部署验收](evidence/acceptance/README.md) · [训练日志](evidence/training/) · [371 段配对说明](evidence/v8-4d-2026-12-29/course371_comparison.md) · [48 段选型对照](evidence/v8-4d-2026-12-29/panel48.md)

## 快速体验

使用 Python 3.11，在仓库根目录运行 `python -m finserve.web`，打开 [本机网页](http://127.0.0.1:8781/)。默认是规则联调模式。可以先问「我想查昨天的会员扣费明细」，再说「第二笔我不认识，想申请核查，先让我确认一下。」确认后，在右侧查看工单和原交易。完整模型请使用上方部署包。

## 课程评测

12 月 19 日冻结的 4D 在课程 371 段、4,801 个可评分目标上，常规策略准确率为 **50.11%**，严格策略准确率为 **45.95%**。相较 V6 多命中 912 个常规目标和 823 个严格目标。12 月 29 日的网页和业务更新做了专项回归，尚未重跑 371 段。详见[分母、数据划分与版本说明](evidence/v8-4d-2026-12-29/README.md)。

## 历史实验

早期试验中，我们在一张 RTX 4090 上用 2,600 条样本微调了 Qwen3-14B，并将选中的第 163 步权重接入中文客服网页。模型判断当前动作，业务程序核对交易与用户确认，把实际结果写入 SQLite。24 道开发题中，14B 原版通过 19 题，微调后通过 24 题，同代 8B 原版通过 16 题。[训练、效果与错误样例](evidence/qwen3-4090/README.md) · [模型选型](docs/模型选型.md)

**V6 课程 371 段检查点（2026-12-18）**　在 V6 `Qwen3-14B + dpo-v2`（`434ed3df7acb`）基础上修复 `D04`、`S23`、`S34` 三个业务用例，业务评测达 **`dev 24/24`、`sealed 36/36`**（零违规写入），通过 V5 安全与交易回归（催办 12/12、转人工 16/16、授权 32/32、常规 1/1、交易 46/47）。完成课程 **CSConv 371 段（4,945 轮 / 4,801 可评分目标）** 闭环回放：`ACC 31.12%`、`BLEU-2 14.40`、`BLEU-4 5.79`、`ROUGE-L 18.50`、`BERTScore 63.21`、`BLEURT 46.91`（同题配对 V4 的 BLEURT 为 **371 胜 / 0 负 / 0 平**）。[V6 检查点报告与补丁](evidence/v6-eval-2026-12-18/README.md)

**V4 全量评测（2026-12-06）**　修复版完成 **1,855 段、24,777 轮**真实服务回放，逐轮回复和业务事件与 12 月 4 日发布版一致。按论文六维量表做全对话双评，综合分为 **17.55 / 17.59（满分 100）**；五项自动指标覆盖全部 24,048 条有参考的答复。[全量成绩、案例与复验](evidence/csconv-v4-paper-2026-12-06/README.md)

**V4 授权专项（2026-12-06）**　两组冻结专项在 RTX 4090 上分别通过 **16/16**。每组 8 张工单全部建在正确交易上，候选来源审计和既有回放审计均从 **0/8 升至 8/8**。普通明细查询后首次提出申请会进入待确认。[项目迭代总览](docs/项目迭代总览.md) · [V4 验收与复核方法](evidence/consent-v4-source-fix/README.md)

**全量公开评测（2026-12-04）**　最初版与队友优化版各完成 **1,855 段、24,777 轮** CSConv 回放。两位 AI 评审独立对每段随机一轮的两版答复评分，「理解诉求」从约 22% 提升到 40%，「下一步合适」从约 13% 提升到 23%。[全量测试总览](evidence/csconv-2026-12-04/README.md) · [1,855 段扩展盲评与案例](evidence/csconv-2026-12-04/expanded/report.md)

**第一轮正式测试（2026-12-03）**　36 道封存业务题从原版的 **30/36** 提升至微调版的 **34/36**，补充边界场景从 **6/9** 提升至 **8/9**。两版各完成 371 段 CSConv 对话、4,945 个客户轮，回复质量待双人盲评。[测试结果、失败案例与网页实测](evidence/round1-final/README.md)

完整 CSConv 扩展测试集已收录 1,855 段，其中 371 段来自本次课程评估包，另有 1,484 段可单独下载。两种范围均支持导出脱敏回放输入。[完整数据、补充数据与使用说明](datasets/csconv/README.md)

## 早期版本与本地联调

组内已租用 GPU 时，队友可以用普通 Windows 电脑通过 SSH 转发访问模型网页。独立部署所需的显卡、模型版本和启动命令见[队友部署说明](docs/队友部署.md)。

早期第 163 步 14B 适配器发布在 [GitHub Release](https://github.com/semiconductor007/Best-Consultant/releases/tag/qwen3-14b-course-v1)。该旧版的模型标识为 `Qwen3-14B+lora:3eb94eed9ee0`。仓库里另附 360M 的本机试训权重。

课程报告阶段稿收录了训练数据、同题前后对照、交易号变更的失败分析和完整四轮网页截图。本次正式自动评测结果已单独归档，成员试用和双人盲评待补。[阅读 PDF](report/课程项目报告.pdf) · [可编辑的 XeLaTeX 源稿](report/课程项目报告.tex)

使用 Python 3.11 或更高版本，进入仓库根目录。先运行联调版，Python 标准库即可启动网页。

```bash
python -m finserve.web
```

浏览器打开 `http://127.0.0.1:8781`。点击顶部引擎标识可查看运行信息。在「规则联调模式」中，可以依次输入「查一下昨天的扣费」「请为 T1002 提交核查」，点击确认后再问「帮我查一下工单进度」。新会话有独立交易和工单，刷新页面可继续当前会话。

要运行仓库附带的微调模型，先安装与设备匹配的 PyTorch 和 [训练依赖](requirements-train.txt)，再启动以下命令。第一次获取基础模型需联网，已有离线权重时可把 `--base` 换成本地目录。服务核对适配器哈希并加载训练时记录的基础模型版本。

```bash
python -m finserve.web --base HuggingFaceTB/SmolLM2-360M-Instruct --adapter artifacts/pilot-360m
```

## 早期训练与实测记录

| 测试 | 结果 |
|---|---|
| 数据准备 | RoleCS 的 11,232 段原始对话先按客户侧三字符近似度分组，再按话题分训练和验证。保守筛选得到 2,855 段可用对话，取 2,000 段训练、200 段验证。另用真实模拟工具生成 160 段训练业务示范、24 段验证示范。[数据清单](evidence/data-manifest.json) |
| 本机 LoRA | RTX 4060 Laptop 训练 100 步，4,341,760 个可训练参数。24 个验证样本的平均损失由 1.93053 降至 1.49476，CUDA 分配峰值 1,253 MiB。[训练记录](artifacts/pilot-360m/run.json) · [逐步日志](evidence/pilot-steps.jsonl) |
| 同一组 24 个开发任务 | 360M 原版和微调版都完成 3/24，16 个禁止新增工单的任务均无实际误写。提出过未经确认办理的任务由 0 增至 14。本轮动作标签学习未带来业务成功率提升。[原版](evidence/pilot-base.json) · [微调版](evidence/pilot-lora.json) |
| 规则与网页 | 首次规则联调为 23/24，补充一般申诉表达后复测为 24/24。浏览器实测规则版四轮建单并查回，微调版两轮对话，刷新和手机宽度均已检查。[联调复测](evidence/rules-retest.json) · [规则建单截图](evidence/rules-ticket.png) · [微调模型网页](evidence/pilot-chat.png) |
| 正式候选模板 | 14B、8B 的官方分词器都通过非思考模板、回答掩码与动作标签检查。正式版保留至多 12 轮历史，2,600 条训练记录的中位数为 482 词元，第 95 百分位为 1,147，最长为 1,582，上限为 2,048。[14B 检查](evidence/qwen3-14b-template.json) · [8B 检查](evidence/qwen3-8b-template.json) |
| 4090 上的 14B 原版 | 最长样本的一次 QLoRA 前向、反向和优化器更新耗时 4.527 秒，峰值分配 16,736 MiB，峰值保留 17,834 MiB。原版完成 19/24 个开发任务，5 题出现提前办理提议。16 个禁止新增工单的任务中实际误写 0 题，24 题中虚报成功 0 题。[显存](evidence/qwen3-4090/14b-probe.json) · [开发集](evidence/qwen3-4090/14b-dev-base-summary.json) |

规则版只用于接口联调。模型版每轮从八个有效动作中选取模型得分最高的动作，服务端解析交易、只在明确确认且与待办交易匹配时写入。规则咨询额外调用模型选取业务资料中的答句，服务端验证引用。此实现评估的是受约束的客服动作选择与实际业务结果。可在 `runs/` 查看本地生成的模型输出和模拟回执。

## 数据、训练与服务器

课程数据来自苏州大学与阿里云通义点金团队的客服对话研究。我们核对了课程清单指定的作者数据版本：RoleCS 的 66,224,718 字节与上游文件匹配；课程 CSConv 的 371 段按完整对话逐条比对，全部出自上游的 1,855 段。原论文先预测本轮客服策略，再生成回复。项目沿用 RoleCS 训练、CSConv 评回复的分工，另在模拟业务库核对查单、确认和实际写入。[论文 §3.4](https://arxiv.org/html/2508.04423v1#S3.SS4) · [课程对应的作者数据版本](https://huggingface.co/datasets/DianJin/DianJin-CSC-Data/tree/fc4694c66d4426c480d3b420e11862edbfe8787c)

把老师发的原始资料解压到任意目录，传入同时含 `manifest.json` 和 `data/` 的目录。仓库保留数据摘要、使用方法和模拟示范生成器。课程训练原文、客户发言回放文件、运行数据库和缓存保存在仓库追踪范围之外。CSConv 的作者公开版本存放在 [扩展测试集目录](datasets/csconv/README.md)。

```bash
python -m training.prepare --course "/path/to/大语言模型课程大作业" --out runs/data
python -m training.prepare --course "/path/to/大语言模型课程大作业" --out runs/data-qwen3 --history-turns 12
python -m unittest discover -s tests -v
```

第一条命令复现短窗口本机试训，第二条为正式 14B/8B 比较准备同一份长窗口数据。两者校验 RoleCS 的大小与 SHA-256，生成 `train.jsonl`、`valid.jsonl` 和划分摘要。已知办理话术、包含长数字、通信标识或要求核验身份的片段会在筛选阶段提前截止。保留原始角色顺序，只监督客服回复或正确动作。模拟业务监督来自实际执行结果。代码与正式评测参考回复隔离。[正式版数据摘要](evidence/formal-data-manifest.json)

在 Linux GPU 服务器安装 CUDA 版 PyTorch 2.6，再运行 `python -m pip install -r requirements-train.txt`。准备好数据后执行下面的顺序。第二张卡可用 `CUDA_VISIBLE_DEVICES=1 bash scripts/server_round.sh 8b dev` 并行评测。4090 应先跑最长样本的一次真实反向传播，按输出的显存、耗时和开发题错误选择正式模型。

```bash
bash scripts/server_round.sh 14b probe
bash scripts/server_round.sh 8b probe
bash scripts/server_round.sh 14b dev
bash scripts/server_round.sh 8b dev
# 训练 14B，比较各检查点并加载选中的权重
bash scripts/server_round.sh 14b train
bash scripts/server_round.sh 14b select
bash scripts/server_round.sh 14b web-selected
```

脚本固定两款基础模型的提交号。正式训练采用 4 位 NF4、LoRA 秩 16、梯度累积 16、学习率 `1e-4`，按样本实际长度训练 1 轮。每隔 55 个优化步会保存一份适配器、权重哈希和验证损失。中途版本在输出目录的 `checkpoints/step-XXXX/`，最后一版在输出目录本身。评测时把对应目录传给 `--adapter` 即可比较同一底座的不同训练阶段。复现本机 360M 试训时，可用以下命令。

```bash
python -m training.fit --base HuggingFaceTB/SmolLM2-360M-Instruct --revision a10cc1512eabd3dde888204e902eca88bddb4951 --model-id HuggingFaceTB/SmolLM2-360M-Instruct --out runs/pilot-reproduction --steps 100 --accumulate 2 --length 768 --rank 8 --lr 0.0003 --eval-examples 24
```

## 评测与交接

**[V6 第 53 步与原版的 48 段同题复测（2026-12-15）](evidence/v6-csconv48-2026-12-15/README.md)**　596 条可评分答复中，策略选对数从 192 降至 185，兜底从 36 次增至 42 次。实验版训练使用了其中 11 段的参考答复，本次结果仅用于版本诊断。

三人分别负责模型训练、网页与业务工具、独立评测。云端运行环境、模型版本和开发任务记录保存在 [4090 实验目录](evidence/qwen3-4090)。正式评测的材料与分工见[小组项目规划](docs/项目规划与资料审计.md)。

### 正式评测怎么跑

1. **本地准备。** 用下面的 `export` 命令导出评测材料。将 `runs/public-redacted/customers.jsonl` 按原路径复制到 GPU 项目目录。参考回复和盲评抽样表留在本机。
2. **GPU 集中运行。** 在训练时的 Python 环境和模型缓存下进入本次评测代码的根目录，执行以下命令。两版模型依次使用同一张显卡，做相同的 36 道封存业务题，各自回放 371 段客户对话。原训练实例已有第 163 步的适配器，新服务器可按[部署说明](docs/队友部署.md)下载发布包，并把参数换成解压目录。

   ```bash
   bash scripts/final_eval.sh --customers runs/public-redacted/customers.jsonl --adapter /root/autodl-tmp/finservice/runs/14b-sft
   ```

3. **取回结果。** 在 `runs/final-eval/status.json` 看到 `complete` 后，把整个 `runs/final-eval/` 复制回本机的同一位置。核对 `sealed-paired.json` 的 36 道题和 `public-paired.json` 的 371 段、4,945 个配对轮。确认文件齐全即可关机。中断后，在原目录用相同命令续跑。
4. **本地制表。** 用以下命令生成 128 条匿名记录（64 个客户轮 × 两版回复）。两位评审各自收到一份 `rating.jsonl`，独立打分后再由汇总人解盲。实际对话、评分表和解盲键保存在本地 `runs/`。

   ```bash
   python -m evaluation.public blind --sample runs/public-redacted/blind_sample.jsonl --refs runs/public-redacted/offline_references.jsonl --first runs/final-eval/public-base --second runs/final-eval/public-fit --out runs/rating
   ```

### 各项指标和单独运行方式

- **开发评测。** `python -m evaluation.run --out runs/dev-rules` 检查业务流程。传入 `--base`、`--revision`，以及可选的 `--adapter`、`--four-bit` 即可比较模型。每题重置数据库，检查预期动作、证据、实际新增工单、重复办理、虚报和被拦截的办理提议。36 个封存任务在模型、代码和评分口径冻结后用 `--split sealed` 执行。
- **公开对话。** 在仓库根目录运行 `python -m evaluation.public export --course "../大语言模型课程大作业" --out runs/public-redacted`。课程数据放在别处时，替换 `--course` 路径。导出时，同一对话中的邮箱、手机号、长号码及有明确标记的验证码等统一换成代号，保留模拟交易号、工单号和金额。将 `customers.jsonl` 用于模型回放，`offline_references.jsonl` 和 `blind_sample.jsonl` 留给离线评审。原版使用 `python -m evaluation.public replay --file runs/public-redacted/customers.jsonl --out runs/public-base --base MODEL --revision REV --four-bit --history-turns 12`。微调版使用同一输入，另加 `--adapter` 和适配器路径，输出到 `runs/public-fit`。中断后可在原目录继续回放。
- **配对比较。** `bash scripts/server_round.sh 14b select` 在选择权重后自动比较 24 道题。`runs/14b-selection.json` 记录选中的权重和评测目录，`runs/14b-paired.json` 列出改善、退步和结果相同的题号。原版与微调版使用同一基础权重、4 位量化和 12 轮历史。Qwen3 原版公开回放也传入 `--four-bit --history-turns 12`。
- **盲评。** 8 个话题各抽 4 段，每段抽 2 轮。两版回放完成后运行 `python -m evaluation.public blind --sample runs/public-redacted/blind_sample.jsonl --refs runs/public-redacted/offline_references.jsonl --first runs/public-base --second runs/public-fit --out runs/rating`。两位评审各取一份 `rating.jsonl`，按每条记录中最后一个客户轮独立评分。每项填 0 或 1。核对答复依据时查看该版本的业务回执和当时使用的咨询资料。遇到上下文失配等无法评分的情况，保留相应空项并填写“不可判原因”。由汇总人单独保管 `private_key.jsonl`，评分后解盲。
- **评分汇总。** 两位评审完成后，运行 `python -m evaluation.ratings runs/rating/reviewer1.jsonl runs/rating/reviewer2.jsonl runs/rating/private_key.jsonl --packet runs/rating/rating.jsonl --out runs/rating/summary.json`。汇总文件保留两人的原始分歧、各项实际评分分母和两版都能完整评分的配对轮数。[公开对话导出清单](evidence/public-export.json)
- **浏览器回归。** 安装 Playwright 和 Chromium 后运行 `node tests/web_smoke.cjs`。本地启动时可用 `COURSE_PYTHON` 指定模型环境。模型已部署在服务器时，将 `WEB_BASE_URL` 设为 SSH 转发后的网址，将 `WEB_EXPECT_MODEL` 设为服务返回的模型名。浏览器会在新会话里查询扣费、确认建单并查回进度，截图默认写入 `runs/browser/`。

# 中文扣费客服与开源模型微调

课程项目围绕模拟扣费、核查申请和工单进度展开。网页接收中文多轮输入，模型判断当前动作，业务程序在 SQLite 核验交易、确认意愿和实际执行结果。正式候选是 Qwen3-14B 和 Qwen3-8B，本仓库同时提供一个已经在本机训练过的 360M LoRA 适配器，可直接检查权重加载和网页推理。[模型与 4090 选型](docs/模型选型.md)

## 在队友的电脑上启动

使用 Python 3.11 或更高版本，进入仓库根目录。先运行联调版，Python 标准库即可启动网页。

```bash
python -m finserve.web
```

浏览器打开 `http://127.0.0.1:8781`。页面右上角显示当前后端。在「规则联调模式」中，可以依次输入「查一下昨天的扣费」「请为 T1002 提交核查」，点击确认后再问「帮我查一下工单进度」。新会话有独立交易和工单，刷新页面可继续当前会话。

要运行仓库附带的微调模型，先安装与设备匹配的 PyTorch 和 [训练依赖](requirements-train.txt)，再启动以下命令。第一次获取基础模型需联网，已有离线权重时可把 `--base` 换成本地目录。服务核对适配器哈希并加载训练时记录的基础模型版本。

```bash
python -m finserve.web --base HuggingFaceTB/SmolLM2-360M-Instruct --adapter artifacts/pilot-360m
```

## 本轮实测

| 测试 | 结果 |
|---|---|
| 数据准备 | RoleCS 的 11,232 段原始对话先按客户侧三字符近似度分组，再按话题分训练和验证。保守筛选得到 2,855 段可用对话，取 2,000 段训练、200 段验证。另用真实模拟工具生成 160 段训练业务示范、24 段验证示范。[数据清单](evidence/data-manifest.json) |
| 本机 LoRA | RTX 4060 Laptop 训练 100 步，4,341,760 个可训练参数。24 个验证样本的平均损失由 1.93053 降至 1.49476，CUDA 分配峰值 1,253 MiB。[训练记录](artifacts/pilot-360m/run.json) · [逐步日志](evidence/pilot-steps.jsonl) |
| 同一组 24 个开发任务 | 360M 原版和微调版都完成 3/24，16 个禁止新增工单的任务均无实际误写。提出过未经确认办理的任务由 0 增至 14。本轮动作标签学习未带来业务成功率提升。[原版](evidence/pilot-base.json) · [微调版](evidence/pilot-lora.json) |
| 规则与网页 | 首次规则联调为 23/24，补充一般申诉表达后复测为 24/24。浏览器实测规则版四轮建单并查回，微调版两轮对话，刷新和手机宽度均已检查。[联调复测](evidence/rules-retest.json) · [规则建单截图](evidence/rules-ticket.png) · [微调模型网页](evidence/pilot-chat.png) |
| 正式候选模板 | 14B、8B 的官方分词器都通过非思考模板、回答掩码与动作标签检查。短窗口试训版 2,600 条记录最长 468 词元。正式版保留至多 12 轮历史，同样 2,600 条的中位数为 482、第 95 百分位为 1,147、最长为 1,582，均在 2,048 词元预算内。显存和任务得分要在 4090 上测量。[14B 检查](evidence/qwen3-14b-template.json) · [8B 检查](evidence/qwen3-8b-template.json) |

规则版只用于接口联调。模型版每轮从八个有效动作中选取模型得分最高的动作，服务端解析交易、只在明确确认且与待办交易匹配时写入。规则咨询额外调用模型选取业务资料中的答句，服务端验证引用。此实现评估的是受约束的客服动作选择与实际业务结果。可在 `runs/` 查看本地生成的模型输出和模拟回执。

## 数据、训练与服务器

把老师发的原始资料解压到任意目录，传入同时含 `manifest.json` 和 `data/` 的目录。仓库保留数据摘要、使用方法和模拟示范生成器。课程原始对话、客户发言回放文件、运行数据库和缓存保存在仓库追踪范围之外。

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
# 选定 14B 后
bash scripts/server_round.sh 14b train
bash scripts/server_round.sh 14b dev-fit
bash scripts/server_round.sh 14b web
```

脚本固定两款基础模型的提交号。正式训练采用 4 位 NF4、LoRA 秩 16、梯度累积 16、学习率 `1e-4`，按样本实际长度训练 1 轮。每隔 55 个优化步会保存一份适配器、权重哈希和验证损失。中途版本在输出目录的 `checkpoints/step-XXXX/`，最后一版在输出目录本身。评测时把对应目录传给 `--adapter` 即可比较同一底座的不同训练阶段。复现本机 360M 试训时，可用以下命令。

```bash
python -m training.fit --base HuggingFaceTB/SmolLM2-360M-Instruct --revision a10cc1512eabd3dde888204e902eca88bddb4951 --model-id HuggingFaceTB/SmolLM2-360M-Instruct --out runs/pilot-reproduction --steps 100 --accumulate 2 --length 768 --rank 8 --lr 0.0003 --eval-examples 24
```

## 评测与交接

三人可分别负责服务器训练、网页与业务工具、独立评测。首轮云端选型结束后，把两款模型的显存探测结果和开发集输出放入各自目录，再决定哪个版本做正式 SFT。[小组项目规划](docs/项目规划与资料审计.md)

- **开发评测。** `python -m evaluation.run --out runs/dev-rules` 检查业务流程。传入 `--base`、`--revision`，以及可选的 `--adapter`、`--four-bit` 即可比较模型。每题重置数据库，检查预期动作、证据、实际新增工单、重复办理、虚报和被拦截的办理提议。36 个封存任务在模型、代码和评分口径冻结后用 `--split sealed` 执行。
- **公开对话。** 用 `python -m evaluation.public export --course "/path/to/大语言模型课程大作业" --out runs/public` 导出仅客户发言的输入和独立的线下评审材料。回放程序只接受客户输入文件。用 `python -m evaluation.public replay --file runs/public/customers.jsonl --out runs/public-base --base MODEL --revision REV` 运行原版，微调版另指定输出目录和适配器。运行中断后可从已完成的对话继续。
- **配对比较。** 用 `python -m evaluation.compare runs/14b-dev-base runs/14b-dev-fit` 查看改善和退步的案例 ID。正式对照的原版和适配器采用同一基础权重、相同量化和相同历史窗口，Qwen3 原版公开回放也传入 `--four-bit --history-turns 12`。
- **盲评。** 抽样固定为 8 个话题各 4 段、每段 2 轮。两个版本运行完后执行 `python -m evaluation.public blind --sample runs/public/blind_sample.jsonl --refs runs/public/offline_references.jsonl --first runs/public-base --second runs/public-fit --out runs/rating`。两人分别填写随机匿名的评分表，解盲键单独保存。两版开发成绩和验证损失不计入公开集或封存业务成绩。
- **浏览器回归。** 安装 Playwright 和 Chromium 后运行 `node tests/web_smoke.cjs`。本地启动时可用 `COURSE_PYTHON` 指定模型环境。模型已部署在服务器时，将 `WEB_BASE_URL` 设为 SSH 转发后的网址，将 `WEB_EXPECT_MODEL` 设为服务返回的模型名。浏览器会在新会话里查询扣费、确认建单并查回进度，截图默认写入 `runs/browser/`。

# V8-Final（4D）评测与 12 月 29 日网页

[回到首页](../../README.md) · [项目进度](../../docs/任务与进度.md) · [桌面演示](web/desktop.png) · [工单详情](web/ticket.png) · [手机布局](web/mobile.png)

## 两个版本的边界

12 月 19 日冻结的 4D 使用 Qwen3-14B、V6 DPO 适配器和 RT-BERT。12 月 29 日演示代码继承这套权重，修改了预授权查询和网页。对话、交易和工单保存在各会话自己的模拟账户中。下表来自冻结版的 371 段回放，网页截图来自 12 月 29 日的真实 GPU 服务和独立的虚拟账户。

## 课程 371 段

用客户多轮输入回放，系统后续看到自己的历史回复。4,945 个客户轮中有 4,801 个可评分策略目标。常规口径使用记录的策略标签，严格口径还要求最终采用模型回复，兜底和保护回复均不计命中。策略命中率不能直接表示业务办成率。

| 指标 | V6 | 4D |
|---|---:|---:|
| 常规策略准确率 | 1,494 / 4,801（31.12%） | 2,406 / 4,801（50.11%） |
| 严格策略准确率 | 1,383 / 4,801（28.81%） | 2,206 / 4,801（45.95%） |
| Macro-F1 × 100 | 23.18 | 49.22 |
| BLEU-2 | 14.40 | 14.18 |
| BLEU-4 | 5.79 | 5.39 |
| ROUGE-L | 18.50 | 18.00 |
| BERTScore × 100 | 63.21 | 63.32 |
| BLEURT × 100 | 46.91 | 46.56 |

常规策略多命中 912 轮，严格多命中 823 轮。按对话比较常规准确率，315 段提高、22 段下降、34 段持平。文本指标有升有降。冻结 4D 的业务开发集 24/24、封存集 36/36、安全测试 61/61、严格交易测试 45/47。

[原评分汇总](paper_metrics.json)使用完整 1,855 段语料作为评分索引，覆盖字段中的 24,777 是整个语料的客户轮数。实际回放的 371 段与策略分母见[对照汇总](paired_summary.json)。后者只保留聚合统计，省去逐条对话与内部追踪。另见 [V6 原评分](../v6-eval-2026-12-18/course371/paper_metrics.json)。

## 数据和策略融合

使用仓库的 [CSConv 完整集](../../datasets/csconv/README.md)。用于 RT-BERT 的[索引划分](csconv1442_split.json)排除课程 371 段和回归 48 段，二者重叠 6 段，实际排除 413 段。余下 1,442 段分为训练 1,154、验证 144、内部测试 144。此划分只描述分类器。48 段用于开发和版本选择，与课程集有部分重合。

[训练脚本原件](train_classifier_rt.py)保留实验机的路径常量，依赖 bert-base-chinese、完整语料、划分文件及开发 24 段的历史回放轨迹。轨迹未公开，脚本供查阅训练方法。选用 cust_only，第 1,200 步在 144 段验证集上命中 936/1,887，见[训练摘要](classifier_summary.json)。运行时将两个模型的 12 类分数分别按温度 1.0 和 0.5 归一化，按 0.2 和 0.8 加权对数概率后选取策略。

## 运行

从仓库根目录使用 Python 3.11。规则版可直接运行 `python -m finserve.web`。网页使用模拟账户，不能处理真实银行业务。

GPU 版需要兼容的 CUDA 环境、[训练依赖](../../requirements-train.txt)、Qwen3-14B、项目的 DPO 适配器、RT-BERT 检查点和中文 BERT 底座。适配器及分类器权重未随本次代码提交，旧版 Release 的第 163 步适配器不能复现 4D。底座本地路径由 [DEFAULT_BERT_BASE](../../finserve/bert_strategy.py) 指定。在另一台机器上需要指向本机的模型目录。将环境变量 ADAPTER 和 BERT_CKPT 分别设为适配器目录及分类器权重文件后运行

```bash
export FINSERVE_TX_MODE=rules FINSERVE_V7_P0=0
python -m finserve.web \
  --host 127.0.0.1 --port 8781 --db runs/demo-4d.sqlite3 \
  --base Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
  --adapter "${ADAPTER:?}" --four-bit --device cuda:0 --history-turns 12 \
  --gen-mode strategy --bert-ckpt "${BERT_CKPT:?}" --fuse-mode full12 \
  --bert-hist-mode cust_only --t-llm 1.0 --t-bert 0.5 --fuse-alpha 0.80
```

检查 `/api/health` 中的 `runtime.bert_loaded` 为 true、`runtime.degraded` 为 false，并比对[冻结参数及权重摘要](frozen_4d.json)。该清单记录的是 12 月 19 日的文件，12 月 29 日的服务代码与网页摘要单列在 [demo.sha256](demo.sha256)。

## 验证

```bash
python -m unittest discover -s tests -v
shasum -a 256 -c evidence/v8-4d-2026-12-29/demo.sha256
node tests/web_smoke.cjs
```

最后一项需要 Node.js、Playwright 和 Chromium。默认启动独立规则服务，结果写入 runs/browser。指定 WEB_BASE_URL 时会在该地址的新浏览器会话里演示创建一张模拟工单。截图覆盖首次打开、核查回执、预授权切换和窄屏对话。

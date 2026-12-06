# CSConv 论文指标的离线复算

论文 §3.4 与表 3 把一个客服发言作为一次预测。原任务在同一个提示里先输出一项客服策略，再生成回答，分别在参考历史和模型生成历史两种条件下评分。本文所测 V4 服务沿用线上交互方式，前文为本系统实际产生的答复与数据库状态。系统不直接输出论文的 12 类策略，服务结果表中 ACC 为“不适用”。公开论文指明了六项指标；作者仓库的公开版本提供语料构造与过滤代码，未提供表 3 的打分脚本。下面的分词、归一化和权重选择作为本次复算约定固定下来，因此不宜拿分值和论文排名直接比较。[论文 §3.4、§5.1–5.2](https://arxiv.org/html/2508.04423v1#S5.SS1) · [作者源码固定版本](https://github.com/aliyun/qwen-dianjin/tree/a626b083c1c3ff776a88c3c684ec0e186e622c62/DianJin-CSC)

## 哪些回复可以和参考逐轮对齐

1,855 段原对话含 24,777 次客户发言和 25,810 次客服发言。V4 每次接收一条客户消息并产生一条实际回执。在客户消息后紧接一条参考客服发言的 24,048 处，使用该参考评 V4 回复。1,762 个参考客服开场没有对应的服务请求，729 个客户结尾没有后继参考。服务回放覆盖全部客户轮。这两个边界只影响参考分数的分母。对齐文件只需存原始对话序号、原始发言序号（均从零开始）和实际生成回复，参考文本在推理结束后单独从冻结文件读取。[对齐程序](align_service.py)

| 项目 | 本次计算约定 |
|---|---|
| BLEU-2、BLEU-4 | sacreBLEU 2.5.1 的中文 `zh` 分词；单参考、区分大小写、默认指数平滑、按全语料裁切计数，分别计算至二元和四元。 |
| ROUGE-L | 同一套中文分词。每轮对预测与参考求最长公共子序列 F1，按客服轮取算术平均。 |
| BERTScore | bert-score 0.3.13 的 F1，中文默认 `bert-base-chinese` 第 8 层，慢分词器，关闭 IDF 与基线重缩放。模型版本 `8f23c25b06e129b6c986331a13d8d025a92cf0ea`。 |
| BLEURT | 多语 BLEURT-20 的固定 PyTorch 转换权重 `e22b9eb071dcb939da9fff08b20a7e746c72a830`。用转换库 `279ca1bb4106bde5a89f0f82723197e23d8446cb`，按「参考、候选」成对编码，最长 512 subword，逐轮读取回归输出后取平均。 |
| 策略 ACC | 在 V4 实际客服模式留空。仅当输入来自直接策略预测任务时，用预测的规范策略标签与金标逐轮完全匹配，未解析出的标签仍计入分母。 |

BLEU、ROUGE、BERTScore 和 ACC 使用百分尺度展示。BLEURT 展示原始平均回归值乘 100，没有强行裁剪至 0–100。两个语义分数按轮平均，相同文本对可以复用已计算分值，每一次出现仍计入平均。权重、配置文件和运行脚本的指纹会写进结果 JSON。[BERTScore 的语言与层设置](https://github.com/Tiiiger/bert_score/blob/v0.3.13/bert_score/utils.py) · [Google BLEURT-20](https://github.com/google-research/bleurt) · [固定 BLEURT 转换权重](https://huggingface.co/lucadiliello/BLEURT-20/tree/e22b9eb071dcb939da9fff08b20a7e746c72a830) · [PyTorch 转换库](https://github.com/lucadiliello/bleurt-pytorch/tree/279ca1bb4106bde5a89f0f82723197e23d8446cb)

评分器另用两组对照输入做过校验。三条预测逐字等于金标时，BLEU-2、BLEU-4、ROUGE-L 均为 100.00，中文 BERTScore 为 100.00（四舍五入）。BLEURT-20 模型卡的两条标准样例在服务器 CPU 上得 0.99904978 和 0.79301757，与模型卡给定值的最大绝对误差小于 0.000001。[BLEURT-20 校验样例](https://huggingface.co/lucadiliello/BLEURT-20/tree/e22b9eb071dcb939da9fff08b20a7e746c72a830)

## 从完整回放复算

服务器的项目专用 Python 环境在 `/root/csconv-paper-metrics-20261206/env`。语义权重在同级 `models` 下，包含 `bert-base-chinese` 与 `BLEURT-20` 两个快照。本次语义推理使用 CPU、FP32；数据库缓存按打分器、模型及分词器指纹区分。下面以仓库根目录为工作目录。另建环境时，可安装固定的依赖版本并将权重放入同名目录。[评测依赖](metrics-requirements.txt)

```bash
python evaluation/csconv_paper/align_service.py --replay /path/to/outputs/v4 --output aligned.jsonl
/root/csconv-paper-metrics-20261206/env/bin/python evaluation/csconv_paper/metrics.py \
  --data datasets/csconv/full-1855/data/CSConv.json --predictions aligned.jsonl \
  --mode service --device cpu --threads 6 --batch-size 16 --out metrics.json
```

完整模式对重复、未知、错位、缺失的目标轮报错。只有明确传入 `--allow-partial` 才能给未完成的回放生成阶段成绩。持续运行时，监控器先从已完整落盘的会话建立阶段缓存，收到回放完成记录后再核验全部输入并写 `final.json`。再次启动可以沿用通过核验的语义分数。[评分程序](metrics.py) · [持续复算程序](metrics_watch.py)

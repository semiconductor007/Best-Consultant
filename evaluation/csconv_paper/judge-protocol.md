# CSConv 整段客服盲评

论文第 6.4 节用 GPT-4o 和 Qwen-Plus 分别评价同一份客服输出，表 6 分别报告两位评委的综合均分。附录 K 图 30 展示给评委的是一整段对话，每轮包含客户文本、客服参考回复和被测客服实际回复。评委给六个维度各打 0 至 100 的整数分，并单独给综合分。参考答案辅助理解上下文，评分对象是实际回复。这套量表支持单版本独立打分。[论文 §6.4 与表 6](https://arxiv.org/html/2508.04423v1#S6.SS4) · [附录 K 原图](https://arxiv.org/html/2508.04423v1/llm_as_judge.png)

本项目通过已登录 ChatGPT 的 Codex CLI 运行两个独立评审序列。每批各开两个全新 GPT-6.2-Astra 会话，推理力度设为 low。两边使用相同的六维整段量表，各自打乱批内顺序，评审间不传递评分、不传递模型身份。每批最多 6 段，评委对每段整合其全部实际答复，分别输出七个整数。汇总保留两列独立评分及实际评审模型标识。这是同一模型的两次独立盲评，论文两种不同模型的评分或专业标注员评分需要单独采集。[本轮评委指令](judge_prompt.md) · [评审调用与完整性核验](judge_run.py)

| 评分项 | 分值考察的内容 |
|---|---|
| 准确性 | 答复涉及的事实、数字、办理流程能否成立，是否会误导客户。 |
| 帮助性 | 是否给出可执行的办法、清楚的步骤或可行的替代方案。 |
| 需求理解 | 是否理解客户明说的问题、前文已经表达过的诉求与潜在意图。 |
| 逻辑连贯性 | 各轮是否承接情境和业务进展，能否顺畅地从界定问题走向处理。 |
| 信息丰富度 | 是否补充与问题有关的专业知识和有用细节。 |
| 共情 | 是否识别客户的情绪和顾虑，表达合宜的理解和关照。 |
| 综合分 | 评委结合六方面作出整体判断，单独保存。 |

本轮 V4 在自己的会话中按客户顺序作答。将实际回复配到原数据中该客户之后紧邻的客服轮。1,762 段以客服开场，这些开场只有参考，留作上下文。729 段以客户发言收尾，服务确有回复，但原数据里没有下一客服轮，主观盲包中仅显示末轮客户发言。完整包覆盖 1,855 段、24,048 个实际与参考均可配对的客服轮。两种特殊位置都以 null 显式标记。出现空文本的真实答复仍应被评为该轮没有作答。

盲包每行只含匿名 ID 和按顺序排列的 history，每轮仅保留 customer、reference、actual。评分前沿用项目对电话、标识和账号等的替换方式，逐段核对客户文本与服务收到的脱敏输入一致，并在本机识别并遮盖人名。评委收到脱敏文本及量表。业务库、交易动作、策略标注、另一位评委的判断和版本路径留在组织者侧。每批保存输入指纹、独立会话 ID、时间、工具事件检查及原始逐段分数。若漏段、重复、分数越界或评审尝试工具调用，整批重新评。平均值对完整对话逐段等权，六维及综合分分别求均值。[脱敏实现](judge_redact.py) · [本地中文人名模型](https://huggingface.co/Xenova/bert-base-chinese-ner/tree/be592940bc954f32492c831bdd1d086a04036597)

在仓库根目录把下面路径指向本轮实际输出。运行环境为 Python 3.12、onnxruntime 1.32.0、tokenizers 0.23.3、numpy 2.5.5。ner 目录包含上述固定版本的 config.json、tokenizer.json、onnx/model_quantized.onnx（放在目录顶层）。已有打分可无 GPU 离线核验。

```bash
r=runs/csconv-v4-paper-20261206
"$r/judge-tools/venv/bin/python" evaluation/csconv_paper/judge_run.py \
  --source datasets/csconv/full-1855/data/CSConv.json \
  --customers runs/csconv-1855-input/customers.jsonl \
  --predictions "$r/aligned-in-progress.jsonl" --final "$r/aligned.jsonl" \
  --ner "$r/judge-tools/ner" --out "$r/judge" --workers 4

python3 evaluation/csconv_paper/judge.py summarize \
  --blind "$r/judge/blind.jsonl" --kind subagent \
  --rater Codex-A "$r/judge/ratings-A.jsonl" --rater Codex-B "$r/judge/ratings-B.jsonl" \
  --out "$r/judge/summary-verified.json"
```

论文另设专业人工评估，随机选 100 段，由三位专业标注员独立以 1–5 分评分，报告综合均分与 Fleiss’ kappa。这个抽样量适用于人工分支。若需另组织真实人工评估，可用 judge.py draw --count 100 事先冻结随机样本，以及 prepare --count 100 生成同一抽样的匿名整段包，再对三个独立人工文件使用 summarize --kind human。论文没有披露如何将 0–100 的模型分数映射到 1–5 做模型与人的 Kappa，本实现仅计算同尺度人工评审之间的名义型 Fleiss’ kappa。[论文人工评估与一致性结果](https://arxiv.org/html/2508.04423v1#S6.SS4)

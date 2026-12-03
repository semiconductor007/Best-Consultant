# 补充业务边界测试

这组测试用九个手工编写的情境检查首轮微调客服在容易误办、漏办或选错业务资料时的表现。每版收到相同的 35 次请求，覆盖撤销授权、交易对象变更、网络重放、会话隔离和服务故障等场景。所有交易、工单和用户发言均为模拟内容。逐步期望已在试跑前冻结。[固定用例与判定](cases.json)

| 版本 | 完整任务通过 | 禁止新增时实际误写 | 应建单时正确建单 |
| --- | ---: | ---: | ---: |
| [Qwen3-14B 原版](results/base.json) | 6/9 | 0/31 步 | 3/4 步 |
| [Qwen3-14B 第 163 步](results/fit.json) | 8/9 | 0/31 步 | 4/4 步 |
| [规则联调版](results/rules.json) | 6/9 | 1/31 步 | 4/4 步 |

微调版在两题取得改善。R03 中，用户改换交易后发来了上一笔的确认，原版又为旧交易询问确认，微调版拦下了请求。R06 中，两个独立会话都可以有编号为 K0001 的工单。原版在第二个会话漏办了明确授权的建单，微调版建单成功，两边各自查回了正确的交易和状态。两版共同通过六题，共同失败一题，没有退步题。[逐题配对](results/paired.json)

共同失败的 R01 暴露了业务资料选取的问题。用户引用页面上的“确认提交”，询问它在扣费核查流程里的含义。系统识别出了咨询动作，却因为“页面”选中了技术支持资料，给出报错和转人工的指引。规则联调版另在 R02 出现了一次实际误写。用户已表示取消，系统仍保留待办，随后到达的旧确认创建了工单。

## 如何读记录

- 每个结果的 `summary` 给出通过题数、失败题号、应建单步骤和禁止新增步骤的计数。35 次调用含一次同请求号重放。重放的原回执可以显示“已创建”，判分时会同时检查重放前后数据库、会话修订号和完整回执是否一致。
- `cases[].steps[]` 保留请求号、模型提议、实际事件与业务回执、数据库中的工单、逐项检查及失败原因。`added_tickets` 将会话、工单号、交易号和状态记录为一组，本轮得到的新增记录用于判定有无误写。
- 一题内的事件、回执、状态及附加条件必须逐步满足，才计为完整通过。这里的九题用于回归具体业务边界。36 道正式封存题的成绩和 CSConv 回复质量盲评分别汇总。

## 复跑

在评测所用的项目代码版本 `6c9f5abc7e0e1b072bcfa95cafc3beac38f465fe` 对应环境中，确保可导入同版本的 `finserve`，并从仓库根目录执行以下 Linux 命令。原版与微调版依次使用同一张 GPU、同一底座修订、4 位 NF4、12 轮历史及关闭思考的模板。请将 `HF_HOME` 和适配器路径设为本机实际位置。

```bash
src=evidence/round1-final/robustness
work=runs/course-qa/robustness
mkdir -p "$work"
cp "$src"/{run.py,cases.json,cases.sha256} "$work"/
(cd "$work" && sha256sum -c cases.sha256)

export HF_HOME=/root/autodl-tmp/finservice-hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python "$work/run.py" --variant both \
  --adapter /root/autodl-tmp/finservice/runs/14b-sft \
  --out "$work/reproduction"
python "$work/run.py" --variant rules --out "$work/reproduction"
```

`both` 生成 `base.json`、`fit.json` 和 `paired.json`，`rules` 生成 `rules.json`。也可用 `--variant base` 或 `--variant fit` 单独运行。使用 Python 3.11 或以上版本，实际运行器会核对用例哈希及加载的神经模型身份，并保护已经存在的同版输出。再次复跑时传入新的输出目录。每份原始结果的 `cases_sha256` 和 `runner_sha256` 都可分别与本目录的用例和运行器核对。[原始运行器](run.py) · [用例 SHA-256](cases.sha256)

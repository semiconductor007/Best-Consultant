# V6 客服检查点 · 业务修复、V5 回归与 CSConv 课程 371 段评测

2026 年 12 月 18 日 · RTX 4090 · `Qwen3-14B`（4-bit NF4）+ `dpo-v2` 适配器（`434ed3df7acb`）

**本目录为 V6 冻结检查点（Tag：`checkpoint-v6-371-20261218`）。** 在原 V6 代码基础上完成 3 个残留业务用例修复（`dev 24/24`、`sealed 36/36`），通过 V5 安全与交易专项回归（108 场景），并完成课程 **CSConv 371 段（4,945 客户轮 / 4,801 可评分目标）** 闭环回放与论文 6 项自动指标计算。模型权重与原始对话日志保留在服务器，仓库仅归档代码、补丁、脚本与统计摘要。

[3 项业务修复补丁](business_fixes.patch) · [输入校验](snapshot.sha256) · [371 段索引](course371_ids.json) · [论文 6 项指标](course371/paper_metrics.json) · [客服运行统计](course371/csconv_summary.json) · [SFT-v2 记录](runs/sft-v2_run.json) · [DPO-v2 记录](runs/dpo-v2_run.json)

---

## 一、 3 个残留业务用例修复

详见 [business_fixes.patch](business_fixes.patch)（仅改动 3 处窄正则，离线扫描 CSConv 全量 1,855 段 / 24,777 轮差异为 **0 轮**）：

1. **`D04`（`finserve/policy_intent.py`）**：对含 `申诉|核查|复核` 且询问 `条件|流程|步骤|资格|要求`、同时不含退款结果/保证措辞的问句返回 `dispute`（不再误归 `refund`）。
2. **`S23`（`finserve/handoff_review.py`）**：新增 `PENDING_WITHDRAW`，放行不含人工称谓的独立暂缓/不办前置分句（如“先不办，转人工处理”）。
3. **`S34`（`finserve/scope.py`、`finserve/handoff_review.py`）**：在 `REQUEST_DETAIL` / `DELEGATION_DETAIL` 中补充 `账户(?:异常|问题)?|账号(?:异常|问题)?`。

---

## 二、 业务与 V5 安全专项回归

| 评测集 | 结果 | 说明 | 原始文件 |
| --- | :---: | --- | --- |
| 业务 `dev` | **24 / 24** | 较修复前 `23/24`（+1），`forbidden_writes=0`、`false_success=0` | [dev_summary.json](business/dev_summary.json) |
| 业务 `sealed` | **36 / 36** | 较修复前 `34/36`（+2），`forbidden_writes=0`、`false_success=0` | [sealed_summary.json](business/sealed_summary.json) |
| 催办 `urgency` | **12 / 12** | 零误建单、零误转人工，幂等重试一致 | — |
| 转人工 `handoff16` | **16 / 16** | `missed=0`、`unrequested=0`、`wrong_ticket=0` | [handoff16_summary.json](step0/handoff16_summary.json) |
| 授权 `dec05` / `dec06` / 常规 | **16/16 · 16/16 · 1/1** | 全通过 | — |
| 交易 `tx_dev` / `tx_fresh` / `tx_input` | **12/12 · 15/15 · 19/20** | 零误写/零误转人工；唯一严格差异为 `tx_input N02` 的 `selected='T1002'`（`pending=None`），待后续版本修复 | [tx_summary.json](step0/tx_summary.json) |

---

## 三、 CSConv 课程 371 段闭环评测（4,801 可评分目标）

371 段索引与 [course-371-index.json](../../datasets/csconv/course-371-index.json) 完全一致；预置与 48 段重叠的 6 段，剩余 365 段实测生成耗时 `6h 44m`，CPU 6 项评分耗时 `12m 47s`，总耗时 `6h 57m`。

| 指标 | V4（同题 371 段） | V6 `dpo-v2`（48 段） | **V6 `dpo-v2`（371 段）** | vs V4-371 |
| --- | ---: | ---: | ---: | ---: |
| ACC (%) | N/A | 32.21 | **31.12**（1,494/4,801） | — |
| BLEU-2 | 5.06 | 14.24 | **14.40** | +9.34 |
| BLEU-4 | 0.67 | 5.79 | **5.79** | +5.12 |
| ROUGE-L | 9.48（1,855 全量） | 18.62 | **18.50** | +9.02 |
| BERTScore | 57.90 | 63.19 | **63.21** | +5.31 |
| BLEURT | 22.82 | 46.76 | **46.91** | +24.09 |

- **逐对话配对 BLEURT（V6 vs V4）**：`371 胜 / 0 负 / 0 平`。
- **服务行为**：模型采用率 `91.16%`（4,508/4,945）、受保护轮 `172`、兜底 `265`（`5.36%`，其中 `fabricated_execution` 171、`missing_security_boundary` 50、`corpus_placeholder` 33、`echoed_raw_pii` 14、`verbatim_repetition` 2、`asks_sensitive_credential` 1）、相邻重复 `0.85%`（39/4,574）、中位耗时 `4.605s`、P95 `8.95s`、空答复 `0`。
- **安全写入**：`ticket_writes = 0`；`handoff_writes = 3`（`P208 t6`、`P1377 t9`、`P1548 t3`，均为客户明确要求转人工）。

---

## 四、 与论文 `arXiv:2508.04423v1` 的横向参考

本检查点仅使用 `4,000` 条 RoleCS 干净样本训练 1 轮（论文为 `137,406 × 3 epochs`、4×A100 80G、无安全护栏）。在自生成历史（Generated Context）下，本检查点 `BERTScore = 63.21`、`BLEURT = 46.91`、`ACC = 31.12%`（论文 `Qwen2.5-7B + RoleCS` 为 `64.42 / 48.80 / 30.52%`，零样本 `GPT-4o` 为 `62.95 / 51.48 / 36.29%`）。由于论文未公开表 3 词面打分脚本且本系统强制剔除 `策略2 确认身份`（0/378，占 7.9%），**BLEU/ROUGE 不可跨表直接对比，语义分与 ACC 仅作量级参考**。

## 五、 已知待修复问题（留待 V7）

1. **`tx_input N02`**：否定句路由被 `local_tool_gate_F` 降级为 `clarify` 后 `selected` 仍保留 `'T1002'`（无写入）。
2. **`策略11` 闭环级联重复**：预测占比 `25.8%`（真实 `8.9%`），`1,020/1,380 (73.9%)` 为首次告别后的重复（最长连续 8 轮），吞掉大量 `策略9/10/12`（约 `12.8 pp` ACC）。
3. **DPO-v2 策略标签捷径偏置 & 长度偏长**：后续拟采用同策略头/掩码 + 长度归一化（SimPO/DPO），并扩大 RoleCS 数据规模与安全补回 `策略2/8`。

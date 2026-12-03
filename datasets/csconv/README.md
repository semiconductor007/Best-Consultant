# CSConv 完整测试集

本项目采用作者公开的全部 **1,855 段中文客服对话**作为扩展测试集。课程包按话题抽取了其中的 371 段。本目录提供其余 1,484 段的独立文件，以及合并后按作者原顺序排列的完整文件。

| 文件 | 对话 | 客户发言 | 客服发言 | 全部发言 |
|---|---:|---:|---:|---:|
| [完整测试集 CSConv.json](full-1855/data/CSConv.json) | 1,855 | 24,777 | 25,810 | 50,587 |
| [新增部分 CSConv.json](extra-1484/data/CSConv.json) | 1,484 | 19,832 | 20,660 | 40,492 |
| 课程子集（[371 段在完整文件中的位置](course-371-index.json)） | 371 | 4,945 | 5,150 | 10,095 |

## 来源与划分

数据来自苏州大学与阿里云通义点金团队的 *Evaluating, Synthesizing, and Enhancing for Customer Support Conversation*（Jie Zhu、Huaixia Dou、Junhui Li、Lifan Guo、Feng Chen、Chi Zhang、Fang Kong，2025）。作者发布的两个数据集中，CSConv 用于评估客服策略和回复质量，RoleCS 用于训练。[论文](https://arxiv.org/html/2508.04423v1) · [官方数据卡](https://huggingface.co/datasets/DianJin/DianJin-CSC-Data/blob/fc4694c66d4426c480d3b420e11862edbfe8787c/README.md) · [作者原始文件](https://huggingface.co/datasets/DianJin/DianJin-CSC-Data/resolve/fc4694c66d4426c480d3b420e11862edbfe8787c/data/CSConv.json)

对每段的完整记录逐一比对，包含话题、发言顺序和每轮的角色、策略、正文。课程 371 段均唯一匹配，两份子集没有交集。位置表中的第一个数字对应课程文件的第一段，数值是它在上游文件中从 1 起算的位置。按上游顺序选取其余位置可重建新增部分。

完整文件与上游修订 `fc4694c66d4426c480d3b420e11862edbfe8787c` 逐字节一致，SHA-256 为 `6f99edead55084986eb8bc7da31f6be0e7a0a8fa82cadb4c7209567fb215a8c9`。两份清单记录原文件哈希、字节数和逐话题计数。[完整集清单](full-1855/manifest.json) · [新增部分清单](extra-1484/manifest.json)

## 导出模型测试输入

从仓库根目录运行以下命令（Python 3.11 或以上），按现有回放格式生成脱敏客户输入、离线参考和盲评抽样。选择所需的测试范围：

```bash
python -m evaluation.public export --course datasets/csconv/full-1855 --out runs/csconv-1855-input
python -m evaluation.public export --course datasets/csconv/extra-1484 --out runs/csconv-1484-input
```

运行回放时，将相应目录中的 `customers.jsonl` 传给 `evaluation.public replay --file`；`offline_references.jsonl` 和 `blind_sample.jsonl` 供离线评审使用。每个范围的对话编号从 P001 开始，请分别使用独立的回放输出目录。完整文件有 730 个客户轮缺少紧接其后的非空客服参考，依赖参考的评分应记录实际可评分轮数。[通用回放与汇总](../../evaluation/public.py)

第一轮已发布的原版与微调版成绩使用课程 **371 段**。本次发布提供扩展测试输入，完整集的模型成绩需按新范围运行后汇总。[第一轮评测记录](../../evidence/round1-final/README.md)

官方数据卡标明 MIT 许可，并请使用者引用上述论文。随此目录附上数据卡关联的阿里云官方 GitHub 项目的许可全文与版权声明。[本地许可](LICENSE) · [上游许可原件](https://github.com/aliyun/qwen-dianjin/blob/a626b083c1c3ff776a88c3c684ec0e186e622c62/LICENSE)

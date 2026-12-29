# 澜屿银行智能客服 · 课程提交材料

[打开 PDF](项目报告.pdf) · [下载可编辑 Word](项目报告.docx) · [完整部署包](https://github.com/semiconductor007/Best-Consultant/releases/download/v8-4d-course-20261229-r3/FinServe-V8-4D-20261229-r3.zip) · [发布页](https://github.com/semiconductor007/Best-Consultant/releases/tag/v8-4d-course-20261229-r3)

第三版报告共 10 页。图 1 用蓝色实线和橙色虚线区分两组数据，图 2 和图 3 保留网页原色。正文说明各模块职责、模拟业务核验和数据划分，按训练日志绘制策略命中率曲线，分开列出 48 段开发选型和 371 段课程回放。另附真实网页四轮交易核查、处理状态、成员信息与 AI 辅助使用说明。组号暂未分配，两位成员的学号和个人分工待补充。此前版本的报告仍保存在上级目录。

## 解压与自检

下载 Release 中的 `FinServe-V8-4D-20261229-r3.zip` 和 [SHA-256 校验文件](FinServe-V8-4D-20261229-r3.zip.sha256)，将两者放在同一目录。使用 Python 3.11 和 Linux 环境运行以下命令。macOS 可用 `shasum -a 256 -c` 替代 `sha256sum -c`。

```bash
sha256sum -c FinServe-V8-4D-20261229-r3.zip.sha256
unzip FinServe-V8-4D-20261229-r3.zip
cd FinServe
python3.11 start.py --check
python3.11 verify_results.py
```

包内 `README.md` 说明如何安装完整依赖、离线加载固定版本的 Qwen3-14B、启动网页和检查模型回复。LoRA、RT-BERT 和分词器已随包提供。仅测试网页与模拟交易可用 `python3.11 start.py --rules`。默认地址为 http://127.0.0.1:8781/ 。

GitHub 自动提供的 Source code 文件不含这两份训练权重。完整包基于源码 fff3342，采用独立启动入口和包内 BERT 配置。网页与评测版本的差异、实验范围分别见[部署验收](../../evidence/acceptance/README.md)和[课程评测](../../evidence/v8-4d-2026-12-29/README.md)。

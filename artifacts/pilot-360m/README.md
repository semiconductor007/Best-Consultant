# 本机流程验证用 LoRA 权重

基础模型为 HuggingFaceTB/SmolLM2-360M-Instruct，版本为 `a10cc1512eabd3dde888204e902eca88bddb4951`。本目录保存本组在课程数据和模拟工单示范上训练的 LoRA 适配器。基础模型需另行获取。[基础模型与许可](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

实际训练 100 步，配置、版本、验证损失和权重校验值见 [run.json](run.json)。本地试训通过了保存、重新加载和网页交互检查。24 道开发任务，原版和微调版均通过 3 道，均有 0 笔误写入，微调版有 14 道题提出过未经确认的办理。当前权重用于复现上述结果。正式模型另行比较 Qwen3-14B 和 Qwen3-8B。

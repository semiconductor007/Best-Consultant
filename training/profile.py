"""Measure real tokenizer lengths, assistant masks, and (optionally) the longest training step."""

import argparse
import json
import math
import time
from pathlib import Path

from finserve.neural import load_base, prompt_ids
from finserve.protocol import ACTIONS, route_messages
from training.data import read_lines
from training.fit import encode


def run(a):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.base, revision=a.revision)
    messages = route_messages([], None, None, "我只想问条件，请先别提交。")
    direct = prompt_ids(tok, messages, 10000)
    switch = "enable_thinking" in tok.get_chat_template()
    if switch:
        baseline = tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        if direct != baseline:
            raise AssertionError("推理输入未使用官方非思考模板")
    pairs = []
    missing = 0
    lengths = []
    supervised = 0
    for row in read_lines(Path(a.data) / "train.jsonl"):
        pair = encode(row, tok, a.length)
        if not pair:
            missing += 1
            continue
        ids, labels = pair
        target_length = sum(i != -100 for i in labels)
        supervised += target_length
        if labels[-target_length:] != ids[-target_length:] or any(
            v != -100 for v in labels[:-target_length]
        ):
            raise AssertionError("监督掩码与回答不匹配")
        size = len(ids)
        lengths.append(size)
        if not pairs or size > len(pairs[0]):
            pairs = pair
    if not lengths:
        raise ValueError("没有可用训练样本")
    lengths.sort()

    def pct(fraction):
        return lengths[math.ceil(len(lengths) * fraction) - 1]

    info = {
        "model": a.label or a.base,
        "revision": a.revision,
        "length_limit": a.length,
        "encoded": len(lengths),
        "skipped": missing,
        "p50_tokens": pct(0.5),
        "p95_tokens": pct(0.95),
        "max_tokens": lengths[-1],
        "target_tokens": supervised,
        "explicit_non_thinking": switch,
        "decision_tokens": {
            k: tok.encode(k, add_special_tokens=False) for k in ACTIONS
        },
    }
    if a.train_step:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        _, base = load_base(a.base, a.revision, a.four_bit, a.device)
        if not str(base.device).startswith("cuda"):
            raise ValueError("显存探测需要 CUDA")
        if a.four_bit:
            base = prepare_model_for_kbit_training(
                base, use_gradient_checkpointing=True
            )
        else:
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            base.enable_input_require_grads()
        base.config.use_cache = False
        model = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules="all-linear",
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )
        # The PEFT wrapper can report training while the loaded transformer is still in eval mode.
        # Recursively enable training so checkpointing matches the real optimizer run.
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4)
        dev = model.device
        torch.cuda.reset_peak_memory_stats(dev)
        started = time.perf_counter()
        ids = torch.tensor([pairs[0]], device=dev)
        labels = torch.tensor([pairs[1]], device=dev)
        value = model(input_ids=ids, labels=labels, use_cache=False).loss
        if not torch.isfinite(value):
            raise ValueError("训练峰值探测损失非有限值")
        value.backward()
        optimizer.step()
        torch.cuda.synchronize(dev)
        info["train_step"] = {
            "loss": float(value.detach()),
            "seconds": round(time.perf_counter() - started, 3),
            "peak_allocated_mib": int(torch.cuda.max_memory_allocated(dev) / 1048576),
            "peak_reserved_mib": int(torch.cuda.max_memory_reserved(dev) / 1048576),
            "card": torch.cuda.get_device_name(dev),
        }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--label")
    p.add_argument("--revision")
    p.add_argument("--data", default="runs/data")
    p.add_argument("--length", default=2048, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--train-step", action="store_true")
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--device")
    print(json.dumps(run(p.parse_args()), ensure_ascii=False, indent=2))

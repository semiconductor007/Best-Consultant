"""Single-GPU supervised LoRA training with an explicit assistant-only loss mask."""

import argparse
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

from finserve.neural import identity, load_base, prompt_ids, weight_hash
from .data import digest, read_lines


def encode(row, tok, limit):
    target = tok.encode(row["target"], add_special_tokens=False) + [tok.eos_token_id]
    if len(target) >= limit:
        return None
    try:
        prefix = prompt_ids(tok, row["messages"], limit - len(target))
    except ValueError:
        return None
    return prefix + target, [-100] * len(prefix) + target


def fit(a):
    import accelerate
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if (
        a.steps < 0
        or a.checkpoint_every < 0
        or min(a.accumulate, a.epochs, a.length, a.rank) < 1
        or a.lr <= 0
    ):
        raise ValueError("训练参数无效")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("请给本次训练指定一个空输出目录")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok, base = load_base(a.base, a.revision, a.four_bit, a.device)
    fingerprint = identity(base)
    base_rev = getattr(base.config, "_commit_hash", None) or a.revision
    if a.four_bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base.enable_input_require_grads()
    base.config.use_cache = False
    # "all-linear" covers the native projection names of both Qwen and GLM.
    model = get_peft_model(
        base,
        LoraConfig(
            r=a.rank,
            lora_alpha=2 * a.rank,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules="all-linear",
            bias="none",
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    train = read_lines(Path(a.data) / "train.jsonl")
    valid = read_lines(Path(a.data) / "valid.jsonl")
    if {r["group"] for r in train} & {r["group"] for r in valid}:
        raise ValueError("训练与验证分组重叠")
    rng = random.Random(a.seed)
    rng.shuffle(train)
    rng.shuffle(valid)
    if a.steps:
        # The pilot exercises both router and conversation losses in a bounded run.
        decisions = [r for r in train if r["kind"] == "decision"]
        replies = [r for r in train if r["kind"] == "dialogue"]
        train = [
            rng.choice(replies if i % 4 == 0 else decisions)
            for i in range(a.steps * a.accumulate + 32)
        ]

    def materialize(rows):
        items = []
        for row in rows:
            pair = encode(row, tok, a.length)
            if pair:
                items.append((row["kind"], *pair))
        return items

    samples = materialize(train)
    validation = materialize(valid[: a.eval_examples])
    if not samples or not validation:
        raise ValueError("没有可用的完整训练或验证样本")
    if a.steps:
        count = a.steps
    else:
        count = math.ceil(len(samples) / a.accumulate) * a.epochs
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=a.lr
    )
    device = model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def loss(item):
        _, ids, labels = item
        return model(
            input_ids=torch.tensor([ids], device=device),
            labels=torch.tensor([labels], device=device),
            use_cache=False,
        ).loss

    def evaluate():
        model.eval()
        with torch.no_grad():
            value = sum(float(loss(item)) for item in validation) / len(validation)
        model.train()
        return round(value, 5)

    before = evaluate()
    started = time.perf_counter()
    train_manifest = json.loads(
        (Path(a.data) / "manifest.json").read_text(encoding="utf-8")
    )
    base_info = {
        "base": a.model_id or Path(a.base).name,
        "base_revision": base_rev,
        "history_turns": train_manifest.get("history_turns", 3),
        "base_config_fingerprint": fingerprint,
        "rank": a.rank,
        "learning_rate": a.lr,
        "length": a.length,
        "accumulation": a.accumulate,
        "seed": a.seed,
        "four_bit": a.four_bit,
        "trainable_parameters": trainable,
        "model_parameters": total,
        "train_pool": dict(Counter(r[0] for r in samples)),
        "validation_examples": len(validation),
        "validation_loss_before": before,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "accelerate": accelerate.__version__,
        },
        "train_sha256": digest(Path(a.data) / "train.jsonl"),
        "valid_sha256": digest(Path(a.data) / "valid.jsonl"),
    }

    def save_adapter(destination, step, tokens_seen):
        valid_loss = evaluate()
        model.save_pretrained(destination, safe_serialization=True)
        result = {
            **base_info,
            "steps": step,
            "planned_steps": count,
            "adapter_sha256": weight_hash(destination / "adapter_model.safetensors"),
            "validation_loss_after": valid_loss,
            "processed_tokens": tokens_seen,
            "wall_seconds": round(time.perf_counter() - started, 2),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated(device) / 1048576)
            if device.type == "cuda"
            else None,
        }
        pending = destination / "run.json.tmp"
        pending.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pending.replace(destination / "run.json")
        return result

    tokens = 0
    index = 0
    model.train()
    with (out / "steps.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, count + 1):
            optimizer.zero_grad(set_to_none=True)
            if a.steps:
                batch = [
                    samples[(index + j) % len(samples)] for j in range(a.accumulate)
                ]
            else:
                batch = samples[index : index + a.accumulate]
            acc = 0.0
            for item in batch:
                error = loss(item)
                if not torch.isfinite(error):
                    raise ValueError("训练损失非有限值")
                (error / len(batch)).backward()
                acc += float(error.detach())
                tokens += len(item[1])
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), 1.0
            )
            optimizer.step()
            index += len(batch)
            if index >= len(samples):
                rng.shuffle(samples)
                index = 0
            point = {"step": step, "loss": round(acc / len(batch), 5)}
            log.write(json.dumps(point) + "\n")
            log.flush()
            if step == 1 or step % 10 == 0 or step == count:
                print(point, flush=True)
            if a.checkpoint_every and step < count and step % a.checkpoint_every == 0:
                checkpoint = out / "checkpoints" / f"step-{step:04d}"
                info = save_adapter(checkpoint, step, tokens)
                print(
                    f"Saved step {step}, validation loss {info['validation_loss_after']}",
                    flush=True,
                )
    info = save_adapter(out, count, tokens)
    print(json.dumps(info, ensure_ascii=False), flush=True)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--revision")
    p.add_argument("--model-id")
    p.add_argument("--data", default="runs/data")
    p.add_argument("--out", required=True)
    p.add_argument("--device")
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accumulate", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="每隔指定优化步数保存可独立加载的适配器及验证结果",
    )
    p.add_argument("--seed", type=int, default=2413)
    p.add_argument("--eval-examples", type=int, default=32)
    return p


if __name__ == "__main__":
    fit(arguments().parse_args())

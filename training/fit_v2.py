"""Round-2 multi-task QLoRA SFT trainer with cosine LR schedule, warmup, and per-task validation.

Saves adapters 100% compatible with finserve.neural.Neural (exact run.json schema
including base_revision, base_config_fingerprint, adapter_sha256, history_turns).
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import platform
import random
import time

from finserve.neural import identity, load_base, prompt_ids, weight_hash
from .data import digest, read_lines


def encode(row, tok, limit):
    target = tok.encode(row["target"], add_special_tokens=False) + [tok.eos_token_id]
    if len(target) >= limit - 64:
        return None
    try:
        prefix = prompt_ids(tok, row["messages"], limit - len(target))
    except ValueError:
        return None
    return prefix + target, [-100] * len(prefix) + target


def lr_multiplier(step, total_steps, warmup_steps, min_ratio=0.1):
    if step <= warmup_steps:
        return max(0.05, step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def fit_v2(a):
    import accelerate
    import peft
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("请为本次训练指定一个空输出目录")
    out.mkdir(parents=True, exist_ok=True)

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok, base = load_base(a.base, a.revision, a.four_bit, a.device)
    fingerprint = identity(base)
    base_rev = getattr(base.config, "_commit_hash", None) or a.revision

    if a.four_bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    base.config.use_cache = False

    if a.init_adapter:
        model = PeftModel.from_pretrained(base, str(a.init_adapter), is_trainable=True)
    else:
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

    train_rows = read_lines(Path(a.data) / "train.jsonl")
    valid_rows = read_lines(Path(a.data) / "valid.jsonl")
    if {r["group"] for r in train_rows} & {r["group"] for r in valid_rows}:
        raise ValueError("训练与验证分组重叠")

    rng = random.Random(a.seed)
    rng.shuffle(train_rows)

    def materialize(rows):
        items = []
        skipped = 0
        for row in rows:
            pair = encode(row, tok, a.length)
            if pair:
                items.append((row["kind"], *pair))
            else:
                skipped += 1
        return items, skipped

    samples, skipped_train = materialize(train_rows)
    # Stratified fixed validation subset so every task kind is tracked cleanly.
    by_kind_valid = defaultdict(list)
    for r in valid_rows:
        by_kind_valid[r["kind"]].append(r)
    val_subset = []
    for kind in sorted(by_kind_valid):
        bucket = list(by_kind_valid[kind])
        rng.shuffle(bucket)
        val_subset.extend(bucket[: a.eval_per_kind])
    validation, skipped_valid = materialize(val_subset)

    if not samples or not validation:
        raise ValueError("没有可用的完整训练或验证样本")

    count = a.steps if a.steps else math.ceil(len(samples) / a.accumulate) * a.epochs
    warmup_steps = max(4, int(round(count * a.warmup_ratio)))

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=a.lr,
        weight_decay=a.weight_decay,
    )
    device = model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def compute_loss(item):
        _, ids, labels = item
        return model(
            input_ids=torch.tensor([ids], device=device),
            labels=torch.tensor([labels], device=device),
            use_cache=False,
        ).loss

    def evaluate():
        model.eval()
        sums = defaultdict(float)
        cnts = defaultdict(int)
        with torch.no_grad():
            for item in validation:
                val = float(compute_loss(item))
                sums[item[0]] += val
                cnts[item[0]] += 1
                sums["overall"] += val
                cnts["overall"] += 1
        model.train()
        return {k: round(sums[k] / cnts[k], 5) for k in sorted(sums)}

    before_losses = evaluate()
    print(f"Initial validation losses: {before_losses}", flush=True)
    started = time.perf_counter()
    train_manifest = json.loads((Path(a.data) / "manifest.json").read_text(encoding="utf-8"))

    base_info = {
        "trainer": "fit_v2",
        "base": a.model_id or Path(a.base).name,
        "base_revision": base_rev,
        "init_adapter": str(a.init_adapter) if a.init_adapter else None,
        "history_turns": train_manifest.get("history_turns", 12),
        "base_config_fingerprint": fingerprint,
        "rank": a.rank,
        "learning_rate": a.lr,
        "schedule": f"cosine_warmup_{a.warmup_ratio}",
        "weight_decay": a.weight_decay,
        "length": a.length,
        "accumulation": a.accumulate,
        "epochs": a.epochs,
        "seed": a.seed,
        "four_bit": a.four_bit,
        "trainable_parameters": trainable,
        "model_parameters": total,
        "train_pool": dict(Counter(r[0] for r in samples)),
        "skipped_train": skipped_train,
        "skipped_valid": skipped_valid,
        "validation_examples": len(validation),
        "validation_pool": dict(Counter(r[0] for r in validation)),
        "validation_loss_before": before_losses["overall"],
        "validation_losses_before": before_losses,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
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
        destination.mkdir(parents=True, exist_ok=True)
        losses = evaluate()
        model.save_pretrained(destination, safe_serialization=True)
        result = {
            **base_info,
            "steps": step,
            "planned_steps": count,
            "adapter_sha256": weight_hash(destination / "adapter_model.safetensors"),
            "validation_loss_after": losses["overall"],
            "validation_losses_after": losses,
            "processed_tokens": tokens_seen,
            "wall_seconds": round(time.perf_counter() - started, 2),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated(device) / 1048576)
            if device.type == "cuda"
            else None,
        }
        tmp = destination / "run.json.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(destination / "run.json")
        return result

    tokens = 0
    index = 0
    model.train()
    with (out / "steps.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, count + 1):
            mult = lr_multiplier(step, count, warmup_steps)
            cur_lr = a.lr * mult
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            batch = []
            for _ in range(a.accumulate):
                if index >= len(samples):
                    rng.shuffle(samples)
                    index = 0
                batch.append(samples[index])
                index += 1

            acc_loss = 0.0
            for item in batch:
                err = compute_loss(item)
                if not torch.isfinite(err):
                    raise ValueError(f"非有限训练损失 at step {step}")
                (err / len(batch)).backward()
                acc_loss += float(err.detach())
                tokens += len(item[1])

            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), 1.0
            )
            optimizer.step()

            point = {
                "step": step,
                "loss": round(acc_loss / len(batch), 5),
                "lr": round(cur_lr, 8),
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            log.write(json.dumps(point) + "\n")
            log.flush()
            if step == 1 or step % 10 == 0 or step == count:
                print(point, flush=True)
            if a.checkpoint_every and step < count and step % a.checkpoint_every == 0:
                ckpt = out / "checkpoints" / f"step-{step:04d}"
                info = save_adapter(ckpt, step, tokens)
                print(f"Saved step {step}: {info['validation_losses_after']}", flush=True)

    info = save_adapter(out, count, tokens)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--revision")
    p.add_argument("--model-id")
    p.add_argument("--init-adapter", type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device")
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--accumulate", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2413)
    p.add_argument("--eval-per-kind", type=int, default=24)
    return p


if __name__ == "__main__":
    fit_v2(arguments().parse_args())

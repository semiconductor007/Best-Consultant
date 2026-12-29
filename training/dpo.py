"""Exact single-GPU QLoRA DPO (+ optional NLL regularization) trainer with precomputed reference log-probs.

Precomputes reference log-probabilities under the exact initial SFT adapter once
before training, giving exact DPO against pi_ref = pi_SFT with zero extra VRAM
and 2x faster training steps on a single 24 GB GPU.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import random
import time

from finserve.neural import identity, load_base, prompt_ids, weight_hash
from .data import digest, read_lines
from .fit_v2 import lr_multiplier


def _split_reply_header(text):
    marker = "[回复]"
    idx = text.find(marker)
    if idx == -1:
        return "", text
    end = idx + len(marker)
    while end < len(text) and text[end] == " ":
        end += 1
    return text[:end], text[end:]


def encode_pair(row, tok, limit, mask_strategy_header=False):
    if mask_strategy_header:
        ch_hdr, ch_body = _split_reply_header(row["chosen"])
        rj_hdr, rj_body = _split_reply_header(row["rejected"])
        ch_hdr_ids = tok.encode(ch_hdr, add_special_tokens=False) if ch_hdr else []
        rj_hdr_ids = tok.encode(rj_hdr, add_special_tokens=False) if rj_hdr else []
        chosen_ids = ch_hdr_ids + tok.encode(ch_body, add_special_tokens=False) + [tok.eos_token_id]
        rejected_ids = rj_hdr_ids + tok.encode(rj_body, add_special_tokens=False) + [tok.eos_token_id]
        ch_off, rj_off = len(ch_hdr_ids), len(rj_hdr_ids)
    else:
        chosen_ids = tok.encode(row["chosen"], add_special_tokens=False) + [tok.eos_token_id]
        rejected_ids = tok.encode(row["rejected"], add_special_tokens=False) + [tok.eos_token_id]
        ch_off = rj_off = 0
    max_resp = max(len(chosen_ids), len(rejected_ids))
    if max_resp >= limit - 64:
        return None
    try:
        prefix = prompt_ids(tok, row["messages"], limit - max_resp)
    except ValueError:
        return None
    return {
        "kind": row.get("kind", "dpo"),
        "group": row["group"],
        "prefix_len": len(prefix),
        "chosen_start": len(prefix) + ch_off,
        "rejected_start": len(prefix) + rj_off,
        "chosen_ids": prefix + chosen_ids,
        "rejected_ids": prefix + rejected_ids,
    }


def sequence_logp(model, ids, prefix_len, device):
    """Compute exact sum of log-probabilities over response tokens (ids[prefix_len:])."""
    import torch
    import torch.nn.functional as F

    inp = torch.tensor([ids], device=device)
    logits = model(input_ids=inp, use_cache=False).logits[0, prefix_len - 1 : -1].float()
    targets = inp[0, prefix_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(1, targets[:, None]).squeeze(1)
    return token_lp.sum(), token_lp.mean()


def dpo_objective(pi_w, pi_l, ref_w, ref_l, mean_pi_w, beta=0.1, nll_alpha=0.1, dpop_lambda=0.0):
    """DPO loss with optional NLL anchor and DPOP positive log-prob protection (Pal et al. 2024)."""
    import torch
    import torch.nn.functional as F

    penalty = dpop_lambda * torch.clamp(ref_w - pi_w, min=0.0) if dpop_lambda > 0.0 else 0.0
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l) - penalty)
    dpo_loss = -F.logsigmoid(margin)
    nll_loss = -mean_pi_w
    total = dpo_loss + nll_alpha * nll_loss
    return total, dpo_loss.detach(), margin.detach()


def dpo_step_pair(model, item, device, beta, nll_alpha, scale, rng, length_norm=False, dpop_lambda=0.0):
    """Memory-safe exact DPO (+ NLL, optional length_norm & DPOP) backward using single-sequence peak VRAM."""
    import torch
    import torch.nn.functional as F

    ch_start = item.get("chosen_start", item["prefix_len"])
    rj_start = item.get("rejected_start", item["prefix_len"])
    fork_devices = [device] if device.type == "cuda" else []
    pair_seed = rng.randrange(0, 2**31)
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(pair_seed)
        with torch.no_grad():
            pl_sum, pl_mean = sequence_logp(model, item["rejected_ids"], rj_start, device)
            pl_val = float((pl_mean if length_norm else pl_sum).item())

    pw_sum, mpw = sequence_logp(model, item["chosen_ids"], ch_start, device)
    pw_stat = mpw if length_norm else pw_sum
    pw_val = float(pw_stat.detach().item())
    mpw_val = float(mpw.detach().item())
    dpop_active = dpop_lambda > 0.0 and pw_val < item["ref_w"]
    dpop_pen = dpop_lambda * (item["ref_w"] - pw_val) if dpop_active else 0.0
    margin_val = beta * ((pw_val - item["ref_w"]) - (pl_val - item["ref_l"]) - dpop_pen)
    dpo_l_val = float(F.softplus(torch.tensor(-margin_val, dtype=torch.float64)).item())
    total_loss_val = dpo_l_val - nll_alpha * mpw_val
    if not math.isfinite(total_loss_val):
        raise ValueError("非有限 DPO 损失")
    neg_sig = float(torch.sigmoid(torch.tensor(-margin_val, dtype=torch.float64)).item())
    w_coeff = -beta * neg_sig * (1.0 + (dpop_lambda if dpop_active else 0.0))
    ((w_coeff * pw_stat - nll_alpha * mpw) * scale).backward()
    del pw_sum, mpw, pw_stat

    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(pair_seed)
        pl_sum, pl_mean = sequence_logp(model, item["rejected_ids"], rj_start, device)
        pl_stat = pl_mean if length_norm else pl_sum
        (((beta * neg_sig) * pl_stat) * scale).backward()
        del pl_sum, pl_mean, pl_stat

    return total_loss_val, dpo_l_val, margin_val


def train_dpo(a):
    import accelerate
    import peft
    import torch
    import transformers
    from peft import PeftModel, prepare_model_for_kbit_training

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("请为本次 DPO 训练指定空输出目录")
    out.mkdir(parents=True, exist_ok=True)

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    init_info = json.loads((Path(a.init_adapter) / "run.json").read_text(encoding="utf-8"))
    revision = a.revision or init_info.get("base_revision")
    tok, base = load_base(a.base, revision, a.four_bit, a.device)
    fingerprint = identity(base)
    base_rev = getattr(base.config, "_commit_hash", None) or revision

    if a.four_bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    base.config.use_cache = False

    model = PeftModel.from_pretrained(base, str(a.init_adapter), is_trainable=True)
    trainable, total = model.get_nb_trainable_parameters()
    device = model.device

    train_rows = read_lines(Path(a.data) / "train.jsonl")
    valid_rows = read_lines(Path(a.data) / "valid.jsonl")
    if {r["group"] for r in train_rows} & {r["group"] for r in valid_rows}:
        raise ValueError("DPO 训练与验证分组重叠")

    rng = random.Random(a.seed)
    rng.shuffle(train_rows)

    train_items = [x for r in train_rows if (x := encode_pair(r, tok, a.length, mask_strategy_header=a.mask_strategy_header))]
    valid_items = [x for r in valid_rows[: a.eval_examples] if (x := encode_pair(r, tok, a.length, mask_strategy_header=a.mask_strategy_header))]
    if not train_items or not valid_items:
        raise ValueError("没有可用的 DPO 样本")

    # 1. Precompute exact reference log-probs under the initial SFT adapter.
    print(f"Precomputing reference log-probs for {len(train_items)} train + {len(valid_items)} valid pairs...", flush=True)
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for bucket in (train_items, valid_items):
            for item in bucket:
                rw_s, rw_m = sequence_logp(model, item["chosen_ids"], item.get("chosen_start", item["prefix_len"]), device)
                rl_s, rl_m = sequence_logp(model, item["rejected_ids"], item.get("rejected_start", item["prefix_len"]), device)
                rw = rw_m if a.length_norm else rw_s
                rl = rl_m if a.length_norm else rl_s
                item["ref_w"] = float(rw.item())
                item["ref_l"] = float(rl.item())
    print(f"Reference precomputation finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def evaluate():
        model.eval()
        tot_loss = tot_margin = hits = 0.0
        with torch.no_grad():
            for item in valid_items:
                pw_s, mpw = sequence_logp(model, item["chosen_ids"], item.get("chosen_start", item["prefix_len"]), device)
                pl_s, pl_m = sequence_logp(model, item["rejected_ids"], item.get("rejected_start", item["prefix_len"]), device)
                pw = mpw if a.length_norm else pw_s
                pl = pl_m if a.length_norm else pl_s
                loss, dpo_l, margin = dpo_objective(
                    pw, pl, item["ref_w"], item["ref_l"], mpw, beta=a.beta, nll_alpha=a.nll_alpha, dpop_lambda=a.dpop_lambda
                )
                tot_loss += float(dpo_l.item())
                tot_margin += float(margin.item())
                hits += 1.0 if float(margin.item()) > 0.0 else 0.0
        model.train()
        n = len(valid_items)
        return {
            "dpo_loss": round(tot_loss / n, 5),
            "reward_margin": round(tot_margin / n, 5),
            "preference_acc": round(100.0 * hits / n, 2),
        }

    before = evaluate()
    print(f"Initial DPO valid metrics: {before}", flush=True)

    count = a.steps if a.steps else math.ceil(len(train_items) / a.accumulate) * a.epochs
    warmup_steps = max(2, int(round(count * a.warmup_ratio)))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=a.lr,
        weight_decay=0.01,
    )
    started = time.perf_counter()

    base_info = {
        "trainer": "dpo",
        "base": a.model_id or init_info.get("base") or Path(a.base).name,
        "base_revision": base_rev,
        "init_adapter": str(a.init_adapter),
        "init_adapter_sha256": init_info.get("adapter_sha256"),
        "history_turns": init_info.get("history_turns", 12),
        "base_config_fingerprint": fingerprint,
        "rank": init_info.get("rank", 16),
        "learning_rate": a.lr,
        "beta": a.beta,
        "nll_alpha": a.nll_alpha,
        "length_norm": a.length_norm,
        "mask_strategy_header": a.mask_strategy_header,
        "dpop_lambda": a.dpop_lambda,
        "length": a.length,
        "accumulation": a.accumulate,
        "epochs": a.epochs,
        "seed": a.seed,
        "four_bit": a.four_bit,
        "trainable_parameters": trainable,
        "model_parameters": total,
        "train_pool": dict(Counter(it["kind"] for it in train_items)),
        "validation_examples": len(valid_items),
        "validation_loss_before": before["dpo_loss"],
        "dpo_valid_before": before,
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

    def save_adapter(destination, step):
        destination.mkdir(parents=True, exist_ok=True)
        metrics = evaluate()
        model.save_pretrained(destination, safe_serialization=True)
        result = {
            **base_info,
            "steps": step,
            "planned_steps": count,
            "adapter_sha256": weight_hash(destination / "adapter_model.safetensors"),
            "validation_loss_after": metrics["dpo_loss"],
            "dpo_valid_after": metrics,
            "wall_seconds": round(time.perf_counter() - started, 2),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated(device) / 1048576)
            if device.type == "cuda"
            else None,
        }
        tmp = destination / "run.json.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(destination / "run.json")
        return result

    index = 0
    model.train()
    with (out / "steps.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, count + 1):
            cur_lr = a.lr * lr_multiplier(step, count, warmup_steps)
            for grp in optimizer.param_groups:
                grp["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            batch = []
            for _ in range(a.accumulate):
                if index >= len(train_items):
                    rng.shuffle(train_items)
                    index = 0
                batch.append(train_items[index])
                index += 1

            acc_loss = acc_dpo = acc_margin = acc_hits = 0.0
            scale = 1.0 / len(batch)
            for item in batch:
                try:
                    loss_v, dpo_l_v, margin_v = dpo_step_pair(
                        model, item, device, a.beta, a.nll_alpha, scale, rng,
                        length_norm=a.length_norm, dpop_lambda=a.dpop_lambda,
                    )
                except ValueError as exc:
                    raise ValueError(f"{exc} at step {step}") from exc
                acc_loss += loss_v
                acc_dpo += dpo_l_v
                acc_margin += margin_v
                acc_hits += 1.0 if margin_v > 0.0 else 0.0

            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), 1.0
            )
            optimizer.step()

            point = {
                "step": step,
                "loss": round(acc_loss / len(batch), 5),
                "dpo_loss": round(acc_dpo / len(batch), 5),
                "margin": round(acc_margin / len(batch), 4),
                "acc": round(100.0 * acc_hits / len(batch), 1),
                "lr": round(cur_lr, 8),
                "elapsed_s": round(time.perf_counter() - started, 1),
            }
            log.write(json.dumps(point) + "\n")
            log.flush()
            if step == 1 or step % 5 == 0 or step == count:
                print(point, flush=True)
            if a.checkpoint_every and step < count and step % a.checkpoint_every == 0:
                ckpt = out / "checkpoints" / f"step-{step:04d}"
                info = save_adapter(ckpt, step)
                print(f"Saved DPO step {step}: {info['dpo_valid_after']}", flush=True)

    info = save_adapter(out, count)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--revision")
    p.add_argument("--model-id")
    p.add_argument("--init-adapter", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device")
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--nll-alpha", type=float, default=0.15)
    p.add_argument("--length-norm", action="store_true")
    p.add_argument("--mask-strategy-header", action="store_true")
    p.add_argument("--dpop-lambda", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--accumulate", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=30)
    p.add_argument("--seed", type=int, default=2413)
    p.add_argument("--eval-examples", type=int, default=80)
    return p


if __name__ == "__main__":
    train_dpo(arguments().parse_args())

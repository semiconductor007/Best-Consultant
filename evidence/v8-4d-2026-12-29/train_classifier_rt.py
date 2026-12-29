"""Runtime-aligned CSConv-1154 BERT strategy classifier (fixes Turn-1 greeting mismatch & closed-loop drift).

Two controlled modes (same csconv1442_split.json, 0 overlap with 701 eval dialogues, 1,800 steps):
  - cust_only : Strips leading supporter greeting before customer Turn 1 AND uses ONLY customer utterances
                in history (轮次:t [SEP] 客户:cur_u [SEP] 上文|客:u_{t-2} / 客:u_{t-1}).
                100% INVARIANT to closed-loop generated assistant reply drift!
  - drop50    : Strips leading supporter greeting before customer Turn 1 AND keeps last 4 turns with
                50% random assistant-reply dropout during training (robust to assistant style drift).
"""
import argparse
import hashlib
import json
import math
import random
import re
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

STRATEGIES = (
    "策略1 礼貌问候",
    "策略2 确认身份",
    "策略3 重述或转述",
    "策略4 细化问题",
    "策略5 情感管理",
    "策略6 提供建议",
    "策略7 信息传达",
    "策略8 解决实施",
    "策略9 反馈请求",
    "策略10 关系延续",
    "策略11 感谢与告别",
    "策略12 其它",
)
S2I = {s: i for i, s in enumerate(STRATEGIES)}
MASK_PII = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|\d{15,19})(?!\d)|[\w.+-]+@[\w.-]+")
BERT_PATH = "/root/csconv-paper-metrics-20261206/models/bert-base-chinese"
CSCONV_PATH = Path("/root/csconv-paper-metrics-20261206/CSConv.json")
SPLIT_PATH = Path("/root/autodl-tmp/v8-work/csconv1442_split.json")
VALID24_TRACES = Path("/root/autodl-tmp/v8-work/eval-sft-valid24-bare/csconv/traces")


def norm_fp(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub(r"\d+", "0", s)
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", s).lower()


def norm_text(s):
    s = unicodedata.normalize("NFKC", s or "").strip()
    s = MASK_PII.sub("[NUM]", s)
    return re.sub(r"\s+", " ", s)


def format_rt_context(cur_u, prev_pairs, customer_turn_idx, hist_mode="cust_only", drop_asst=False):
    """Exact runtime-aligned context matching v6_eval.py (no Turn-0 greeting, no gold strategies).

    `prev_pairs`: list of (user_text, asst_text) from prior turns (empty at customer turn 1!).
    """
    lines = [f"轮次:{min(customer_turn_idx, 20)}", f"客户:{norm_text(cur_u)}"]
    if prev_pairs:
        if hist_mode == "cust_only" or drop_asst:
            # Up to 3 prior customer utterances
            h_strs = [f"客:{norm_text(u)[:80]}" for u, _ in prev_pairs[-3:] if u]
        else:
            # Last 2 (user, assistant) turns = 4 messages
            h_strs = []
            for u, a in prev_pairs[-2:]:
                if u:
                    h_strs.append(f"客:{norm_text(u)[:80]}")
                if a:
                    h_strs.append(f"服:{norm_text(a)[:80]}")
        if h_strs:
            lines.append("上文|" + " / ".join(h_strs))
    return " [SEP] ".join(lines)


def extract_rt_examples(dialogues):
    """Extract raw (cid, turn_idx, c_idx, cur_u, prev_pairs, label) stripping any leading supporter turn."""
    out = []
    for cid, dlg in dialogues:
        prev_pairs = []
        c_idx = 0
        for i, t in enumerate(dlg):
            if t["speaker"] != "客户":
                continue
            c_idx += 1
            u = t.get("text", "")
            a = ""
            st = ""
            if i + 1 < len(dlg) and dlg[i + 1]["speaker"] == "客服":
                a = dlg[i + 1].get("text", "")
                st = dlg[i + 1].get("strategy", "")
            if st in S2I:
                out.append({
                    "cid": cid,
                    "turn_idx": i + 1,
                    "c_idx": c_idx,
                    "u": u,
                    "prev_pairs": list(prev_pairs),
                    "label": S2I[st],
                })
            prev_pairs.append((u, a))
    return out


def extract_closed_loop_valid24(cs):
    """Extract TRUE closed-loop (u, generated_prev_pairs, ref_label) from eval-sft-valid24-bare."""
    out = []
    for f in sorted(VALID24_TRACES.glob("*.json")):
        d = json.loads(f.read_text())
        pid = d["id"]
        dlg = cs[int(pid[1:]) - 1]["dialogue"]
        refs = []
        for i, t in enumerate(dlg):
            if t["speaker"] == "客户":
                st = dlg[i + 1].get("strategy", "") if i + 1 < len(dlg) and dlg[i + 1]["speaker"] == "客服" else ""
                refs.append((t.get("text", ""), st))
        prev_pairs = []
        for c_idx, (turn, (u, r_st)) in enumerate(zip(d["turns"], refs), 1):
            if r_st in S2I:
                out.append({
                    "cid": pid,
                    "c_idx": c_idx,
                    "u": u,
                    "prev_pairs": list(prev_pairs),
                    "label": S2I[r_st],
                })
            prev_pairs.append((u, turn.get("reply", "")))
    return out


class DualHeadBert(nn.Module):
    def __init__(self, model_path, dropout=0.15):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.strat_head = nn.Linear(h, 12)
        self.stage_head = nn.Linear(h, 5)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.drop(out.last_hidden_state[:, 0])
        return self.strat_head(cls), self.stage_head(cls)


@torch.no_grad()
def evaluate_rows(model, rows, tok, device, hist_mode, max_len=384):
    model.eval()
    texts = [format_rt_context(r["u"], r["prev_pairs"], r["c_idx"], hist_mode=hist_mode, drop_asst=False) for r in rows]
    labels = [r["label"] for r in rows]
    preds, all_logits = [], []
    top3_hits = 0
    for i in range(0, len(texts), 64):
        enc = tok(texts[i : i + 64], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            sl, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        sl_f = sl.float().cpu()
        all_logits.append(sl_f)
        preds.extend(sl_f.argmax(-1).tolist())
        t3s = sl_f.topk(3, dim=-1).indices.tolist()
        for t3, y in zip(t3s, labels[i : i + 64]):
            if y in t3:
                top3_hits += 1
    logits = torch.cat(all_logits, dim=0)
    n = max(len(labels), 1)
    hits = sum(p == g for p, g in zip(preds, labels))
    f1s = []
    per_cls = {}
    for c in range(12):
        tp = sum(p == c and g == c for p, g in zip(preds, labels))
        fp = sum(p == c and g != c for p, g in zip(preds, labels))
        fn = sum(p != c and g == c for p, g in zip(preds, labels))
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if tp + fn > 0:
            f1s.append(f1)
        per_cls[STRATEGIES[c]] = {"ref": tp + fn, "pred": tp + fp, "tp": tp, "rec": round(rec * 100, 1)}
    return {
        "acc": round(100 * hits / n, 2),
        "top3_acc": round(100 * top3_hits / n, 2),
        "macro_f1": round(100 * sum(f1s) / max(len(f1s), 1), 2),
        "hits": hits,
        "n": n,
        "per_class": per_cls,
    }, logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hist-mode", choices=("cust_only", "drop50"), required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--total-steps", type=int, default=1800)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--seed", type=int, default=2413)
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    cs = json.loads(CSCONV_PATH.read_text(encoding="utf-8"))

    # Zero overlap with 701 eval dialogues
    eval_ids = set(split["excluded_course371"]) | set(split["excluded_panel48"]) | set(split["valid"]) | set(split["internal_test"])
    eval_fps = {"|".join(norm_fp(t["text"]) for t in cs[int(pid[1:]) - 1]["dialogue"] if t["speaker"] == "客户") for pid in eval_ids}
    tr_dlgs = []
    for pid in split["train"]:
        dlg = cs[int(pid[1:]) - 1]["dialogue"]
        if "|".join(norm_fp(t["text"]) for t in dlg if t["speaker"] == "客户") not in eval_fps:
            tr_dlgs.append((pid, dlg))
    tr_rows = extract_rt_examples(tr_dlgs)
    va_rows = extract_rt_examples([(pid, cs[int(pid[1:]) - 1]["dialogue"]) for pid in split["valid"]])
    cl24_rows = extract_closed_loop_valid24(cs)

    tok = AutoTokenizer.from_pretrained(BERT_PATH)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    rng = random.Random(a.seed + 505)
    rng_drop = random.Random(a.seed + 606)

    model = DualHeadBert(BERT_PATH).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warmup = max(20, int(a.total_steps * 0.08))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup if st < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(a.total_steps - warmup, 1))),
    )

    def stream():
        buf = list(tr_rows)
        while True:
            rng.shuffle(buf)
            for item in buf:
                yield item

    it = stream()
    best_acc = -1.0
    best_step = 0
    best_va = best_cl = None
    t0 = time.perf_counter()
    rl = 0.0

    model.train()
    for step in range(1, a.total_steps + 1):
        batch_rows = [next(it) for _ in range(a.batch_size)]
        texts = [
            format_rt_context(
                r["u"], r["prev_pairs"], r["c_idx"],
                hist_mode=a.hist_mode,
                drop_asst=(a.hist_mode == "drop50" and rng_drop.random() < 0.5),
            )
            for r in batch_rows
        ]
        enc = tok(texts, truncation=True, max_length=384, padding=True, return_tensors="pt")
        ys = torch.tensor([r["label"] for r in batch_rows], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            sl, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            loss = F.cross_entropy(sl, ys)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        rl += float(loss.item())

        if step % a.eval_every == 0 or step == a.total_steps:
            avg_l = rl / a.eval_every
            rl = 0.0
            va, _ = evaluate_rows(model, va_rows, tok, device, a.hist_mode)
            cl, _ = evaluate_rows(model, cl24_rows, tok, device, a.hist_mode)
            model.train()
            el = time.perf_counter() - t0
            print(f"[{a.hist_mode}] step {step:4d}/{a.total_steps} loss={avg_l:.4f} | valid144={va['acc']:.2f}% (F1={va['macro_f1']:.2f}) | CLOSED-valid24={cl['acc']:.2f}% ({cl['hits']}/{cl['n']} T3={cl['top3_acc']:.2f}% F1={cl['macro_f1']:.2f}) ({el:.1f}s)", flush=True)
            if va["acc"] > best_acc:
                best_acc = va["acc"]
                best_step = step
                best_va = va
                best_cl = cl
                torch.save(model.state_dict(), a.out / "best_model.pt")

    sha = hashlib.sha256((a.out / "best_model.pt").read_bytes()).hexdigest()
    summary = {
        "hist_mode": a.hist_mode,
        "best_step": best_step,
        "best_model_sha256": sha,
        "valid144": best_va,
        "closed_loop_valid24": best_cl,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"=== DONE [{a.hist_mode}] best@{best_step} valid144={best_va['acc']:.2f}% CLOSED-valid24={best_cl['acc']:.2f}% sha={sha[:12]} ({summary['wall_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()

"""CPU-side lightweight bert-base-chinese 12-class strategy classifier for Step 4 fusion.

Matches train_classifier_v2.py preprocessing 100% (no gold prior strategies,
turn index + current customer utterance first, last 4 history messages capped to 80 chars).
Runs on CPU (~5-15ms/turn) so it consumes zero GPU VRAM alongside Qwen3-14B.
"""
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from .generation import CANONICAL_STRATEGIES

MASK_PII = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|\d{15,19})(?!\d)|[\w.+-]+@[\w.-]+")
DEFAULT_BERT_BASE = "/root/csconv-paper-metrics-20261206/models/bert-base-chinese"


def _norm_text(s):
    s = unicodedata.normalize("NFKC", s or "").strip()
    s = MASK_PII.sub("[NUM]", s)
    return re.sub(r"\s+", " ", s)


import os

def format_runtime_context(text, history, hist_mode=None):
    """Build exact train_classifier_rt-compatible context from runtime (text, history).

    hist_mode="cust_only": uses up to 3 prior customer turns (100% closed-loop invariant).
    hist_mode="drop50" / "full": uses last 2 (user, reply) turns (4 messages).
    """
    mode = (hist_mode or os.environ.get("FINSERVE_V8_BERT_HIST_MODE", "cust_only")).strip().lower()
    customer_turn_idx = len(history) + 1
    lines = [f"轮次:{min(customer_turn_idx, 20)}", f"客户:{_norm_text(text)}"]
    if history:
        if mode == "cust_only":
            h_strs = [f"客:{_norm_text((h.get('user') or '').strip())[:80]}" for h in history[-3:] if (h.get("user") or "").strip()]
        else:
            h_strs = []
            for h in history[-2:]:
                u = (h.get("user") or "").strip()
                a = (h.get("reply") or "").strip()
                if u:
                    h_strs.append(f"客:{_norm_text(u)[:80]}")
                if a:
                    h_strs.append(f"服:{_norm_text(a)[:80]}")
        if h_strs:
            lines.append("上文|" + " / ".join(h_strs))
    return " [SEP] ".join(lines)


class _DualHeadBert(nn.Module):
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


class BertStrategyClassifier:
    def __init__(self, ckpt_path, base_path=DEFAULT_BERT_BASE, device="cpu", max_len=384):
        self.ckpt_path = str(ckpt_path)
        self.device = torch.device(device)
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(base_path)
        self.model = _DualHeadBert(base_path).to(self.device)
        self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device, weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def score_12(self, text, history):
        """Return dict {canonical_strategy: raw_logit}."""
        ctx = format_runtime_context(text, history)
        enc = self.tokenizer(ctx, truncation=True, max_length=self.max_len, return_tensors="pt")
        sl, _ = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
        vals = sl[0].float().cpu().tolist()
        return {CANONICAL_STRATEGIES[i]: float(vals[i]) for i in range(12)}

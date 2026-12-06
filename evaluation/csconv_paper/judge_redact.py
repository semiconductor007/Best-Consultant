"""Local-only masking for dialogue packets supplied to the CSC reviewers."""
import json
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.public import redact

# A form of address is sometimes transcribed directly into the published text.
ADDRESS = re.compile(r"(?:请问(?:您|你)?是|请问|这里是|您是|你是|您好[，,、]?|你好[，,、]?|^|[，,。！!：:])([\u3400-\u9fff]{1,4}?)(?=先生|女士|小姐|老师)")


class LocalMasker:
    def __init__(self, model_path):
        expected = {
            "config.json": "fbcd62e5b97cf06ce28fb6eaf8f39d6e1e6c82ea9519e3df9c5adfb8571bff32",
            "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
            "model_quantized.onnx": "7f8e1a4dac9c65d880b41c8ebedda02f074536f5ab249bdae66cfe41ae709dee",
        }
        for name, expected_digest in expected.items():
            with (model_path / name).open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != expected_digest:
                    raise ValueError(f"Unexpected local masking model file {name}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model_path / "model_quantized.onnx"), options,
                                          providers=["CPUExecutionProvider"])
        self.labels = json.loads((model_path / "config.json").read_text())["id2label"]
        self.tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def names(self, texts):
        # Preserve full coverage even for an unexpectedly long response.
        chunks = sorted({text[i:i + 250] for text in texts for i in range(0, len(text), 220)})
        names = {m.group(1) for t in texts for m in ADDRESS.finditer(t)}
        for start in range(0, len(chunks), 24):
            batch = chunks[start:start + 24]
            encs = self.tokenizer.encode_batch(batch)
            inputs = {
                "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encs], dtype=np.int64),
            }
            logits = self.model.run(None, {i.name: inputs[i.name] for i in self.model.get_inputs()})[0]
            for text, enc, tags in zip(batch, encs, logits.argmax(-1)):
                left = right = None
                for tag, (a, b) in zip(tags, enc.offsets):
                    label = self.labels[str(tag)]
                    person = label.endswith("-PERSON") and b > a
                    if left is not None and (not person or label.startswith(("B-", "S-")) or a != right):
                        names.add(text[left:right])
                        left = None
                    if person:
                        if left is None:
                            left = a
                        right = b
                if left is not None:
                    names.add(text[left:right])
        # Isolated Chinese characters can be common words; use those only in
        # their explicit forms of address. Longer names are masked dialogue-wide.
        return sorted((n for n in names if n and n not in {"您好", "你好","客户","客服"}), key=lambda s: (-len(s), s))

    def mask(self, history, customers):
        aliases = {}
        raw_customers = [t["customer"] for t in history if t["customer"] is not None]
        for text in raw_customers:
            redact(text, aliases)
        if [redact(t, aliases) for t in raw_customers] != customers:
            raise ValueError("原客户轮脱敏后与送入 V4 的客户文本不一致")
        # Keep the alias numbering the server used before handling references or responses.
        for key in ("reference", "actual"):
            for turn in history:
                if turn[key] is not None:
                    redact(turn[key], aliases)
        safe = [{k: redact(v, aliases) if v is not None else None for k, v in row.items()} for row in history]
        names = self.names([value for row in safe for value in row.values() if value])
        if names:
            pattern = re.compile("|".join(re.escape(name) if len(name) > 1
                                          else re.escape(name) + r"(?=先生|女士|小姐|老师)" for name in names))
            for turn in safe:
                for key, value in turn.items():
                    if value:
                        turn[key] = pattern.sub("【姓名】", value)
        return safe

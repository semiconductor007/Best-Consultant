"""Transformers/PEFT adapter, imported only when a neural model is requested."""

import hashlib
import json
import threading
from pathlib import Path

from .protocol import ACTIONS, REPLY_PROMPT, ROUTER_PROMPT, route_messages


def prompt_ids(tokenizer, messages, budget):
    work = [dict(msg) for msg in messages]
    template = tokenizer.get_chat_template()
    options = {"enable_thinking": False} if "enable_thinking" in template else {}
    while True:
        ids = tokenizer.apply_chat_template(
            work, tokenize=True, add_generation_prompt=True, **options
        )
        if len(ids) <= budget:
            return list(ids)
        if (
            len(work) > 3
            and work[1]["role"] == "user"
            and work[2]["role"] == "assistant"
        ):
            del work[1:3]
            continue
        if work[0]["content"] == ROUTER_PROMPT:
            payload = json.loads(work[-1]["content"])
            if payload["最近对话"]:
                payload["最近对话"].pop(0)
                work[-1]["content"] = json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                )
                continue
        raise ValueError("当前完整用户轮超过模型输入预算")


def load_base(base, revision=None, four_bit=False, device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.startswith("cuda")
        else torch.float32
    )
    kw = {"torch_dtype": dtype, "revision": revision}
    if four_bit:
        if not device.startswith("cuda"):
            raise ValueError("4 位训练需要 CUDA")
        kw.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
            device_map={"": device},
        )
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if not four_bit:
        model.to(device)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, model


def weight_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def identity(model):
    config = model.config.to_dict()
    for key in (
        "_name_or_path",
        "transformers_version",
        "_commit_hash",
        "quantization_config",
        "torch_dtype",
        "use_cache",
    ):
        config.pop(key, None)
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()


class Neural:
    def __init__(
        self,
        base,
        adapter=None,
        revision=None,
        four_bit=False,
        device=None,
        max_length=2048,
        history_turns=None,
    ):
        from peft import PeftModel

        info = {}
        if adapter:
            root = Path(adapter)
            info = json.loads((root / "run.json").read_text(encoding="utf-8"))
            recorded = info.get("base_revision")
            if recorded and revision and recorded != revision:
                raise ValueError("指定的基础模型版本不匹配训练记录")
            revision = revision or recorded
        self.tokenizer, self.model = load_base(base, revision, four_bit, device)
        self.name = str(base).replace("\\", "/").split("/")[-1]
        trained_window = info.get("history_turns", 3)
        if adapter and history_turns is not None and history_turns != trained_window:
            raise ValueError("推理的历史窗口与适配器训练配置不同")
        self.history_turns = history_turns or trained_window
        self.metadata = {
            "model": self.name,
            "base_revision": getattr(self.model.config, "_commit_hash", None)
            or revision,
            "four_bit": four_bit,
            "non_thinking_switch": "enable_thinking"
            in self.tokenizer.get_chat_template(),
            "adapter_sha256": None,
            "history_turns": self.history_turns,
        }
        if adapter:
            digest = weight_hash(root / "adapter_model.safetensors")
            if (
                digest != info["adapter_sha256"]
                or identity(self.model) != info["base_config_fingerprint"]
            ):
                raise ValueError("适配器或基础模型与训练记录不吻合")
            recorded = info.get("base_revision")
            current = getattr(self.model.config, "_commit_hash", None) or revision
            if recorded and current and recorded != current:
                raise ValueError("基础模型版本与训练记录不一致")
            self.model = PeftModel.from_pretrained(self.model, str(root))
            self.metadata["adapter_sha256"] = digest
            self.name += f"+lora:{digest[:12]}"
        self.model.eval()
        self.max_length = max_length
        self.lock = threading.Lock()
        self.letters = {
            key: self.tokenizer.encode(key, add_special_tokens=False) for key in ACTIONS
        }
        if any(not v for v in self.letters.values()):
            raise ValueError("模型分词器缺少动作标签")

    def decide(self, history, pending, selected, text):
        import torch

        tok = self.tokenizer
        ids = prompt_ids(
            tok,
            route_messages(history, pending, selected, text, self.history_turns),
            self.max_length - 8,
        )
        with self.lock, torch.inference_mode():
            dev = self.model.device
            if all(len(v) == 1 for v in self.letters.values()):
                inp = torch.tensor([ids], device=dev)
                logits = self.model(input_ids=inp, use_cache=False).logits[0, -1]
                return max(
                    self.letters, key=lambda k: float(logits[self.letters[k][0]].item())
                )
            scores = {}
            for k, tail in self.letters.items():
                seq = torch.tensor([ids + tail], device=dev)
                logits = (
                    self.model(input_ids=seq, use_cache=False)
                    .logits[0, len(ids) - 1 : -1]
                    .float()
                    .log_softmax(-1)
                )
                scores[k] = float(
                    logits.gather(1, seq[0, len(ids) :, None]).mean().item()
                )
            return max(scores, key=scores.get)

    def explain(self, text, evidence):
        import torch

        # Generate from the selected policy; the caller validates every returned sentence.
        messages = [
            {"role": "system", "content": REPLY_PROMPT},
            {
                "role": "user",
                "content": f"客户问：{text}\n请直接选用资料中能够回答问题的完整句子。\n资料：{evidence}",
            },
        ]
        ids = prompt_ids(self.tokenizer, messages, self.max_length - 80)
        with self.lock, torch.inference_mode():
            inp = torch.tensor([ids], device=self.model.device)
            result = self.model.generate(
                inp,
                attention_mask=torch.ones_like(inp),
                do_sample=False,
                max_new_tokens=72,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(
            result[0, len(ids) :], skip_special_tokens=True
        ).strip()

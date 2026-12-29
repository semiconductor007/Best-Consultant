"""Transformers/PEFT adapter, imported only when a neural model is requested."""

import hashlib
import inspect
import json
import os
import threading
from pathlib import Path

from .handoff_review import HandoffReview, review_messages, vote_from_scores
from .policy_intent import (
    CREDENTIAL, HYPOTHESIS, LOCAL_MARKER, OTHER_BUSINESS, case_operation, consultation_topic,
    record_request, semantic_candidate,
)
from .protocol import ACTIONS, POLICY_CHOICES, REPLY_PROMPT, ROUTER_PROMPT, policy_messages, route_messages
from .scope import EXTERNAL_SERVICE, SCOPE_CODES, scope_messages
from .submit_review import SubmitReview, review_messages as submit_messages, review_context as submit_context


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
        if len(work) > 2:
            del work[1]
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
        gen_mode=None,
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
        self.last_logit_args = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in inspect.signature(self.model.forward).parameters else {}
        )
        self.name = str(base).replace("\\", "/").split("/")[-1]
        trained_window = info.get("history_turns", 3)
        if adapter and history_turns is not None and history_turns != trained_window:
            raise ValueError("推理的历史窗口与适配器训练配置不同")
        self.history_turns = history_turns or trained_window
        self.gen_mode = gen_mode or os.environ.get("FINSERVE_GEN_MODE", "off")
        if self.gen_mode not in {"off", "advisory", "strategy"}:
            raise ValueError(f"不支持的生成模式: {self.gen_mode}")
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
        if self.gen_mode != "off":
            self.metadata["gen_mode"] = self.gen_mode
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
        last = history[-1] if history else {}
        local_context = last.get("event") != "scope_guidance" or LOCAL_MARKER.search(text)
        # Mentioning a card number as a credential is different from asking for a banking service.
        external = EXTERNAL_SERVICE.search(CREDENTIAL.sub("", text)) or OTHER_BUSINESS.search(text)
        if local_context and not external:
            case = case_operation(text)
            if case:
                return case
            topic = consultation_topic(text, history)
            if topic:
                return "B"
            if not record_request(text) and semantic_candidate(text, history):
                choice = self.classify(policy_messages(text, history))
                if choice in POLICY_CHOICES:
                    return "policy_" + POLICY_CHOICES[choice]
                if HYPOTHESIS.search(text):
                    # Abstention on a hypothetical local inquiry still cannot authorize an operation.
                    return "B"

        scope = scope_messages(history, pending, selected, text)
        if scope is not None:
            label = self.classify(scope)
            if label == "B":
                return "G"
            if label in SCOPE_CODES:
                return "scope_" + SCOPE_CODES[label]

        if not EXTERNAL_SERVICE.search(text):
            record_action = record_request(text)
            if record_action:
                return record_action
            if consultation_topic(text, history):
                return "B"
        return self.classify(route_messages(history, pending, selected, text, self.history_turns))

    def review_handoff(self, text, state, route):
        history = state["history"]
        primary = vote_from_scores(self.label_scores(review_messages(text, history)), "ABCD")
        cross = None
        if route != "G" and primary.agrees("B"):
            cross = vote_from_scores(self.label_scores(review_messages(text, history, cross=True)), "AB")
        return HandoffReview(text, state["revision"], route, primary, cross)

    def review_submit(self, text, state):
        intent = vote_from_scores(self.label_scores(submit_messages(text, state)), "ABCD")
        execution = None
        if intent.agrees("B"):
            execution = vote_from_scores(self.label_scores(submit_messages(text, state, cross=True)), "AB")
        stage, target = submit_context(text, state)
        return SubmitReview(text, state["revision"], target, stage, intent, execution)

    def classify(self, messages):
        scores = self.label_scores(messages)
        return max(scores, key=scores.get)

    def label_scores(self, messages):
        import torch

        ids = prompt_ids(self.tokenizer, messages, self.max_length - 8)
        with self.lock, torch.inference_mode():
            dev = self.model.device
            if all(len(v) == 1 for v in self.letters.values()):
                inp = torch.tensor([ids], device=dev)
                logits = self.model(input_ids=inp, use_cache=False, **self.last_logit_args).logits[0, -1]
                return {key: float(logits[tokens[0]].item()) for key, tokens in self.letters.items()}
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
            return scores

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

    def score_strategy_12(self, messages, strategies):
        """Return exact conditional log-probs for all 12 canonical strategies in 2 fast forward passes.

        Tokenizes full "[策略] {label}\n" for every strategy first, finds the exact longest common
        token prefix (cp=7 on Qwen3), and scores each strategy at the exact distinguishing token(s):
        - unique first tail token (strategies 2..9): lp0[tail[0]]
        - shared first tail token (strategies 1, 10, 11, 12 sharing token "1"): lp0[tail[0]] + lp1[tail[1]]
          (note: tail[1] for 策略1 is the exact BPE-merged token 76952, NOT bare space 220!).
        """
        import torch
        import torch.nn.functional as F
        from collections import Counter

        ids = prompt_ids(self.tokenizer, messages, self.max_length - 32)
        fulls = [self.tokenizer.encode(f"[策略] {label}\n", add_special_tokens=False) for label in strategies]
        cp = 0
        while fulls and all(cp < len(f) and f[cp] == fulls[0][cp] for f in fulls):
            cp += 1
        tails = [f[cp:] for f in fulls]
        base_ids = ids + fulls[0][:cp]
        first_cnt = Counter(t[0] for t in tails if t)
        scores = {}
        with self.lock, torch.inference_mode():
            dev = self.model.device
            inp0 = torch.tensor([base_ids], device=dev)
            out0 = self.model(input_ids=inp0, use_cache=True)
            lp0 = F.log_softmax(out0.logits[0, -1].float(), dim=-1)
            pkv = out0.past_key_values
            # Only run 1-token cached continuation for shared first tokens (just token "1" on Qwen3!)
            lp1_map = {}
            for tok0, cnt in first_cnt.items():
                if cnt > 1:
                    if hasattr(pkv, "crop"):
                        pkv.crop(len(base_ids))
                        out1 = self.model(input_ids=torch.tensor([[tok0]], device=dev), past_key_values=pkv, use_cache=True)
                    else:
                        out1 = self.model(input_ids=torch.tensor([base_ids + [tok0]], device=dev), use_cache=False)
                    lp1_map[tok0] = F.log_softmax(out1.logits[0, -1].float(), dim=-1)
            for label, tail in zip(strategies, tails):
                if not tail:
                    scores[label] = -1e9
                elif first_cnt[tail[0]] == 1 or len(tail) == 1:
                    scores[label] = float(lp0[tail[0]].item())
                else:
                    scores[label] = float(lp0[tail[0]].item() + lp1_map[tail[0]][tail[1]].item())
        return scores

    def generate_reply(self, messages, max_new_tokens=160, prefix=""):
        import torch

        pref_ids = self.tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
        budget = max(256, self.max_length - max_new_tokens - len(pref_ids) - 16)
        ids = prompt_ids(self.tokenizer, messages, budget) + pref_ids
        with self.lock, torch.inference_mode():
            inp = torch.tensor([ids], device=self.model.device)
            result = self.model.generate(
                inp,
                attention_mask=torch.ones_like(inp),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.08,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        decoded = self.tokenizer.decode(
            result[0, len(ids) :], skip_special_tokens=True
        ).strip()
        return (prefix + decoded) if prefix else decoded

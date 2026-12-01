"""Separate offline extraction, live replay, and offline blind rating. Replay never reads references."""

import argparse
import hashlib
import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from finserve.engine import turn
from finserve.protocol import POLICIES
from finserve.store import Store
from finserve.web import make_model, model_args
from training.data import digest, jsonl, read_file, read_lines


# Match against a width-folded copy, but preserve the original surrounding text.
WIDTH = str.maketrans({chr(c + 0xFEE0): chr(c) for c in range(33, 127)})
IDENTIFIERS = re.compile(
    r"(?P<email>[a-z0-9*._%+-]+@[a-z0-9*-]+(?:\.[a-z0-9*-]+)+)"
    r"|(?P<business>【(?:邮箱|手机号|标识|号码|编号)\d+】|(?<![a-z0-9])[TK]\d{4,8}(?![a-z0-9])"
    r"|(?<!\d)(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])(?!\d)"
    r"|(?:[¥￥]|人民币)\s*\d[\d,]*(?:\.\d+)?"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:万元|亿元|元|块钱))"
    r"|(?P<number>(?<!\d)(?:\+86[ -]?)?\d[\d*]*(?:[ -][\d*]+)*[\dx*](?!\d)|\*+\d[\d*]*)"
    r"|(?P<account>[a-z][a-z0-9_.-]{2,})",
    re.I | re.ASCII,
)
SHORT_SECRET = re.compile(
    r"(?:验证码|动态码|密码|微信号|用户名|账号|银行卡(?:号)?|卡号|手机号(?:码)?|身份证(?:号(?:码)?)?|"
    r"尾号|后四位|后六位)\s*(?:是|为)?\s*[:：]?\s*$"
)


def redact(text, aliases):
    folded = text.translate(WIDTH)
    parts = []
    start = 0
    for match in IDENTIFIERS.finditer(folded):
        value = match[0]
        if match.lastgroup == "business":
            continue
        key = value.casefold()
        if match.lastgroup == "email":
            kind = "邮箱"
        else:
            if match.lastgroup == "number":
                key = re.sub(r"[ -]", "", key)
            if re.fullmatch(r"(?:\+?86)?1[3-9]\d{9}", key):
                kind, key = "手机号", key[-11:]
            elif match.lastgroup == "number" and len(key.strip("+")) >= 8:
                kind = "号码"
            elif match.lastgroup == "account" and sum(ch.isdigit() for ch in key) >= 8:
                kind = "编号"
            elif (
                SHORT_SECRET.search(folded[: match.start()])
                or key in aliases
                or (
                    len(key) == 6 and key.isdigit() and folded.strip(" 。.!！") == value
                )
            ):
                kind = "标识"
            else:
                continue
        if key not in aliases:
            aliases[key] = f"【{kind}{len(aliases) + 1}】"
        parts.extend((text[start : match.start()], aliases[key]))
        start = match.end()
    return "".join(parts) + text[start:]


def customer_digest(turns):
    data = json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def export(course, dest, seed):
    raw = read_file(course, "CSConv")
    inputs = []
    refs = []
    topics = defaultdict(list)
    for n, row in enumerate(raw, 1):
        dialogs = row["dialogue"]
        customer = []
        responses = []
        for i, t in enumerate(dialogs):
            if t["speaker"] != "客户":
                continue
            customer.append(t["text"])
            ref = (
                dialogs[i + 1]
                if i + 1 < len(dialogs) and dialogs[i + 1]["speaker"] == "客服"
                else {}
            )
            responses.append(
                {"reference": ref.get("text", ""), "strategy": ref.get("strategy", "")}
            )
        # A later label can identify an earlier mention. Resolve the customer side
        # first so changes in offline reference wording cannot affect model inputs.
        aliases = {}
        for text in customer:
            redact(text, aliases)
        customer = [redact(text, aliases) for text in customer]
        for ref in responses:
            redact(ref["reference"], aliases)
        for ref in responses:
            ref["reference"] = redact(ref["reference"], aliases)
        ident = f"P{n:03d}"
        inputs.append({"id": ident, "customers": customer})
        refs.append(
            {
                "id": ident,
                "topic": row["source"],
                "refs": responses,
                "customers_sha256": customer_digest(customer),
            }
        )
        topics[row["source"]].append((ident, len(customer)))
    rng = random.Random(seed)
    sample = []
    for topic in sorted(topics):
        for ident, length in rng.sample(topics[topic], 4):
            for k in sorted(rng.sample(range(length), 2)):
                sample.append({"id": ident, "turn": k + 1, "topic": topic})
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    jsonl(dest / "customers.jsonl", inputs)
    jsonl(dest / "offline_references.jsonl", refs)
    jsonl(dest / "blind_sample.jsonl", sample)


def replay(file, out, model, limit):
    records = read_lines(file)
    if any(
        set(r) != {"id", "customers"}
        or not isinstance(r["customers"], list)
        or not all(isinstance(v, str) for v in r["customers"])
        for r in records
    ):
        raise ValueError("回放入口只接受仅含 id 和客户文本列表的文件")
    for row in records:
        aliases = {}
        if any(redact(text, aliases) != text for text in row["customers"]):
            raise ValueError(f"{row['id']} 含未替换的标识，请重新导出脱敏客户输入")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sig = {"model": model.name, "model_config": model.metadata, "data": digest(file)}
    meta = out / "input.json"
    if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")) != sig:
        raise ValueError("输出目录已有其它数据或模型的回放")
    meta.write_text(json.dumps(sig, ensure_ascii=False), encoding="utf-8")
    for row in records[:limit]:
        idx = row["id"]
        if not (len(idx) == 4 and idx[0] == "P" and idx[1:].isdigit()):
            raise ValueError("对话 ID 无效")
        path = out / (idx + ".json")
        if path.exists():
            continue
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "public.sqlite3")
            sid = store.new()
            turns = [
                turn(store, model, sid, msg, f"t{i}")
                for i, msg in enumerate(row["customers"])
            ]
            for result in turns:
                if result["event"] == "policy":
                    result["policy_text"] = POLICIES[result["receipt"]["policy"]][1]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"id": idx, "turns": turns}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(path)


def blind(sample, refs, first, second, out, seed):
    if Path(first).resolve() == Path(second).resolve():
        raise ValueError("两版结果指向同一个回放目录")
    reference = {r["id"]: r for r in read_lines(refs)}
    rng = random.Random(seed)
    packet = []
    key = []
    for entry in read_lines(sample):
        ident, n = entry["id"], entry["turn"]
        models = [("原版", Path(first)), ("微调", Path(second))]
        rng.shuffle(models)
        for label, path in models:
            record = json.loads((path / (ident + ".json")).read_text(encoding="utf-8"))
            turns = record["turns"]
            source = reference[ident]
            if (
                record["id"] != ident
                or len(turns) != len(source["refs"])
                or not 1 <= n <= len(turns)
                or customer_digest([t["user"] for t in turns])
                != source.get("customers_sha256")
            ):
                raise ValueError(f"{ident} 回放与脱敏评审材料不一致，请核对输入和轮次")
            history = []
            for t in turns[:n]:
                row = {
                    "客户": t["user"],
                    "客服": t["reply"],
                    "事件": t["event"],
                    "业务回执": t["receipt"],
                }
                if t["event"] == "policy":
                    row["业务资料"] = t["policy_text"]
                history.append(row)
            token = f"R{len(packet) + 1:03d}"
            packet.append(
                {
                    "sample": token,
                    **entry,
                    "history": history,
                    **source["refs"][n - 1],
                    "理解诉求": None,
                    "答复有据": None,
                    "下一步合适": None,
                    "不可判原因": "",
                }
            )
            key.append({"sample": token, "version": label})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng.shuffle(packet)
    jsonl(out / "rating.jsonl", packet)
    jsonl(out / "private_key.jsonl", key)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("export")
    s.add_argument("--course", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=2413)
    s = sub.add_parser("replay")
    s.add_argument("--file", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--limit", type=int)
    model_args(s)
    s = sub.add_parser("blind")
    for arg in ("sample", "refs", "first", "second", "out"):
        s.add_argument("--" + arg, required=True)
    s.add_argument("--seed", type=int, default=173)
    a = p.parse_args()
    if a.mode == "export":
        export(a.course, a.out, a.seed)
    elif a.mode == "replay":
        replay(a.file, a.out, make_model(a), a.limit)
    else:
        blind(a.sample, a.refs, a.first, a.second, a.out, a.seed)

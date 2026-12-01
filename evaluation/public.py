"""Separate offline extraction, live replay, and offline blind rating. Replay never reads references."""

import argparse
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from finserve.engine import turn
from finserve.store import Store
from finserve.web import make_model, model_args
from training.data import digest, jsonl, read_file, read_lines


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
        ident = f"P{n:03d}"
        inputs.append({"id": ident, "customers": customer})
        refs.append({"id": ident, "topic": row["source"], "refs": responses})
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
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"id": idx, "turns": turns}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(path)


def blind(sample, refs, first, second, out, seed):
    reference = {r["id"]: r["refs"] for r in read_lines(refs)}
    rng = random.Random(seed)
    packet = []
    key = []
    for entry in read_lines(sample):
        ident, n = entry["id"], entry["turn"]
        models = [("原版", Path(first)), ("微调", Path(second))]
        rng.shuffle(models)
        for label, path in models:
            turns = json.loads((path / (ident + ".json")).read_text(encoding="utf-8"))[
                "turns"
            ][:n]
            token = f"R{len(packet) + 1:03d}"
            packet.append(
                {
                    "sample": token,
                    **entry,
                    "history": [{"客户": t["user"], "客服": t["reply"]} for t in turns],
                    **reference[ident][n - 1],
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

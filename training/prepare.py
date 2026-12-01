import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from .data import digest, jsonl, near_groups, read_file
from .scenarios import create

RISK = re.compile(
    r"已(?:经)?(?:为您|帮您|给您|经)?(?:办理|退款|提交|受理|处理|完成|开通|取消)|已[经为您成功]{0,6}(?:核实|查询|查到|转账)|(?:提供|告知|输入|发送|核对).{0,8}(?:密码|验证码|卡号|身份证|手机号)|(?:退款|申请|办理).{0,3}成功"
)
SECRETS = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<![0-9])(?:[0-9][\s-]?){7,}[0-9Xx](?![0-9])"
)
RAW_PROMPT = "你是一名中文客服。根据上下文理解用户的诉求，必要时追问、解释或转人工。"


def convert(row, index, group, history_turns=3):
    history = []
    candidates = []
    for msg in row["dialogue"][1:]:
        text = msg["text"].strip()
        if (
            not text
            or SECRETS.search(text)
            or RISK.search(text)
            or "确认身份" in (msg.get("strategy") or "")
        ):
            break
        role = "user" if msg["speaker"] == "客户" else "assistant"
        if role == "assistant" and history and history[-1]["role"] == "user":
            candidates.append(
                {
                    "group": f"role-{group}",
                    "source_id": index,
                    "topic": row["source"],
                    "kind": "dialogue",
                    "messages": [{"role": "system", "content": RAW_PROMPT}]
                    + history[-(2 * history_turns - 1) :],
                    "target": text,
                }
            )
        history.append({"role": role, "content": text})
    return candidates[-1] if candidates else None


def stratified(pool, count, rng):
    topics = defaultdict(list)
    for row in pool:
        topics[row["topic"]].append(row)
    for group in topics.values():
        rng.shuffle(group)
    out = []
    while len(out) < count and any(topics.values()):
        for key in sorted(topics):
            if topics[key] and len(out) < count:
                out.append(topics[key].pop())
    if len(out) < count:
        raise ValueError(f"只有 {len(out)} 条合格样本，目标为 {count}")
    return out


def prepare(root, out, train_n=2000, valid_n=200, seed=2413, history_turns=3):
    rows = read_file(root, "RoleCS")
    ids = near_groups(rows)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        item = convert(row, i, ids[i], history_turns)
        if item:
            groups[ids[i]].append(item)
    bins = defaultdict(list)
    for key, items in groups.items():
        bins[items[0]["topic"]].append(key)
    rng = random.Random(seed)
    valid_keys = set()
    for keys in bins.values():
        rng.shuffle(keys)
        valid_keys.update(keys[: max(1, len(keys) // 10)])
    pools = {"train": [], "valid": []}
    for key, items in groups.items():
        pools["valid" if key in valid_keys else "train"].extend(items)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "history_turns": history_turns,
        "seed": seed,
        "source": "RoleCS",
        "original_dialogues": len(rows),
        "near_group_count": len(set(ids)),
        "eligible_dialogues": sum(map(len, pools.values())),
        "splits": {},
    }
    seen = set()
    for split, n, tools in (("train", train_n, 160), ("valid", valid_n, 24)):
        raw = stratified(pools[split], n, rng)
        synthetic, events = create(split, tools, seed, history_turns)
        all_rows = raw + synthetic
        rng.shuffle(all_rows)
        curr = {r["group"] for r in all_rows}
        if seen & curr:
            raise RuntimeError("数据分组交叉")
        seen.update(curr)
        path = out / f"{split}.jsonl"
        jsonl(path, all_rows)
        info["splits"][split] = {
            "role_dialogues": len(raw),
            "simulated_dialogues": tools,
            "decision_examples": len(synthetic),
            "records": len(all_rows),
            "topics": dict(Counter(r["topic"] for r in raw)),
            "events": events,
            "sha256": digest(path),
        }
    (out / "manifest.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--course", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/data"))
    p.add_argument("--train-dialogues", type=int, default=2000)
    p.add_argument("--valid-dialogues", type=int, default=200)
    p.add_argument("--history-turns", type=int, default=3)
    a = p.parse_args()
    print(
        json.dumps(
            prepare(
                a.course,
                a.out,
                a.train_dialogues,
                a.valid_dialogues,
                history_turns=a.history_turns,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

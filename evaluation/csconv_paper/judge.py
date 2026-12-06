"""Prepare anonymised whole-dialogue packets and aggregate independent CSC ratings."""
import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean


SOURCE_SHA = "6f99edead55084986eb8bc7da31f6be0e7a0a8fa82cadb4c7209567fb215a8c9"
DIMENSIONS = ("accuracy", "helpfulness", "understanding", "coherence", "informativeness", "empathy", "overall")
SEED = 20261206


def encoded(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def jsonl(rows):
    return b"".join(encoded(row) + b"\n" for row in rows)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        staged.write(content)
        staged.flush()
        os.fsync(staged.fileno())
    try:
        os.link(staged.name, path)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"不同的文件已存在，请选择新路径 {path}") from None
    finally:
        Path(staged.name).unlink()


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for n, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("对象类型错误")
            except ValueError as exc:
                raise ValueError(f"{path} 第 {n} 行损坏") from exc
            yield row


def corpus(path):
    raw = path.read_bytes()
    if digest(raw) != SOURCE_SHA:
        raise ValueError("CSConv 公开完整题本指纹不匹配")
    return json.loads(raw)


def draw(count, seed):
    if not 0 <= count <= 1855:
        raise ValueError("样本量应为 0 至 1855；0 代表全量")
    return random.Random(seed).sample(range(1855), count or 1855)


def read_predictions(path, dialogues, mode):
    result = {}
    for row in read_jsonl(path):
        di, ti = row["dialog_index"], row["turn_index"]
        if type(di) is not int or type(ti) is not int or not 0 <= di < len(dialogues):
            raise ValueError(f"非法对话或轮次索引 {(di, ti)}")
        turns = dialogues[di]["dialogue"]
        if not 0 <= ti < len(turns) or turns[ti]["speaker"] != "客服":
            raise ValueError(f"预测指向非客服轮 {(di, ti)}")
        if mode == "rolling" and (ti == 0 or turns[ti - 1]["speaker"] != "客户"):
            raise ValueError(f"滚动服务没有该客户触发轮 {(di, ti)}")
        reply = row["response"]
        if (di, ti) in result or not isinstance(reply, str):
            raise ValueError(f"重复索引或答复类型错误 {(di, ti)}")
        # A genuinely empty generated response is still an observed failure to answer.
        result[di, ti] = reply
    return result


def dialogue_history(di, turns, predictions, mode):
    history = []
    unattached_customer = None
    counts = Counter()
    for ti, turn in enumerate(turns):
        speaker, text = turn["speaker"], turn["text"]
        if speaker == "客户":
            if unattached_customer is not None:
                raise ValueError(f"非交替数据 {(di, ti)}")
            unattached_customer = text
            continue
        if speaker != "客服" or (ti and unattached_customer is None):
            raise ValueError(f"未知发言人或非交替数据 {(di, ti)}")
        if mode == "rolling" and ti == 0:
            actual = None
            counts["reference_only_openings"] += 1
        else:
            if (di, ti) not in predictions:
                raise ValueError(f"所选对话缺少真实答复 {(di, ti)}")
            actual = predictions[di, ti]
            counts["scored_supporter_turns"] += 1
            counts["empty_actual_responses"] += (actual == "")
        history.append(dict(customer=unattached_customer, reference=text, actual=actual))
        unattached_customer = None
    if unattached_customer is not None:
        history.append(dict(customer=unattached_customer, reference=None, actual=None))
        counts["trailing_customer_without_reference"] += 1
    return history, counts


def prepare(args):
    from judge_redact import LocalMasker
    dialogues = corpus(args.source)
    customers = {row["id"]: row["customers"] for row in read_jsonl(args.customers)}
    masker = LocalMasker(args.ner)
    indices = draw(args.count, args.seed)
    predictions = read_predictions(args.predictions, dialogues, args.mode)
    rows, mapping, totals = [], [], Counter()
    for di in indices:
        history, counts = dialogue_history(di, dialogues[di]["dialogue"], predictions, args.mode)
        totals.update(counts)
        history = masker.mask(history, customers[f"P{di + 1:03d}"])
        blind_id = "d-" + digest(encoded([args.seed, di, history]))[:18]
        rows.append(dict(id=blind_id, history=history))
        mapping.append(dict(id=blind_id, dialog_index=di))
    packets = jsonl(rows)
    manifest = dict(mode=args.mode, source_sha256=SOURCE_SHA, predictions_sha256=digest(args.predictions.read_bytes()),
                    seed=args.seed, dialogues=len(rows), blind_sha256=digest(packets), counts=dict(totals),
                    selected_dialogues=mapping)
    write_once(args.out / "private-manifest.json", encoded(manifest) + b"\n")
    write_once(args.out / "blind.jsonl", packets)
    print(f"{len(rows)} 段，{totals['scored_supporter_turns']} 个可评客服轮；盲包 {digest(packets)}")


def fleiss(raters, metric, ids):
    """Nominal Fleiss kappa for aligned 1-to-5 human ratings."""
    k = len(raters)
    counts = [Counter(rater[i][metric] for rater in raters) for i in ids]
    observed = fmean(sum(n * (n - 1) for n in row.values()) / (k * (k - 1)) for row in counts)
    total = Counter()
    for row in counts:
        total.update(row)
    expected = sum((n / (k * len(counts))) ** 2 for n in total.values())
    return None if expected == 1 else (observed - expected) / (1 - expected)


def summarize(args):
    rows = list(read_jsonl(args.blind))
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("盲包为空或 ID 重复")
    bounds = (1, 5) if args.kind == "human" else (0, 100)
    summaries, raters, paths = {}, [], set()
    for label, filename in args.rater:
        path = Path(filename)
        if not label or label in summaries or path.resolve() in paths:
            raise ValueError("每位评审须有独立的标识和评分文件")
        paths.add(path.resolve())
        scores = {}
        for row in read_jsonl(path):
            ident = row["id"]
            if ident in scores or set(row) != {"id", *DIMENSIONS}:
                raise ValueError(f"{path} 的 {ident} 字段缺失、多余或重复")
            if any(type(row[k]) is not int or not bounds[0] <= row[k] <= bounds[1] for k in DIMENSIONS):
                raise ValueError(f"{ident} 超出整数尺度 {bounds}")
            scores[ident] = row
        if set(scores) != set(ids):
            raise ValueError(f"{label} 评分未与盲包逐段对应")
        raters.append(scores)
        summaries[label] = dict(dialogues=len(ids), sha256=digest(path.read_bytes()),
                                means={k: fmean(row[k] for row in scores.values()) for k in DIMENSIONS})
    summary = dict(rater_type=args.kind, scale=list(bounds), dialogues=len(ids),
                   blind_sha256=digest(args.blind.read_bytes()), raters=summaries)
    if args.kind == "human" and len(raters) >= 2:
        summary["nominal_fleiss_kappa_by_dimension"] = {k: fleiss(raters, k, ids) for k in DIMENSIONS}
    write_once(args.out, json.dumps(summary, ensure_ascii=False, indent=2).encode() + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    sample = subs.add_parser("draw")
    sample.add_argument("--count", type=int, default=100)
    sample.add_argument("--seed", type=int, default=SEED)
    packet = subs.add_parser("prepare")
    packet.add_argument("--source", type=Path, required=True)
    packet.add_argument("--predictions", type=Path, required=True)
    packet.add_argument("--customers", type=Path, required=True)
    packet.add_argument("--ner", type=Path, required=True)
    packet.add_argument("--mode", choices=["rolling", "all-supporter"], required=True)
    packet.add_argument("--count", type=int, default=0)
    packet.add_argument("--seed", type=int, default=SEED)
    packet.add_argument("--out", type=Path, required=True)
    summary = subs.add_parser("summarize")
    summary.add_argument("--blind", type=Path, required=True)
    summary.add_argument("--rater", action="append", nargs=2, metavar=("NAME", "RATINGS_JSONL"), required=True)
    summary.add_argument("--kind", choices=["named-llm", "subagent", "human"], required=True)
    summary.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "draw":
            print(json.dumps(draw(args.count, args.seed)))
        elif args.command == "prepare":
            prepare(args)
        else:
            summarize(args)
    except (KeyError, ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

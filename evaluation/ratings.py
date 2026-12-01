"""Summarize two completed CSConv blind rating sheets after independent review."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from training.data import read_lines


METRICS = ("理解诉求", "答复有据", "下一步合适")
REASON = "不可判原因"
SCORES = {*METRICS, REASON}
VERSIONS = ("原版", "微调")
MATERIAL = {"sample", "id", "turn", "topic", "history", "reference", "strategy"}


def load_samples(path):
    samples = {}
    for n, row in enumerate(read_lines(path), 1):
        token = row.get("sample") if isinstance(row, dict) else None
        if not isinstance(token, str) or not token.strip() or token in samples:
            raise ValueError(f"{path} 第 {n} 条记录的 sample 缺失或重复")
        samples[token] = row
    if not samples:
        raise ValueError(f"{path} 没有样本")
    return samples


def material(row):
    values = {k: v for k, v in row.items() if k not in SCORES}
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


def check_scores(row, path):
    token = row["sample"]
    if not SCORES <= row.keys():
        raise ValueError(f"{path} 的 {token} 缺少评分栏")
    for metric in METRICS:
        score = row[metric]
        if score is not None and (type(score) is not int or score not in (0, 1)):
            raise ValueError(f"{path} 的 {token}「{metric}」须填整数 0、1 或 null")
    reason = row[REASON]
    if not isinstance(reason, str) or bool(reason.strip()) != any(row[m] is None for m in METRICS):
        raise ValueError(f"{path} 的 {token} 有空项时须写不可判原因，三项均可判时原因应留空")


def pair_turns(records, key):
    pairs = defaultdict(dict)
    for token, row in records.items():
        version = key[token].get("version")
        if version not in VERSIONS or not MATERIAL <= row.keys():
            raise ValueError(f"{token} 的版本或评审材料字段无效")
        ident, turn = row["id"], row["turn"]
        if not isinstance(ident, str) or not ident or type(turn) is not int or turn < 1:
            raise ValueError(f"{token} 的对话 ID 或轮次无效")
        if not all(isinstance(row[k], str) for k in ("topic", "reference")):
            raise ValueError(f"{token} 的话题或参考答复无效")
        history = row["history"]
        if (not isinstance(history, list) or len(history) != turn
                or any(not isinstance(t, dict) or not isinstance(t.get("客户"), str) for t in history)):
            raise ValueError(f"{token} 的客户历史与轮次不一致")
        pair = pairs[ident, turn]
        if version in pair:
            raise ValueError(f"{ident} 第 {turn} 轮重复出现{version}")
        pair[version] = token
    for (ident, turn), pair in pairs.items():
        if pair.keys() != set(VERSIONS):
            raise ValueError(f"{ident} 第 {turn} 轮缺少对应版本")
        base, fit = (records[pair[v]] for v in VERSIONS)
        if (any(base[k] != fit[k] for k in ("topic", "reference", "strategy")) or
                [t["客户"] for t in base["history"]] != [t["客户"] for t in fit["history"]]):
            raise ValueError(f"{ident} 第 {turn} 轮两版的客户历史、话题或参考材料不一致")
    return pairs


def score_counts(rows):
    return {m: {"ones": sum(r[m] == 1 for r in rows), "scored": sum(r[m] is not None for r in rows)}
            for m in METRICS}


def summarize_rater(records, pairs):
    complete_pairs = [pair for pair in pairs.values()
                      if all(records[token][m] is not None for token in pair.values() for m in METRICS)]
    versions = {}
    for version in VERSIONS:
        rows = [records[pair[version]] for pair in pairs.values()]
        reasons = Counter(row[REASON].strip() for row in rows if row[REASON].strip())
        versions[version] = {
            "total_rounds": len(rows),
            "fully_scored_rounds": sum(not row[REASON].strip() for row in rows),
            "missing_reference_rounds": sum(not row["reference"].strip() for row in rows),
            "context_mismatch_rounds": sum(count for reason, count in reasons.items() if "上下文失配" in reason),
            "unscorable_reasons": dict(reasons),
            "metrics": score_counts(rows),
            "paired_complete_metrics": score_counts([records[pair[version]] for pair in complete_pairs]),
        }
    comparisons = {}
    for metric in METRICS:
        changes = [records[p["微调"]][metric] - records[p["原版"]][metric] for p in complete_pairs]
        comparisons[metric] = {"improved": changes.count(1), "unchanged": changes.count(0),
                               "regressed": changes.count(-1)}
    return {"paired_complete_rounds": len(complete_pairs), "paired_changes": comparisons, "versions": versions}


def summarize(first, second, key_path, packet=None):
    if Path(first).samefile(second):
        raise ValueError("请分别提供两位评分人的独立文件")
    a, b, key = (load_samples(path) for path in (first, second, key_path))
    source = load_samples(packet) if packet is not None else a
    if not (a.keys() == b.keys() == key.keys() == source.keys()):
        raise ValueError("两份评分表、解盲键和原始材料的 sample 集合不一致")
    disagreements = []
    for token in sorted(a):
        row = source[token]
        original = material(row)
        for path, rated in ((first, a[token]), (second, b[token])):
            if material(rated) != original:
                raise ValueError(f"{path} 的 {token} 修改了评分栏以外的材料")
            check_scores(rated, path)
        diff = {field: {"rater_1": a[token][field], "rater_2": b[token][field]}
                for field in (*METRICS, REASON) if a[token][field] != b[token][field]}
        if diff:
            disagreements.append({"sample": token, "fields": diff})
    pairs = pair_turns(source, key)
    return {
        "rounds": len(pairs), "samples": len(a),
        "rater_1": summarize_rater(a, pairs), "rater_2": summarize_rater(b, pairs),
        "disagreements": disagreements,
    }


def main():
    parser = argparse.ArgumentParser(description="汇总两份独立盲评；两版该轮六项均有分数时计入配对结果。")
    parser.add_argument("first", help="第一位评分人的 JSONL")
    parser.add_argument("second", help="第二位评分人的 JSONL")
    parser.add_argument("key", help="blind 导出的 private_key.jsonl")
    parser.add_argument("--packet", help="blind 导出的原始 rating.jsonl，用于核验两份表的原文")
    parser.add_argument("--out", type=Path, help="写入 UTF-8 JSON 文件；省略时在终端显示")
    args = parser.parse_args()
    try:
        result = summarize(args.first, args.second, args.key, args.packet)
        output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.out is None:
            print(output, end="")
        else:
            inputs = (args.first, args.second, args.key, args.packet)
            if args.out.exists() and any(args.out.samefile(p) for p in inputs if p):
                raise ValueError("输出文件必须与评分表、解盲键和原始材料分开")
            with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
                pending = Path(tmp.name)
            try:
                pending.write_text(output, encoding="utf-8")
                pending.replace(args.out)
            finally:
                pending.unlink(missing_ok=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

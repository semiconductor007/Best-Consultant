"""从本目录的公开回放、抽样和评分重算结果。用法：python3 verify.py。"""
import gzip
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = [f"P{i:03d}" for i in range(1, 1856)]
VERSIONS = {"raw": "原版", "release": "微调"}
METRICS = ("理解诉求", "答复有据", "下一步合适")
REVIEWERS = ("A", "B")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portion(n, d):
    return n / d if d else None


def check_replay():
    folder = HERE / "replay"
    analysis = read(folder / "analysis.json")
    index = folder / "course-371-index.json"
    check(sha256(index) == analysis["course_index_sha256"], "课程子集索引指纹不符")
    course = {f"P{i:03d}" for i in read(index)["course_to_full_1based"]}
    groups = {"all": IDS, "course371": [i for i in IDS if i in course],
              "extra1484": [i for i in IDS if i not in course]}
    check(len(course) == len(groups["course371"]) == 371, "课程子集范围不符")
    traces = {}
    for version in VERSIONS:
        summary = read(folder / f"{version}-summary.json")
        check(summary["complete"] is True and summary["failed_attempts"] == 0 and
              summary["failed_dialogues"] == summary["pending_dialogues"] == 0, f"{version} 回放未完整通过")
        records = list(lines(folder / f"traces-{version}.jsonl.gz"))
        docs = {r["id"]: r for r in records}
        check(len(records) == len(docs) == len(IDS) and docs.keys() == set(IDS), f"{version} ID 重复或缺失")
        for ident, doc in docs.items():
            turns = doc["turns"]
            check(turns and [t["turn"] for t in turns] == list(range(1, len(turns) + 1)),
                  f"{version}/{ident} 轮号不连续")
            check(all(t["model"] == summary["model"] and isinstance(t["reply"], str) and t["reply"].strip()
                      and math.isfinite(t["latency_s"]) and t["latency_s"] >= 0 for t in turns),
                  f"{version}/{ident} 模型、回复或时延不符")
            sql = doc["final_sql"]
            check(sql["persisted_turns"] == len(turns) and
                  sql["handoff_turns"] == [t["turn"] for t in turns if t["event"] == "handoff"],
                  f"{version}/{ident} 落库轮数或交接轮次不符")
            check(sql["tickets"] == [] and not any(t["event"] == "created" for t in turns),
                  f"{version}/{ident} 本轮零建单记录不符")
        traces[version] = docs
        for name, ids in groups.items():
            dialogues = [docs[i]["turns"] for i in ids]
            turns = [t for dialogue in dialogues for t in dialogue]
            check(len(turns) == {"all": 24777, "course371": 4945, "extra1484": 19832}[name], f"{name} 轮数不符")
            events = Counter(t["event"] for t in turns)
            times = sorted(t["latency_s"] for t in turns)
            latency = {"source": "turn.latency_s", "count": len(times), "sum": round(sum(times), 3),
                       "median": statistics.median(times), "p95_nearest_rank": times[math.ceil(len(times) * .95) - 1]}
            repeated = sum(a["reply"] == b["reply"] for d in dialogues for a, b in zip(d, d[1:]))
            metrics = {"dialogues": len(ids), "turns": len(turns), "latency_s": latency, "events": dict(events),
                       "adjacent_pairs": len(turns) - len(ids), "repeated_reply_pairs": repeated,
                       "distinct_replies": len({t["reply"] for t in turns}), "sql_handoffs": events["handoff"],
                       "dialogues_with_handoffs": sum(bool(docs[i]["final_sql"]["handoff_turns"]) for i in ids),
                       "sql_tickets": 0, "dialogues_with_tickets": 0, "creation_basis": {}}
            check(metrics == analysis["metrics"][version][name], f"{version}/{name} 逐轮统计与报告不符")
        check(summary["completed_dialogues"] == summary["expected_dialogues"] == len(docs) and
              summary["completed_turns"] == summary["expected_turns"] == 24777 and
              summary["response_seconds"] == analysis["metrics"][version]["all"]["latency_s"],
              f"{version} 服务端汇总不符")

    for name, ids in groups.items():
        transitions = Counter()
        total = changed_replies = changed_dialogues = 0
        for ident in ids:
            raw, release = (traces[v][ident]["turns"] for v in VERSIONS)
            check(len(raw) == len(release), f"{ident} 两版轮数不符")
            total += len(raw)
            replies, events = [], []
            for a, b in zip(raw, release):
                if a["reply"] != b["reply"]:
                    replies.append(a["turn"])
                if a["event"] != b["event"]:
                    events.append(a["turn"])
                    transitions[a["event"], b["event"]] += 1
            changed_replies += len(replies)
            changed_dialogues += bool(replies)
            check({"turns": len(raw), "reply_changed_at": replies, "event_changed_at": events}
                  == analysis["paired_rounds_by_dialogue"][ident], f"{ident} 配对变化轮次不符")
        paired = analysis["paired"][name]
        check((total, changed_replies, total - changed_replies, sum(transitions.values()), changed_dialogues)
              == tuple(paired[k] for k in ("paired_turns", "reply_changed", "reply_equal", "event_changed",
                                            "dialogues_with_reply_changes")), f"{name} 配对汇总不符")
        reported = {(r["raw_event"], r["release_event"]): r["turns"] for r in paired["event_changes"]}
        check(transitions == reported, f"{name} 事件变化分布不符")
    return course, {i: len(traces["raw"][i]["turns"]) for i in IDS}


def load_ratings(round_name, sizes):
    folder = HERE / round_name
    sample_path = folder / "sample.jsonl"
    fingerprint = read(folder / "input-check.json")["input_sha256"]["blind_sample.jsonl"]
    check(sha256(sample_path) == fingerprint, f"{round_name} 抽样清单指纹不符")
    targets = {(r["id"], r["turn"]): r["topic"] for r in lines(sample_path)}
    expected = 1855 if round_name == "expanded" else 64
    check(len(targets) == expected and all(1 <= n <= sizes[i] for i, n in targets), f"{round_name} 抽样无效")
    pairs = defaultdict(dict)
    for row in lines(folder / "ratings.jsonl"):
        key, version = (row["id"], row["turn"]), row["version"]
        check(targets.get(key) == row["topic"] and version in VERSIONS and version not in pairs[key],
              f"{round_name}/{key} 评分样本或版本不符")
        for r in REVIEWERS:
            scores = row[r]
            vals = [scores[m] for m in METRICS]
            check(all(s is None or (type(s) is int and s in (0, 1)) for s in vals)
                  and bool(scores["不可判原因"].strip()) == (None in vals) and scores["理由"].strip(),
                  f"{round_name}/{key}/{version}/{r} 得分或缺项说明不符")
        pairs[key][version] = row
    check(pairs.keys() == targets.keys() and all(p.keys() == VERSIONS.keys() for p in pairs.values()),
          f"{round_name} 评分配对不完整")
    return targets, pairs, read(folder / "summary.json")


def score_counts(pairs, reviewer, version, metric):
    scores = [p[version][reviewer][metric] for p in pairs]
    return scores.count(1), len(scores) - scores.count(None)


def paired_changes(pairs, reviewer, metric):
    counts = Counter()
    for p in pairs:
        old, new = (p[v][reviewer][metric] for v in VERSIONS)
        if old is not None and new is not None:
            counts[new - old] += 1
    return counts[1], counts[0], counts[-1]


def agreement(pairs, versions, metric):
    cells = Counter((p[v]["A"][metric], p[v]["B"][metric]) for p in pairs for v in versions)
    return cells[0, 0] + cells[1, 1], sum(cells[a, b] for a in (0, 1) for b in (0, 1))


def check_expanded(course, sizes):
    topics, pairs, summary = load_ratings("expanded", sizes)
    rng = random.Random(20261204)
    check(set(topics) == {(i, rng.randrange(sizes[i]) + 1) for i in IDS}, "扩展盲评抽样轮次无法复现")
    selections = {"全量": list(topics), "课程子集": [k for k in topics if k[0] in course],
                  "补充集": [k for k in topics if k[0] not in course]}
    topic_groups = defaultdict(list)
    for k, topic in topics.items():
        topic_groups[topic].append(k)
    check(len(topic_groups) == 8 and topic_groups.keys() == summary["话题"].keys(), "扩展盲评话题不符")
    for name, keys in {**selections, **topic_groups}.items():
        published = summary["分组"][name] if name in selections else summary["话题"][name]
        group = [pairs[k] for k in keys]
        check(len(group) == published["对话段数"], f"{name} 对话数不符")
        for r in REVIEWERS:
            result = published["评审"][r]
            strict = [p for p in group if all(p[v][r][m] is not None for v in VERSIONS for m in METRICS)]
            check(len(strict) == result["两版六项均可判"], f"{name}/{r} 配对分母不符")
            for m in METRICS:
                for selected, mode in ((strict, "六项均可判"), (group, "逐项共同可判")):
                    win, tie, loss = paired_changes(selected, r, m)
                    check({"改善": win, "持平": tie, "退步": loss, "共同可判": win + tie + loss}
                          == result["配对变化_" + mode][m], f"{name}/{r}/{m} 配对结果不符")
                for v, label in VERSIONS.items():
                    ones, n = score_counts(group, r, v, m)
                    check({"达标": ones, "可判": n, "不可判": len(group) - n, "达标率": portion(ones, n)}
                          == result["版本"][label]["指标"][m], f"{name}/{v}/{r}/{m} 达标率不符")
                    equal, joint = agreement(group, [v], m)
                    match = published["两位评审一致性"][label][m]
                    check((equal, joint, portion(equal, joint)) ==
                          (match["同分"], match["共同可判"], match["一致率"]), f"{name}/{v}/{m} 同分率不符")
    return {k[0]: topic for k, topic in topics.items()}


def check_pilot(sizes, topics):
    sample, pairs, summary = load_ratings("pilot", sizes)
    rng = random.Random(2413)
    expected = {}
    for topic in sorted(set(topics.values())):
        ids = [i for i in IDS if topics[i] == topic]
        for ident in rng.sample(ids, 4):
            for n in rng.sample(range(sizes[ident]), 2):
                expected[ident, n + 1] = topic
    check(sample == expected, "初评抽样轮次无法复现")
    group = list(pairs.values())
    for m in METRICS:
        result = summary["metrics"][m]
        for v, label in VERSIONS.items():
            for r in REVIEWERS:
                ones, n = score_counts(group, r, v, m)
                check({"numerator": ones, "denominator": n, "rate": portion(ones, n)}
                      == result["pass_rates"][label][r], f"初评/{v}/{r}/{m} 达标率不符")
        for r in REVIEWERS:
            win, tie, loss = paired_changes(group, r, m)
            check({"win": win, "tie": tie, "loss": loss, "denominator": win + tie + loss}
                  == result["fit_vs_base"][r], f"初评/{r}/{m} 配对结果不符")
        equal, n = agreement(group, VERSIONS, m)
        check({"numerator": equal, "denominator": n, "rate": portion(equal, n)}
              == result["rater_agreement"]["all_responses"]["both_scorable"], f"初评/{m} 同分率不符")


def main():
    course, sizes = check_replay()
    topics = check_expanded(course, sizes)
    check_pilot(sizes, topics)
    print("通过：两版各 1,855 段 / 24,777 轮；初评每人 128 条，扩展盲评每人 3,710 条。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"核验失败：{error}") from error

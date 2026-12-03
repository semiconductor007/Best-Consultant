"""Separate offline extraction, live replay, and offline blind rating. Replay never reads references."""

import argparse
import hashlib
import json
import math
import random
import re
import sqlite3
import statistics
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from finserve.engine import turn
from finserve.protocol import POLICIES
from finserve.store import Store
from finserve.web import make_model, model_args
from training.data import digest, jsonl, read_file, read_lines


# Preserve existing three-digit IDs and accept longer numbers emitted by export().
DIALOGUE_ID = re.compile(r"P(?:[0-9]{3}|[1-9][0-9]{3,})")
# Protect numeric trace filenames even if the spelling is noncanonical.
TRACE_FILENAME = re.compile(r"P[0-9]{3,}\.json", re.I)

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


def customer_records(file):
    records = read_lines(file)
    if any(
        not isinstance(r, dict)
        or set(r) != {"id", "customers"}
        or not isinstance(r["customers"], list)
        or not all(isinstance(v, str) for v in r["customers"])
        for r in records
    ):
        raise ValueError("回放入口只接受仅含 id 和客户文本列表的文件")
    ids = [r["id"] for r in records]
    if (
        not records
        or any(not isinstance(k, str) or not DIALOGUE_ID.fullmatch(k) for k in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("客户输入为空、对话 ID 无效或重复")
    for row in records:
        if not row["customers"]:
            raise ValueError(f"{row['id']} 缺少客户轮")
        aliases = {}
        if any(redact(text, aliases) != text for text in row["customers"]):
            raise ValueError(f"{row['id']} 含未替换的标识，请重新导出脱敏客户输入")
    return records


def atomic_json(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def saved_turns(path, row, model_name):
    """Only a complete trace from this input and model can be reused."""
    try:
        doc = load_json(path)
        turns = doc["turns"]
        if (
            doc["id"] != row["id"]
            or not isinstance(turns, list)
            or len(turns) != len(row["customers"])
        ):
            raise ValueError
        for n, (t, customer) in enumerate(zip(turns, row["customers"]), 1):
            if (
                t["user"] != customer
                or t["model"] != model_name
                or t["turn"] != n
                or not isinstance(t["reply"], str)
                or not t["reply"].strip()
                or not isinstance(t["event"], str)
                or not t["event"]
                or not isinstance(t["receipt"], dict)
                or type(t["latency_s"]) not in (int, float)
                or not math.isfinite(t["latency_s"])
                or t["latency_s"] < 0
            ):
                raise ValueError
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{row['id']} 的回放不完整或与客户输入、模型身份不符") from exc
    return turns


def run_report(records, out, sig):
    errors = load_json(out / "errors.json") if (out / "errors.json").exists() else {}
    pending, failed, invalid = [], [], []
    latencies = []
    for row in records:
        ident = row["id"]
        path = out / (ident + ".json")
        if path.exists():
            try:
                turns = saved_turns(path, row, sig["model"])
            except ValueError:
                invalid.append(ident)
            else:
                latencies.extend(t["latency_s"] for t in turns)
                continue
        if ident in errors or ident in invalid:
            failed.append(ident)
        else:
            pending.append(ident)
    latencies.sort()
    return {
        **sig,
        "complete": not pending and not failed,
        "expected_dialogues": len(records),
        "expected_turns": sum(len(r["customers"]) for r in records),
        "completed_dialogues": len(records) - len(failed) - len(pending),
        "completed_turns": len(latencies),
        "pending_dialogues": len(pending),
        "pending_ids": pending,
        "failed_dialogues": len(failed),
        "failed_ids": failed,
        "invalid_ids": invalid,
        "failed_attempts": sum(len(items) for items in errors.values()),
        "response_seconds": {
            "source": "turn.latency_s",
            "count": len(latencies),
            "sum": round(sum(latencies), 3),
            "median": statistics.median(latencies) if latencies else None,
            "p95_nearest_rank": (
                latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None
            ),
        },
    }


def check_pair(first, second):
    if first["data"] != second["data"]:
        raise ValueError("两版回放的客户输入哈希不同")
    old, new = first["model_config"], second["model_config"]
    if first["model"] == second["model"]:
        raise ValueError("两个回放目录记录的是同一模型")
    if "adapter_sha256" in old or "adapter_sha256" in new:
        if (
            "adapter_sha256" not in old
            or old["adapter_sha256"] is not None
            or not new.get("adapter_sha256")
            or {k: v for k, v in old.items() if k != "adapter_sha256"}
            != {k: v for k, v in new.items() if k != "adapter_sha256"}
        ):
            raise ValueError("配对需要同一底座、量化和历史配置，依次传入原版和适配器")


def summarize(file, run, paired_with=None):
    records = customer_records(file)
    checksum = digest(file)
    reports = []
    for folder in ([run, paired_with] if paired_with is not None else [run]):
        folder = Path(folder)
        sig = load_json(folder / "input.json")
        if sig["data"] != checksum:
            raise ValueError("回放和当前客户输入的哈希不同")
        reports.append(run_report(records, folder, sig))
    if len(reports) == 1:
        return reports[0]
    first, second = reports
    check_pair(first, second)
    unavailable = {
        k for report in reports for k in report["pending_ids"] + report["failed_ids"]
    }
    paired = [r for r in records if r["id"] not in unavailable]
    return {
        "complete": first["complete"] and second["complete"],
        "paired_dialogues": len(paired),
        "paired_turns": sum(len(r["customers"]) for r in paired),
        "first": first,
        "second": second,
    }


def replay(file, out, model, limit):
    records = customer_records(file)
    if limit is not None and limit < 0:
        raise ValueError("回放段数上限不能为负")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sig = {"model": model.name, "model_config": model.metadata, "data": digest(file)}
    # SQLite releases this write lock even if a process is killed mid-dialogue.
    with closing(sqlite3.connect(out / ".replay-lock.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        return replay_records(records, out, model, sig, limit)


def has_replay_results(folder):
    return (folder / "errors.json").exists() or any(
        TRACE_FILENAME.fullmatch(path.name) for path in folder.glob("*")
    )


def replay_records(records, out, model, sig, limit):
    meta = out / "input.json"
    if meta.exists():
        if load_json(meta) != sig:
            raise ValueError("输出目录已有其它数据或模型的回放")
    elif has_replay_results(out):
        raise ValueError("回放目录缺少 input.json，无法核实已有结果的身份")
    else:
        atomic_json(meta, sig)
    error_file = out / "errors.json"
    errors = load_json(error_file) if error_file.exists() else {}
    previous_failure = None
    for row in records[:limit]:
        idx = row["id"]
        path = out / (idx + ".json")
        if path.exists():
            try:
                saved_turns(path, row, model.name)
            except ValueError:
                pass
            else:
                continue
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "public.sqlite3")
            sid = store.new()
            turns = []
            for i, msg in enumerate(row["customers"]):
                try:
                    result = turn(store, model, sid, msg, f"t{i}")
                except Exception as exc:
                    errors.setdefault(idx, []).append(
                        {"turn": i + 1, "type": type(exc).__name__}
                    )
                    atomic_json(error_file, errors)
                    failure = (type(exc), str(exc))
                    resource_failure = (
                        isinstance(
                            exc, (MemoryError, OSError, sqlite3.OperationalError)
                        )
                        or type(exc).__name__ == "OutOfMemoryError"
                        or re.search(
                            r"(?:cuda|hip).*out of memory|cublas_status_alloc_failed|"
                            r"device-side assert|illegal memory access",
                            str(exc),
                            re.I,
                        )
                    )
                    if resource_failure or failure == previous_failure:
                        raise
                    previous_failure = failure
                    break
                if result["event"] == "policy":
                    result["policy_text"] = POLICIES[result["receipt"]["policy"]][1]
                turns.append(result)
            else:
                atomic_json(path, {"id": idx, "turns": turns})
                previous_failure = None
    report = run_report(records, out, sig)
    atomic_json(out / "summary.json", report)
    return report


def blind(sample, refs, first, second, out, seed):
    if Path(first).resolve() == Path(second).resolve():
        raise ValueError("两版结果指向同一个回放目录")
    meta = [Path(folder) / "input.json" for folder in (first, second)]
    names = {}
    if any(p.exists() for p in meta):
        if not all(p.exists() for p in meta):
            raise ValueError("一个回放目录缺少身份记录 input.json")
        old, new = (load_json(p) for p in meta)
        check_pair(old, new)
        names = {"原版": old["model"], "微调": new["model"]}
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
            observed = {t.get("model") for t in turns}
            if (
                len(observed) != 1
                or None in observed
                or (label in names and names[label] not in observed)
            ):
                raise ValueError(f"{ident} 的逐轮模型身份不一致")
            names[label] = observed.pop()
            if len(names) == 2 and names["原版"] == names["微调"]:
                raise ValueError("两个回放目录记录的是同一模型")
            history = []
            for t in turns[:n]:
                row = {
                    "客户": t["user"],
                    "客服": t["reply"],
                    "事件": t["event"],
                    "业务回执": t["receipt"],
                }
                if t["event"] == "policy" and "policy_text" in t:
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
    s = sub.add_parser("summary", help="核对回放完成数、失败记录、耗时和配对模型")
    s.add_argument("--file", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--paired-with", help="传入同一底座的微调回放目录")
    s.add_argument("--out", type=Path)
    s.add_argument("--require-complete", action="store_true")
    s = sub.add_parser("blind")
    for arg in ("sample", "refs", "first", "second", "out"):
        s.add_argument("--" + arg, required=True)
    s.add_argument("--seed", type=int, default=173)
    a = p.parse_args()
    if a.mode == "export":
        export(a.course, a.out, a.seed)
    elif a.mode == "replay":
        report = replay(a.file, a.out, make_model(a), a.limit)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["failed_dialogues"]:
            raise SystemExit(1)
    elif a.mode == "summary":
        if a.out:
            target = a.out.resolve()
            reserved = {
                "input.json",
                "errors.json",
                ".replay-lock.sqlite",
                "customers.jsonl",
                "offline_references.jsonl",
                "blind_sample.jsonl",
                "rating.jsonl",
                "private_key.jsonl",
            }
            if (
                target == Path(a.file).resolve()
                or target.name.lower() in reserved
                or TRACE_FILENAME.fullmatch(target.name)
                or (
                    a.paired_with
                    and target.name.lower() == "summary.json"
                    and target.parent
                    in {Path(a.run).resolve(), Path(a.paired_with).resolve()}
                )
            ):
                p.error("--out 不能覆盖客户输入、回放记录或评审材料")
        report = summarize(a.file, a.run, a.paired_with)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(a.out, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if a.require_complete and not report["complete"]:
            raise SystemExit(1)
    else:
        blind(a.sample, a.refs, a.first, a.second, a.out, a.seed)

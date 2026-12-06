"""Pair a real V4 reply with the next original supporter turn, using frozen inputs."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


DATA_SHA = "6f99edead55084986eb8bc7da31f6be0e7a0a8fa82cadb4c7209567fb215a8c9"
CUSTOMERS_SHA = "f31445d3583bd202e621026deeb2343ecdcc15ec00d6a7e978eb155f2cae9673"
ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_bytes(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected input digest for {path}")
    return raw


def write_atomic(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(contents.encode("utf-8"))
    os.replace(stream.name, path)


def align(args):
    corpus = json.loads(checked_bytes(args.corpus, DATA_SHA))
    customers = [json.loads(line) for line in checked_bytes(args.customers, CUSTOMERS_SHA).splitlines()]
    sig = load(args.replay / "input.json")
    expected_sources = load(ROOT / "evidence/consent-v4-source-fix/provenance/fixed-source.json")
    if (sig["service_variant"] != "v4-sourcefix" or sig["data"] != CUSTOMERS_SHA
            or sig["service_sha256"] != {Path(k).name: h for k, h in expected_sources.items()}
            or not sig["sql_audit"]):
        raise ValueError("Expected the verified V4 replay with SQL auditing and frozen customers")
    expected_ids = {record["id"] for record in customers}
    if len(expected_ids) != len(corpus) or len(corpus) != 1855:
        raise ValueError("Corpus and customer list disagree")
    available = {p.stem for p in args.replay.glob("P*.json")}
    if not available <= expected_ids or (not args.partial and available != expected_ids):
        raise ValueError(f"Unexpected replay coverage: {len(available)} of {len(expected_ids)} dialogues")
    if not args.partial:
        summary = load(args.replay / "summary.json")
        if not summary["complete"] or summary["failed_dialogues"] or summary["invalid_ids"]:
            raise ValueError("Incomplete or invalid full replay")

    aligned = []
    counts = Counter()
    for index, (dialogue, customer) in enumerate(zip(corpus, customers)):
        ident = f"P{index+1:03d}"
        if customer["id"] != ident:
            raise ValueError(f"Wrong customer order for {ident}")
        if ident not in available:
            continue
        replay = load(args.replay / f"{ident}.json")
        original = dialogue["dialogue"]
        positions = [i for i, utterance in enumerate(original) if utterance["speaker"] == "客户"]
        history = replay["turns"]
        if (replay["id"] != ident or len(positions) != len(history)
                or [t["user"] for t in history] != customer["customers"]
                or replay["final_sql"]["persisted_turns"] != len(history)):
            raise ValueError(f"Replay/input/SQL mismatch for {ident}")
        counts["dialogues"] += 1
        counts["supporter_openings"] += int(original[0]["speaker"] == "客服")
        for n, (pos, turn) in enumerate(zip(positions, history), 1):
            if (turn["turn"] != n or turn["model"] != sig["model"]
                    or not isinstance(turn["reply"], str) or not turn["reply"].strip()):
                raise ValueError(f"Invalid turn {ident}:{n}")
            counts["service_replies"] += 1
            if pos + 1 == len(original):
                counts["terminal_without_reference"] += 1
                continue
            if original[pos+1]["speaker"] != "客服":
                raise ValueError(f"Non-adjacent pair in {ident}:{n}")
            aligned.append(json.dumps(dict(dialog_index=index, turn_index=pos+1,
                                           strategy=None, response=turn["reply"]), ensure_ascii=False))
            counts["aligned"] += 1
    if not args.partial and counts != Counter(dialogues=1855, supporter_openings=1762,
            service_replies=24777, terminal_without_reference=729, aligned=24048):
        raise ValueError(f"Unexpected full alignment totals: {counts}")
    write_atomic(args.output, "".join(s + "\n" for s in aligned))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "datasets/csconv/full-1855/data/CSConv.json")
    parser.add_argument("--customers", type=Path, default=ROOT / "runs/csconv-1855-input/customers.jsonl")
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Export only complete dialogues available so far")
    print(json.dumps(align(parser.parse_args()), ensure_ascii=False))

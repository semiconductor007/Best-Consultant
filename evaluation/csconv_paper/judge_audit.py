"""Check the provenance and completeness of each whole-dialogue judgement."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random

from judge import DIMENSIONS, SEED, digest, encoded, jsonl


def audit(root, complete):
    index = {}
    for p in (root / "private-packets").glob("*.json"):
        item = json.loads(p.read_bytes())
        expected_id = "d-" + digest(encoded([SEED, item["dialog_index"], item["row"]["history"]]))[:18]
        if (p.stem != f"{item['dialog_index']:04}" or item["row"]["id"] != expected_id or item["row"]["id"] in index or
                set(item["row"]) != {"id", "history"} or
                any(set(t) != {"customer", "reference", "actual"} for t in item["row"]["history"])):
            raise ValueError(f"Invalid packet {p.name}")
        index[item["row"]["id"]] = item
    by_di = {item["dialog_index"]: item["row"] for item in index.values()}
    sessions, counts, ratings, assigned = set(), Counter(), {"A": {}, "B": {}}, set()
    rubric = Path(__file__).with_name("judge_prompt.md").read_text()
    for batch in sorted((root / "batches").glob("*.json")):
        dis = json.loads(batch.read_bytes())
        if len(dis) != len(set(dis)) or set(dis) & assigned:
            raise ValueError(f"Overlapping or duplicate dialogue in {batch.name}")
        assigned.update(dis)
        for label in ratings:
            path = root / label / batch.name
            if not path.exists() and not complete:
                continue
            result = json.loads(path.read_bytes())
            rows = [by_di[di] for di in dis]
            random.Random("CSC:" + label + ":" + rows[0]["id"]).shuffle(rows)
            expected_digest = digest((rubric + "\n").encode() + jsonl(rows))
            if (expected_digest != result["prompt_sha256"] or result["reviewer"] != label or
                    result["auth"] != "ChatGPT" or result["model"] != "gpt-6.2-astra" or
                    result["reasoning_effort"] != "low" or
                    datetime.fromisoformat(result["started"]) > datetime.fromisoformat(result["ended"]) or
                    not result["usage"] or not result["session_id"] or result["session_id"] in sessions or
                    not result["item_types"] or set(result["item_types"]) - {"reasoning", "agent_message"}):
                raise ValueError(f"Reviewer provenance does not verify: {path}")
            sessions.add(result["session_id"])
            observed = result["ratings"]
            if {r["id"] for r in observed} != {r["id"] for r in rows} or len(rows) != len(observed):
                raise ValueError(f"Incomplete dialogue verdicts: {path}")
            for row in observed:
                if set(row) != {"id", *DIMENSIONS} or any(type(row[k]) != int or not 0 <= row[k] <= 100
                                                         for k in DIMENSIONS):
                    raise ValueError(f"Invalid rating: {path}")
                ratings[label][row["id"]] = row
            counts[label] += len(observed)
    paired = set(ratings["A"]) & set(ratings["B"])
    if complete:
        summary = json.loads((root / "summary.json").read_text())
        manifest = json.loads((root / "private-manifest.json").read_text())
        with (root / "blind.jsonl").open("rb") as src:
            blind_sha = hashlib.file_digest(src, "sha256").hexdigest()
        if (len(paired) != 1855 or set(by_di) != set(range(1855)) or summary["dialogues"] != 1855 or
                summary["blind_sha256"] != blind_sha or manifest["blind_sha256"] != blind_sha or
                manifest["counts"].get("scored_supporter_turns") != 24048 or
                manifest["counts"].get("reference_only_openings") != 1762 or
                manifest["counts"].get("trailing_customer_without_reference") != 729):
            raise ValueError("Incomplete final scope or inconsistent final blind file")
        for label, rs in ratings.items():
            published = json.loads((root / "summary.json").read_text())["raters"]["Codex-" + label]["means"]
            calculated = {k: sum(r[k] for r in rs.values()) / len(rs) for k in DIMENSIONS}
            if calculated != published:
                raise ValueError(f"{label} mean mismatch")
    return dict(packets=len(index), completed_per_rater=dict(counts), paired=len(paired), sessions=len(sessions),
                verified_complete=complete)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.complete), ensure_ascii=False))

"""Check the published V6 comparison using only the Python standard library."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "paired.json": "74f52aaae355903df6dd51b7bdc109441a30e18d367da72d02da03d0192a1b1b",
    "paper_metrics.json": "6fdffaf29709bb4b2e361611273c20803a30a10a2369fe5f6eb817099e199dae",
    "summary.json": "a8300356ad32d38ba92295798a05e3181fddf0e7aaa9a5f1c79acc845b273d69",
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(name):
    data = (ROOT / name).read_bytes()
    check(hashlib.sha256(data).hexdigest() == DIGESTS[name], name)
    return json.loads(data)


def main():
    pair, paper, service = map(load, ("paired.json", "paper_metrics.json", "summary.json"))
    check(not pair["course_eligible"] and not pair["independent"], "scope")
    check(service == pair["step53"]["service"], "service")
    check(paper["scores"] == pair["step53"]["splits"]["all48"]["scores"], "scores")
    check(paper["sha256"] == pair["step53"]["hashes"], "provenance")
    scorer = ROOT.parents[1] / "evaluation/csconv_paper/metrics.py"
    if scorer.is_file():
        digest = hashlib.sha256(scorer.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != paper["sha256"]["script"]:
            print("Local metrics.py differs from the recorded version.")

    cases = pair["per_dialogue"]
    with (ROOT / "dialogues.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    check(len(rows) == len(cases) == 48, "panel size")
    check({r[0] for r in rows} == set(cases), "panel IDs")
    seen = {cid for cid, d in cases.items() if d["in_first_53"]}
    check(len(seen) == 11 and seen == set(pair["overlapping_dialogues"]), "overlap")
    check(sum(d["turns"] for d in cases.values()) == pair["matched_inputs"] == 615, "turns")
    check(sum(d["direct_targets"] for d in cases.values()) == 51, "direct targets")
    details = {i: d["strategy_counts_and_semantic_delta"] for i, d in cases.items()}
    for row in rows:
        cid = row[0]
        d, q = cases[cid], details[cid]
        expected = [
            cid, d["topic"], d["turns"], q["targets"], "是" if cid in seen else "否",
            d["direct_targets"], q["v6"], q["step53"], q["step53"] - q["v6"],
            q.get("gained", 0), q.get("lost", 0), q.get("retained", 0), q.get("neither", 0),
            q["BERTScore"], q["BLEURT"],
        ]
        check(row == list(map(str, expected)), cid)
    labels = pair["by_reference_strategy"]
    check(len(labels) == 12, "strategy count")
    for group in (details, labels):
        check(sum(x["targets"] for x in group.values()) == pair["matched_targets"] == 596, "targets")
        for label, x in group.items():
            check(x["v6"] == x.get("retained", 0) + x.get("lost", 0), label)
            check(x["step53"] == x.get("retained", 0) + x.get("gained", 0), label)
            check(x["targets"] == x["v6"] + x.get("gained", 0) + x.get("neither", 0), label)
        for key in ("retained", "lost", "gained", "neither"):
            check(sum(x.get(key, 0) for x in group.values()) == pair["strategy_transitions"][key], key)
    for name, ids in (("all48", set(cases)), ("seen11", seen), ("unseen37", set(cases) - seen)):
        targets = sum(details[i]["targets"] for i in ids)
        for model in ("v6", "step53"):
            result = pair[model]["splits"][name]
            correct = sum(details[i][model] for i in ids)
            check((result["dialogues"], result["targets"], result["correct"]) ==
                  (len(ids), targets, correct), name)
            check(math.isclose(result["scores"]["ACC"], 100 * correct / targets), "ACC")
        for key in ("BERTScore", "BLEURT"):
            observed = sum(details[i][key] * details[i]["targets"] for i in ids) / targets
            delta = (pair["step53"]["splits"][name]["scores"][key] -
                     pair["v6"]["splits"][name]["scores"][key])
            check(abs(observed - delta) < 1e-6, key)
    for model in ("v6", "step53"):
        s = pair[model]["service"]
        check(s["strategy_correct"] == pair[model]["splits"]["all48"]["correct"], model)
        check(s["used_model_turns"] + s["fallback_turns"] + s["protected_turns"] == 615, model)
    print("OK: 48 dialogues, 615 customer turns, 596 targets, 192 -> 185 correct.")


if __name__ == "__main__":
    main()

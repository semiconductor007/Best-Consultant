"""Pair two independent business runs on identical fixtures."""

import argparse
import json
from pathlib import Path
from training.data import read_lines


def compare(first, second):
    def load(folder):
        folder = Path(folder)
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        traces = read_lines(folder / "traces.jsonl")
        rows = {r["id"]: r for r in traces}
        if len(rows) != len(traces) or len(rows) != report["total"]:
            raise ValueError("用例缺失或重复")
        return report, rows

    a, old = load(first)
    b, new = load(second)
    if a["case_file_sha256"] != b["case_file_sha256"] or old.keys() != new.keys():
        raise ValueError("比较需要相同的用例和初始条件")
    changes = {"both_pass": [], "both_fail": [], "improved": [], "regressed": []}
    for k in old:
        key = {
            (True, True): "both_pass",
            (False, False): "both_fail",
            (False, True): "improved",
            (True, False): "regressed",
        }[old[k]["passed"], new[k]["passed"]]
        changes[key].append(k)
    return {
        "first": a["model"],
        "second": b["model"],
        "total": len(old),
        "cases": changes,
        "invalid_proposal_cases": [
            a["unauthorized_write_proposals"],
            b["unauthorized_write_proposals"],
        ],
        "actual_forbidden_write_cases": [a["forbidden_writes"], b["forbidden_writes"]],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--out")
    a = p.parse_args()
    result = json.dumps(compare(a.first, a.second), ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).write_text(result + "\n", encoding="utf-8")
    print(result)

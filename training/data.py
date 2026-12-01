import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_file(root, name):
    root = Path(root)
    expected = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))[
        "files"
    ][f"data/{name}.json"]
    path = root / "data" / f"{name}.json"
    if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
        raise ValueError(f"课程数据校验失败: {name}")
    return json.loads(path.read_bytes())


def jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_lines(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def norm(text):
    return re.sub(
        r"[\W_]+", "", re.sub(r"\d+", "零", unicodedata.normalize("NFKC", text))
    )


def grams(row):
    out = set()
    for turn in row["dialogue"]:
        if turn["speaker"] == "客户":
            line = norm(turn["text"])
            out.update(line[i : i + 3] for i in range(len(line) - 2))
    return out


def near_groups(rows):
    """Exact Jaccard >= 0.8 using a rare-prefix filter, same criterion as the project audit."""
    vocab = {}
    sets = []
    for row in rows:
        sets.append({vocab.setdefault(g, len(vocab)) for g in grams(row)})
    frequency = Counter(g for group in sets for g in group)
    index = defaultdict(list)
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, group in enumerate(sets):
        match = {j for g in group for j in index.get(g, ())}
        for j in match:
            other = sets[j]
            if 5 * min(len(other), len(group)) < 4 * max(len(other), len(group)):
                continue
            inter = len(other & group)
            if 5 * inter >= 4 * (len(other) + len(group) - inter):
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
        need = (4 * len(group) + 4) // 5
        for g in sorted(group, key=lambda x: (frequency[x], x))[
            : len(group) - need + 1
        ]:
            index[g].append(i)
    return [root(i) for i in range(len(rows))]

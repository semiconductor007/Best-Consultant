"""Plot two whole-dialogue judges from the final summary, without partial results."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def plot(source, output, font_file):
    data = json.loads(source.read_text())
    if data["dialogues"] != 1855 or data["scale"] != [0, 100] or len(data["raters"]) != 2:
        raise ValueError("Expected 1,855 complete dialogues and two 0–100 judges")
    dims = {"accuracy": "准确性", "helpfulness": "帮助性", "understanding": "需求理解",
            "coherence": "连贯性", "informativeness": "信息丰富度", "empathy": "共情"}
    font = FontProperties(fname=font_file) if font_file else FontProperties(family="sans-serif")
    fig, ax = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
    colors = ["#176977", "#D58442"]
    labels = ["评审 A", "评审 B"]
    raters = sorted(data["raters"].items())
    for i, ((_, values), color) in enumerate(zip(raters, colors)):
        if values["dialogues"] != 1855:
            raise ValueError("Incomplete rater")
        scores = [values["means"][key] for key in dims]
        pos = [n + (i - 0.5) * 0.35 for n in range(len(dims))]
        ax.barh(pos, scores, height=0.29, color=color, label=labels[i])
        for y, score in zip(pos, scores):
            ax.text(score + 1, y, f"{score:.1f}", va="center", color=color, fontsize=9)
    ax.set_yticks(range(len(dims)), list(dims.values()), fontproperties=font, fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(dims)-0.5, -0.5)
    ax.set_xlabel("整段对话平均分（0–100）", fontproperties=font)
    ax.set_title("V4 实际客服在 1,855 段对话上的六维评分", fontproperties=font, fontsize=17, loc="left", pad=14)
    ax.legend(prop=font, frameon=False, loc="lower right")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5E9EC")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", help="path to a Chinese font")
    args = parser.parse_args()
    plot(args.summary, args.output, args.font)

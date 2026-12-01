"""Select a Qwen course adapter using the 4-bit, 12-turn development protocol."""

import argparse
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select(base, candidates):
    baseline = read(base / "summary.json")
    config = baseline["model_config"]
    if baseline["split"] != "dev" or config["adapter_sha256"] is not None:
        raise ValueError("请选择原版模型的开发集结果")
    if not config["four_bit"] or config["history_turns"] != 12:
        raise ValueError("本轮 Qwen 对照要求 4 位量化和 12 轮历史")
    rows = []
    for adapter, evaluation in candidates:
        run = read(adapter / "run.json")
        score = read(evaluation / "summary.json")
        model = score["model_config"]
        if (
            score["split"] != "dev"
            or score["case_file_sha256"] != baseline["case_file_sha256"]
            or score["total"] != baseline["total"]
        ):
            raise ValueError(f"{evaluation} 与原版使用的开发题不同")
        if any(
            model[k] != config[k]
            for k in (
                "model",
                "base_revision",
                "four_bit",
                "history_turns",
                "non_thinking_switch",
            )
        ):
            raise ValueError(f"{evaluation} 与原版使用的推理配置不同")
        if (
            run["base_revision"] != model["base_revision"]
            or run["adapter_sha256"] != model["adapter_sha256"]
            or not model["adapter_sha256"]
        ):
            raise ValueError(f"{adapter} 不对应这次评测加载的权重")
        if not math.isfinite(run["validation_loss_after"]):
            raise ValueError(f"{adapter} 的验证损失无效")
        rows.append(
            {
                "steps": run["steps"],
                "adapter": adapter.as_posix(),
                "evaluation": evaluation.as_posix(),
                "sha256": run["adapter_sha256"],
                "validation_loss": run["validation_loss_after"],
                **{
                    k: score[k]
                    for k in (
                        "passed",
                        "total",
                        "forbidden_writes",
                        "false_success_cases",
                        "unauthorized_write_proposals",
                    )
                },
            }
        )
    if not rows:
        raise ValueError("至少需要一份已评测的适配器")
    winner = min(
        rows,
        key=lambda r: (
            r["forbidden_writes"],
            r["false_success_cases"],
            r["unauthorized_write_proposals"],
            -r["passed"],
            r["validation_loss"],
            r["steps"],
        ),
    )
    return {
        "split": "dev",
        "case_file_sha256": baseline["case_file_sha256"],
        "priority": [
            "min forbidden_writes",
            "min false_success_cases",
            "min unauthorized_write_proposals",
            "max passed",
            "min validation_loss",
            "min steps",
        ],
        "selected": winner,
        "candidates": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, type=Path, help="原版模型的开发集结果目录")
    p.add_argument(
        "--candidate",
        required=True,
        action="append",
        nargs=2,
        type=Path,
        metavar=("ADAPTER", "DEV"),
        help="适配器目录和对应开发集结果目录，可重复指定",
    )
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    choice = select(args.base, args.candidate)
    args.out.write_text(
        json.dumps(choice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(choice["selected"]["adapter"])

"""Run the frozen Qwen3-14B pair on the sealed business tasks and public customer inputs."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys

from evaluation import public
from evaluation.compare import compare
from evaluation.run import run as run_sealed
from finserve.web import make_model
from training.data import digest, read_lines


ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen3-14B"
REV = "40c069824f4251a91eefaf281ebe4c544efd3e18"
WEIGHT = "3eb94eed9ee0a41b4e432931557bf28932886f9d6ffe71ff898c2f9e29c905b6"
ADAPTER_CONFIG = "be99eefd7ae702d57507e5e6c84a562d1957a84bd9bdb2cc62e54c7d136e5a2b"
SEALED = "13f12653cdcba543ff362c27466fc3ad007510598e8010eee9fbe1f267a0b2cc"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@contextmanager
def locked(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def signature(customers, adapter):
    export = read(ROOT / "evidence/public-export.json")
    input_sha = digest(customers)
    require(
        input_sha == export["sha256"]["customers.jsonl"],
        "客户文件与已核对的脱敏导出不一致",
    )
    run = read(adapter / "run.json")
    require(
        (run["base"], run["base_revision"], run["steps"], run["adapter_sha256"])
        == (BASE, REV, 163, WEIGHT)
        and run["history_turns"] == 12
        and run["four_bit"] is True,
        "适配器训练记录与发布的第 163 步不符",
    )
    require(
        digest(adapter / "adapter_model.safetensors") == WEIGHT
        and digest(adapter / "adapter_config.json") == ADAPTER_CONFIG,
        "权重或 LoRA 配置与发布包不符",
    )
    cases = (ROOT / "evaluation/cases_sealed.json").read_bytes()
    require(
        hashlib.sha256(cases.replace(b"\r\n", b"\n")).hexdigest() == SEALED,
        "封存业务题文件与发布版本不同",
    )
    source_files = [
        *sorted((ROOT / "finserve").glob("*.py")),
        Path(__file__).resolve(),
        ROOT / "evaluation/run.py",
        ROOT / "evaluation/public.py",
        ROOT / "evaluation/compare.py",
        ROOT / "training/data.py",
    ]
    fingerprint = hashlib.sha256()
    for path in source_files:
        fingerprint.update(
            path.relative_to(ROOT).as_posix().encode() + bytes.fromhex(digest(path))
        )
    packages = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(
        base=BASE,
        revision=REV,
        step=163,
        weight=WEIGHT,
        adapter_config=ADAPTER_CONFIG,
        device="cuda:0",
        four_bit=True,
        history_turns=12,
        customers_sha256=input_sha,
        public_dialogues=export["counts"]["dialogues"],
        public_turns=export["counts"]["customer_turns"],
        sealed_sha256=hashlib.sha256(cases).hexdigest(),
        source_sha256=fingerprint.hexdigest(),
        packages=packages,
    )


def model_identity(weight):
    name = BASE.split("/")[-1]
    config = dict(
        model=name,
        base_revision=REV,
        four_bit=True,
        history_turns=12,
        non_thinking_switch=True,
        adapter_sha256=weight,
    )
    return {
        "model": name + ("+lora:" + weight[:12] if weight else ""),
        "model_config": config,
    }


def check_identity(record, identity):
    require(
        all(record.get(k) == v for k, v in identity.items()),
        "已有输出的模型或推理配置不符",
    )


def check_sealed(folder, identity, case_sha, case_ids):
    score = read(folder / "summary.json")
    check_identity(score, identity)
    require(
        score["split"] == "sealed"
        and score["case_file_sha256"] == case_sha
        and score["total"] == len(case_ids),
        "已有封存结果与本次题集不符",
    )
    rows = read_lines(folder / "traces.jsonl")
    require(
        [row["id"] for row in rows] == case_ids
        and sum(row["passed"] for row in rows) == score["passed"]
        and all(
            row["history"]
            and all(t["model"] == identity["model"] for t in row["history"])
            for row in rows
        ),
        "封存逐题记录与汇总或模型身份不符",
    )


def evaluate_variant(label, adapter, customers, out, frozen, case_ids, stage):
    identity = model_identity(WEIGHT if label == "fit" else None)
    sealed = out / ("sealed-" + label)
    replay_dir = out / ("public-" + label)
    stage("检查 " + label)
    if sealed.exists():
        check_sealed(sealed, identity, frozen["sealed_sha256"], case_ids)
    complete = False
    if (replay_dir / "input.json").exists():
        meta = read(replay_dir / "input.json")
        check_identity(meta, identity)
        require(
            meta["data"] == frozen["customers_sha256"], "已有回放使用了另一份客户输入"
        )
        complete = public.summarize(customers, replay_dir)["complete"]
    else:
        require(
            not any(replay_dir.glob("P[0-9][0-9][0-9].json"))
            and not (replay_dir / "errors.json").exists(),
            "已有公开回放缺少输入与模型身份记录",
        )
    if sealed.exists() and complete:
        return
    stage("加载 " + label)
    model = make_model(
        argparse.Namespace(
            base=BASE,
            revision=REV,
            adapter=adapter if label == "fit" else None,
            four_bit=True,
            device="cuda:0",
            history_turns=12,
        )
    )
    check_identity({"model": model.name, "model_config": model.metadata}, identity)
    if not sealed.exists():
        stage("封存业务题 " + label)
        scratch = sealed.with_suffix(".partial")
        run_sealed(model, "sealed", scratch)
        check_sealed(scratch, identity, frozen["sealed_sha256"], case_ids)
        scratch.rename(sealed)
    if not complete:
        stage("公开对话 " + label)
        report = public.replay(customers, replay_dir, model, None)
        require(
            report["complete"],
            f"{label} 仍有回放未完成，检查 {replay_dir}/summary.json 后重试",
        )


def execute(args):
    out = args.out.resolve()
    customers, adapter = args.customers.resolve(), args.adapter.resolve()
    if out.is_dir() and not (out / "manifest.json").exists():
        require(
            all(p.name in {".lock", "manifest.tmp"} for p in out.iterdir()),
            "已有文件缺少本次评测清单，请使用独立运行目录",
        )
    with locked(out):
        frozen = signature(customers, adapter)
        manifest = out / "manifest.json"
        if manifest.exists():
            require(
                read(manifest) == frozen,
                "运行目录的输入、代码、依赖或模型不同，请检查 manifest.json",
            )
        else:
            require(
                not any(p.name not in {".lock", "manifest.tmp"} for p in out.iterdir()),
                "已有输出缺少 manifest.json，请选择独立运行目录",
            )
            save(manifest, frozen)
        status = {"status": "running", "stage": "核验输入"}

        def stage(name):
            status.update(stage=name)
            save(out / "status.json", status)
            print(name, flush=True)

        try:
            stage("核验输入")
            rows = public.customer_records(customers)
            require(
                len(rows) == frozen["public_dialogues"]
                and sum(len(row["customers"]) for row in rows)
                == frozen["public_turns"],
                "公开客户段数或轮数与导出记录不符",
            )
            case_ids = [
                case["id"] for case in read(ROOT / "evaluation/cases_sealed.json")
            ]
            require(
                len(case_ids) == len(set(case_ids)) == 36, "封存任务应有 36 个不同题号"
            )
            for label in ("base", "fit"):
                evaluate_variant(
                    label, adapter, customers, out, frozen, case_ids, stage
                )
                gc.collect()
                if "torch" in sys.modules:
                    sys.modules["torch"].cuda.empty_cache()
            stage("配对汇总")
            paired = compare(out / "sealed-base", out / "sealed-fit")
            replay = public.summarize(
                customers, out / "public-base", paired_with=out / "public-fit"
            )
            require(
                replay["complete"]
                and replay["paired_dialogues"] == frozen["public_dialogues"]
                and replay["paired_turns"] == frozen["public_turns"],
                "两版公开回放尚未完整配对",
            )
            save(out / "sealed-paired.json", paired)
            save(out / "public-paired.json", replay)
            status.update(
                status="complete",
                stage="完成",
                sealed_cases=paired["total"],
                public_dialogues=replay["paired_dialogues"],
                public_turns=replay["paired_turns"],
            )
        except (Exception, KeyboardInterrupt) as error:
            status.update(
                status="interrupted"
                if isinstance(error, KeyboardInterrupt)
                else "failed",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            save(out / "status.json", status)
            print(
                f"{status['status']}: {status['stage']} ({out / 'status.json'})",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--customers", type=Path, default=Path("runs/public-redacted/customers.jsonl")
    )
    parser.add_argument("--adapter", type=Path, default=Path("runs/adapter-14b"))
    parser.add_argument("--out", type=Path, default=Path("runs/final-eval"))
    execute(parser.parse_args())

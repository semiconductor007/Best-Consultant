"""打包或核验交易定位候选，沿用 V5 的 GPU 回放和业务审计。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil


ROOT = Path(__file__).resolve().parents[2]
DIALOGUE = "evaluation/team_check/dialogue_candidate.py"
MANIFEST = "evaluation/team_check/tx_baseline.json"
PINNED = {
    DIALOGUE: "4520981fe2616c42d0eda3414bd3c8da10b57d1ae653ed1c2d27657be161d205",
    MANIFEST: "02ab90133ba4e954b17d84fe76d4c975d9e761e00c22ac842c85cb27b7bb542f",
}
ENGINE = "finserve/engine.py"
RESOLVER = "finserve/transaction_resolution.py"


def load_reference():
    if not __debug__:
        raise SystemExit("必须启用断言，请使用 python -IB 运行")
    for name, expected in PINNED.items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"历史证据变更 {name}"
    dialogue = runpy.run_path(str(ROOT / DIALOGUE))
    # This also pins check_gpu, both original auditors, the model metadata,
    # the strategy runner and the original panel and urgency manifests.
    legacy, reference = dialogue["load_reference"]()
    return legacy, reference, legacy["read"](ROOT / MANIFEST), dialogue["STATIC"]


def fingerprint(source, previous, static, *, working=False):
    service = source / "finserve"
    assert service.is_dir() and not service.is_symlink(), "服务目录无效"
    files = {}
    for path in service.rglob("*"):
        assert not path.is_symlink(), f"不支持符号链接 {path}"
        relative = path.relative_to(source)
        if path.is_dir() or (working and "__pycache__" in relative.parts and path.suffix == ".pyc"):
            continue
        files[relative.as_posix()] = sha256(path.read_bytes()).hexdigest()
    for name, digest in static.items():
        assert files.pop(name, None) == digest, f"静态资源变更 {name}"
    assert set(files) == set(previous) | {RESOLVER}, "必须且只能新增 transaction_resolution.py"
    changed = {key for key in previous if previous[key] != files[key]}
    assert changed == {ENGINE}, f"只允许修改并接入 engine.py，实际变更 {sorted(changed)}"
    return files


def stage(job):
    _, _, previous, static = load_reference()
    files = fingerprint(ROOT, previous, static, working=True)
    for name in ("services", "manifests", "results"):
        if (job / name).exists() or (job / name).is_symlink():
            raise FileExistsError(f"请使用新作业目录，已存在 {name}")
    dest = job / "services/strategy"
    dest.mkdir(parents=True)
    for name in sorted(files.keys() | static.keys()):
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest / name)
    assert fingerprint(dest, previous, static) == files, "打包期间源码发生变化"
    manifest = job / "manifests/strategy.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(files, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"交易候选已打包 {len(files)} 个模块，清单 {manifest}")


def check(job):
    legacy, reference, previous, static = load_reference()
    read = legacy["read"]
    out = job / "results/strategy"
    baseline = reference["provenance"]
    files = fingerprint(ROOT, previous, static, working=True)
    assert files == fingerprint(job / "services/strategy", previous, static), "作业快照不符"
    assert files == read(job / "manifests/strategy.json"), "作业清单不符"
    imports = {k[:-3].replace("/", ".").removesuffix(".__init__"): v for k, v in files.items()}
    proof = read(out / "complete.json")
    assert proof == dict(baseline, service_sha256=files, imports=imports), "运行来源、导入或模型不符"
    for key, name in (("panel", "panel.json"), ("urgency", "urgency-cases.json")):
        assert sha256((job / name).read_bytes()).hexdigest() == proof[key + "_sha256"], name
    signature = {k: v for k, v in proof.items() if k != "imports"}
    legacy["dialogues"](job, out, signature, reference)
    legacy["boundaries"](out, signature, reference)
    legacy["transactions"](out, signature["model"])
    print("PASS  交易候选回放、来源和业务专项通过。定位与改选质量另行对照。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "check"))
    parser.add_argument("job", type=Path, metavar="JOB")
    args = parser.parse_args()
    (stage if args.command == "stage" else check)(args.job)

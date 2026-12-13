"""打包或核验对话候选。使用 python -IB dialogue_candidate.py {stage,check} JOB。"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil


ROOT = Path(__file__).resolve().parents[2]
EDITABLE = {f"finserve/{name}.py" for name in
            ("response_writer", "communication_strategy", "courtesy", "engine")}
NEW = "finserve/dialogue_state.py"
# The original service manifest covers Python only. Pin the other shipped assets too.
STATIC = {
    "finserve/static/index.html": "f4ca1edb07cf892931055df8c24135f4d069a5bc0e571ba49cfc508c94fe92c5",
    "finserve/static/ui.css": "7dfd50d7cfdd8336634193b05508abda7065d7e5bc90e48702ab694d691e7081",
    "finserve/static/ui.js": "a5e055b67fcb1eafb0c507d6208628d6703c5718f022a7475b7d485cf16d98ee",
}
FROZEN = {
    "evaluation/team_check/check_gpu.py": "be2085836edcb3dd3e9adb85a921ff9f3adeeada0e32b467c686264dfd740aca",
    "evaluation/v5_service/accept.py": "56bb37b70b4a9915feae2e19f44edbcd502e56ecc5fb9751712e0a186e7dbea5",
    "evidence/consent-v4-source-fix/verify.py": "50fa43f3de4c62c579d342b2576f7a82fc9fd48b504305b17396af0b183ab097",
    "evidence/v5-service-targeted/service/results.json": "41bc64b417d5f45147e82254a4cc1b09dce423a6eb627a66fe3f5fb4a835248c",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference():
    if not __debug__:
        raise SystemExit("请使用 python -IB 运行，不能关闭断言")
    for name, expected in FROZEN.items():
        assert digest(ROOT / name) == expected, f"基线或核验脚本变更 {name}"
    legacy = runpy.run_path(str(ROOT / "evaluation/team_check/check_gpu.py"))
    ref = legacy["REF"]
    reference = legacy["read"](ref / "service/results.json")["arms"]["strategy"]
    baseline = reference["provenance"]
    assert digest(legacy["SERVICE"] / "replay.py") == baseline["runner_sha256"], "回放脚本不符"
    for key, name in (("panel", "panel.json"), ("urgency", "urgency-cases.json")):
        assert digest(ref / name) == baseline[key + "_sha256"], name
    return legacy, reference


def fingerprint(source, baseline, *, working=False):
    service = source / "finserve"
    assert service.is_dir() and not service.is_symlink(), "服务目录无效"
    files = {}
    for path in service.rglob("*"):
        assert not path.is_symlink(), f"不支持符号链接 {path}"
        if path.is_dir() or (working and "__pycache__" in path.parts and path.suffix == ".pyc"):
            continue
        files[path.relative_to(source).as_posix()] = digest(path)
    for name, expected in STATIC.items():
        assert files.pop(name, None) == expected, f"静态资源变更 {name}"
    old = baseline["service_sha256"]
    assert files.keys() == old.keys() | {NEW}, "必须且只能新增 dialogue_state.py"
    changed = {name for name in old if old[name] != files[name]}
    assert changed <= EDITABLE, f"冻结模块变更 {sorted(changed - EDITABLE)}"
    return files


def stage(job):
    _, reference = load_reference()
    baseline = reference["provenance"]
    files = fingerprint(ROOT, baseline, working=True)
    for folder in ("services", "manifests", "results"):
        path = job / folder
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"请使用新作业目录，已存在 {path}")
    source = job / "services/strategy"
    source.mkdir(parents=True)
    for name in sorted(files.keys() | STATIC.keys()):
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    assert fingerprint(source, baseline) == files, "打包时源码变更"
    manifest = job / "manifests/strategy.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(files, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"已打包 {len(files)} 个 Python 模块，清单 {manifest}")


def provenance(job, baseline, read):
    files = fingerprint(ROOT, baseline, working=True)
    assert fingerprint(job / "services/strategy", baseline) == files, "当前代码与作业快照不一致"
    assert read(job / "manifests/strategy.json") == files, "作业清单不一致"
    imports = {k[:-3].replace("/", ".").removesuffix(".__init__"): v for k, v in files.items()}
    proof = read(job / "results/strategy/complete.json")
    assert proof == dict(baseline, service_sha256=files, imports=imports), "运行来源或模块指纹不符"
    for key, name in (("panel", "panel.json"), ("urgency", "urgency-cases.json")):
        assert digest(job / name) == proof[key + "_sha256"], name
    changed = sorted(k for k in files if files[k] != baseline["service_sha256"].get(k))
    print("已核对源码、导入模块及模型。变更", ", ".join(changed))
    return {k: v for k, v in proof.items() if k != "imports"}


def check(job):
    legacy, reference = load_reference()
    out = job / "results/strategy"
    signature = provenance(job, reference["provenance"], legacy["read"])
    legacy["dialogues"](job, out, signature, reference)
    legacy["boundaries"](out, signature, reference)
    legacy["transactions"](out, signature["model"])
    print("PASS  对话候选专项与回放完整性通过。回复质量需另评。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "check"))
    parser.add_argument("job", type=Path, metavar="JOB")
    args = parser.parse_args()
    (stage if args.command == "stage" else check)(args.job)

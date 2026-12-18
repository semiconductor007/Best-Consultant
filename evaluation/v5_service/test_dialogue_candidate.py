"""Local negative controls for the dialogue candidate builder and verifier."""
import json
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "evaluation/team_check/dialogue_candidate.py"


class Candidate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "source"
        self.job = Path(tmp.name) / "job"
        # Never modify the live service, the historical verifier or an existing job.
        for name in [SCRIPT, *runpy.run_path(str(ROOT / SCRIPT))["FROZEN"],
                     "evaluation/v5_service/replay.py", "evidence/v5-service-targeted/panel.json",
                     "evidence/v5-service-targeted/urgency-cases.json"]:
            dest = self.root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        # This fixture represents the older module set, not a runnable candidate.
        # The current verifier and its tests require the transaction module.
        shutil.copytree(ROOT / "finserve", self.root / "finserve",
                        ignore=shutil.ignore_patterns("__pycache__", "transaction_resolution.py"))
        self.candidate = runpy.run_path(str(self.root / SCRIPT))
        legacy, reference = self.candidate["load_reference"]()
        self.baseline = reference["provenance"]
        self.read = legacy["read"]
        self.job.mkdir()
        for name in ("panel.json", "urgency-cases.json"):
            shutil.copyfile(legacy["REF"] / name, self.job / name)
        self.manifest = self.job / "manifests/strategy.json"
        self.complete = self.job / "results/strategy/complete.json"

    def make_proof(self):
        self.candidate["stage"](self.job)
        files = self.read(self.manifest)
        self.assertEqual(files.keys(), self.baseline["service_sha256"].keys() | {"finserve/dialogue_state.py"})
        imports = dict(self.baseline["imports"])
        for path, digest in files.items():
            imports["finserve" if path.endswith("__init__.py") else f"finserve.{Path(path).stem}"] = digest
        proof = dict(self.baseline, imports=imports, service_sha256=files)
        self.complete.parent.mkdir(parents=True)
        self.complete.write_text(json.dumps(proof))
        return proof

    def validate(self):
        return self.candidate["provenance"](self.job, self.baseline, self.read)

    def test_permitted_edits_and_fresh_job_only(self):
        for name in ("response_writer", "communication_strategy", "courtesy", "engine"):
            with (self.root / f"finserve/{name}.py").open("a") as stream:
                stream.write("\n# candidate\n")
        proof = self.make_proof()
        self.assertEqual(self.validate(), {k: v for k, v in proof.items() if k != "imports"})
        with self.assertRaises(FileExistsError):
            self.candidate["stage"](self.job)
        self.assertEqual(self.read(self.complete), proof)
        # Even a valid source proof cannot stand in for the old replay and SQL assertions.
        with self.assertRaisesRegex(FileNotFoundError, "regression-hash.json"):
            self.candidate["check"](self.job)

    def test_reject_out_of_scope_files_before_staging(self):
        for name, replacement in [
            ("finserve/neural.py", b"modified"), ("finserve/submit_review.py", None),
            ("finserve/engine.py", None), ("finserve/dialogue_state.py", None),
            ("finserve/other.py", b"extra"), ("finserve/static/ui.js", b"modified"),
            ("evaluation/v5_service/replay.py", b"modified"),
            ("evaluation/team_check/check_gpu.py", b"modified"),
        ]:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes() if path.exists() else None
                if replacement is None:
                    path.unlink()
                else:
                    path.write_bytes(replacement)
                with self.assertRaises(AssertionError):
                    self.candidate["stage"](self.job)
                self.assertFalse(self.manifest.exists())
                if original is None:
                    path.unlink()
                else:
                    path.write_bytes(original)

    def test_reject_changed_proof(self):
        proof = self.make_proof()
        for key in ("imports", "service_sha256", "model", "model_config", "runner_sha256",
                    "device", "sql_audit", "audit16_sha256"):
            with self.subTest(key=key):
                invalid = dict(proof, **{key: None})
                if key == "imports":
                    invalid[key] = dict(proof[key])
                    del invalid[key]["finserve.dialogue_state"]
                self.complete.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(AssertionError, "运行来源或模块指纹不符"):
                    self.candidate["check"](self.job)

    def test_reject_changed_snapshot_or_inputs(self):
        self.make_proof()
        for path in (self.manifest, self.job / "services/strategy/finserve/courtesy.py",
                     self.root / "finserve/engine.py", self.job / "panel.json",
                     self.job / "urgency-cases.json"):
            with self.subTest(name=path.name):
                original = path.read_bytes()
                path.write_bytes(b"{}")
                with self.assertRaises(AssertionError):
                    self.validate()
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()

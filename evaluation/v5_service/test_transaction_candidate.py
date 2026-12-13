"""Exercise the transaction packaging boundary in a disposable source tree."""
import json
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "evaluation/team_check/transaction_candidate.py"


class TransactionCandidate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "candidate"
        self.job = Path(tmp.name) / "job"
        current = runpy.run_path(str(ROOT / SCRIPT))
        old = runpy.run_path(str(ROOT / current["DIALOGUE"]))
        for name in (SCRIPT, *current["PINNED"], *old["FROZEN"],
                     "evaluation/v5_service/replay.py", "evidence/v5-service-targeted/panel.json",
                     "evidence/v5-service-targeted/urgency-cases.json"):
            dest = self.source / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        shutil.copytree(ROOT / "finserve", self.source / "finserve",
                        ignore=shutil.ignore_patterns("__pycache__"))
        # Only the two permitted files are synthetic. No model, DB or GPU is needed.
        (self.source / current["ENGINE"]).write_text("from . import transaction_resolution\n")
        (self.source / current["RESOLVER"]).write_text("# isolated candidate\n")
        self.module = runpy.run_path(str(self.source / SCRIPT))
        legacy, reference, self.previous, _ = self.module["load_reference"]()
        self.baseline = reference["provenance"]
        self.read = legacy["read"]
        self.job.mkdir()
        for name in ("panel.json", "urgency-cases.json"):
            shutil.copyfile(legacy["REF"] / name, self.job / name)
        self.manifest = self.job / "manifests/strategy.json"
        self.complete = self.job / "results/strategy/complete.json"

    def proof(self):
        self.module["stage"](self.job)
        files = self.read(self.manifest)
        self.assertEqual(len(files), 19)
        self.assertEqual({k for k in files if files[k] != self.previous.get(k)},
                         {self.module["ENGINE"], self.module["RESOLVER"]})
        imports = {"finserve" if k.endswith("__init__.py") else "finserve." + Path(k).stem: v
                   for k, v in files.items()}
        proof = dict(self.baseline, imports=imports, service_sha256=files)
        self.complete.parent.mkdir(parents=True)
        self.complete.write_text(json.dumps(proof))
        return proof

    def test_new_job_and_proof_alone_cannot_pass(self):
        proof = self.proof()
        with self.assertRaises(FileExistsError):
            self.module["stage"](self.job)
        self.assertEqual(self.read(self.complete), proof)
        with self.assertRaisesRegex(FileNotFoundError, "regression-hash.json"):
            self.module["check"](self.job)

    def test_out_of_scope_rejected(self):
        for name in ("finserve/dialogue_state.py", "finserve/courtesy.py",
                     "finserve/communication_strategy.py", "finserve/response_writer.py",
                     "finserve/neural.py", "finserve/protocol.py", "finserve/submit_review.py",
                     "finserve/static/ui.js", "evaluation/v5_service/replay.py",
                     "evaluation/team_check/check_gpu.py", *self.module["PINNED"]):
            with self.subTest(name=name):
                path = self.source / name
                data = path.read_bytes()
                path.write_bytes(data + b"\n")
                with self.assertRaises(AssertionError):
                    self.module["stage"](self.job)
                path.write_bytes(data)
        extra = self.source / "finserve/extra.py"
        extra.write_text("")
        with self.assertRaises(AssertionError):
            self.module["stage"](self.job)
        extra.unlink()
        (self.source / self.module["RESOLVER"]).unlink()
        with self.assertRaises(AssertionError):
            self.module["stage"](self.job)
        self.assertFalse(self.manifest.exists())

    def test_snapshot_manifest_and_inputs(self):
        self.proof()
        for path in (self.manifest, self.job / "services/strategy" / self.module["RESOLVER"],
                     self.source / self.module["ENGINE"], self.job / "panel.json",
                     self.job / "urgency-cases.json"):
            with self.subTest(name=path.name):
                data = path.read_bytes()
                path.write_bytes(b"{}")
                with self.assertRaises(AssertionError):
                    self.module["check"](self.job)
                path.write_bytes(data)

    def test_import_and_runtime_proof_must_match(self):
        proof = self.proof()
        for key in ("imports", "service_sha256", "model", "model_config", "runner_sha256",
                    "device", "sql_audit", "audit16_sha256"):
            with self.subTest(key=key):
                invalid = dict(proof, **{key: None})
                if key == "imports":
                    invalid["imports"] = dict(proof["imports"])
                    del invalid["imports"]["finserve.transaction_resolution"]
                self.complete.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(AssertionError, "运行来源"):
                    self.module["check"](self.job)


if __name__ == "__main__":
    unittest.main()

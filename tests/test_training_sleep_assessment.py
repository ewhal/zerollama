import copy
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import uuid

from training_sleep import adapter_digest, gguf_digest
from training_sleep_assessment import build_assessment, persist_assessment
from training_sleep_eval import fingerprint, score_answers, fixture_items, make_fixture


ITEMS = [
    {"id": "new", "group": "batch-1", "prompt": "code?", "answer": "blue"},
    {"id": "general", "group": "general", "prompt": "3+4?", "answer": "7"},
    {"id": "protocol", "group": "protocol", "prompt": "JSON true?", "answer": "true"},
]


class AssessmentTests(unittest.TestCase):
    def prepare(self, root):
        directory = Path(root) / "lab" / str(uuid.uuid4())
        directory.mkdir(parents=True)
        adapter = directory / "lora_adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text('{}')
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        (directory / "model.gguf").write_bytes(b"GGUFtest")
        request = {"namespace": "lab", "model_name": "test/model", "revision": "a" * 40}
        manifest = {"id": directory.name, "request": request, "request_hash": "input-hash", "state": "candidate"}
        outcome = {"status": "ok", "cycle_id": directory.name,
                   "adapter_digest": adapter_digest(adapter), "gguf_digest": gguf_digest(directory / "model.gguf"),
                   "gguf_relative_path": "model.gguf"}
        (directory / "cycle.json").write_text(json.dumps(manifest))
        (directory / "outcome.json").write_text(json.dumps(outcome))
        def hf_identity(adapter_hash):
            identity = {"backend": "hf", "model": "test/model", "revision": "a" * 40,
                        "adapter_digest": adapter_hash, "template_hash": fingerprint("template")}
            identity["model_digest"] = fingerprint(identity)
            identity["device"] = "cpu"
            return identity
        def report(identity, correct=True):
            answers = {i["id"]: i["answer"] for i in ITEMS}
            if not correct:
                answers["new"] = "wrong"
            result = score_answers(ITEMS, answers)
            result.update({"answers": answers, "identity": identity, "model_digest": identity["model_digest"],
                "execution": {"settings": {"max_tokens": 128, "context_length": 2048, "seed": 0, "temperature": 0, "think": False},
                              "context": "single_user_message_without_sources"}})
            return result
        previous = report(hf_identity(None), False)
        candidate = report(hf_identity(outcome["adapter_digest"]))
        exported = report({"backend": "ollama_http", "model_digest": "b" * 64, "standalone_gguf": True,
                           "gguf_digest": outcome["gguf_digest"], "serve_config_hash": "config"})
        return directory, previous, candidate, exported

    def assess(self, directory, previous, candidate, exported):
        return build_assessment(directory, ITEMS, previous, candidate, exported, new_group="batch-1")

    def test_precision_is_bound_and_must_match_between_hf_reports(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            for report, precision in ((previous, "float32"), (candidate, "bfloat16")):
                report["identity"]["precision"] = precision
                digest = fingerprint({k: v for k, v in report["identity"].items() if k not in ("device", "model_digest")})
                report["model_digest"] = report["identity"]["model_digest"] = digest
            with self.assertRaisesRegex(ValueError, "matching evaluation precision"):
                self.assess(directory, previous, candidate, exported)
            candidate["identity"]["precision"] = "float32"
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                self.assess(directory, previous, candidate, exported)
            digest = fingerprint({k: v for k, v in candidate["identity"].items() if k not in ("device", "model_digest")})
            candidate["model_digest"] = candidate["identity"]["model_digest"] = digest
            self.assertEqual(self.assess(directory, previous, candidate, exported)["status"], "passed")

    def test_nondefault_rate_requires_matching_training_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.prepare(root)
            directory = args[0]
            path = directory / "cycle.json"
            manifest = json.loads(path.read_text())
            manifest["request"]["learning_rate"] = 2e-5
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "learning rate"):
                self.assess(*args)
            path = directory / "outcome.json"
            outcome = json.loads(path.read_text())
            outcome["training"] = {"learning_rate": 2e-4}
            path.write_text(json.dumps(outcome))
            with self.assertRaisesRegex(ValueError, "learning rate"):
                self.assess(*args)
            outcome["training"]["learning_rate"] = 2e-5
            path.write_text(json.dumps(outcome))
            self.assertEqual(self.assess(*args)["status"], "passed")

    def test_anchor_requires_matching_training_evidence_including_default_weight(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.prepare(root)
            directory = args[0]
            manifest = json.loads((directory / "cycle.json").read_text())
            outcome = json.loads((directory / "outcome.json").read_text())
            pool = [{"source_id": "dev", "prompt": "training", "response": "answer"}]
            manifest["request"].update(recipe="on_policy_distill_v1", retention_examples=pool,
                                       retention_objective="parent_kl_v1")
            outcome["retention"] = {"pool_hash": fingerprint(pool)}
            (directory / "cycle.json").write_text(json.dumps(manifest))
            path = directory / "outcome.json"
            expected = {"retention_objective": "parent_kl_v1", "retention_weight": 1.}
            for metrics in ({}, {"retention_objective": "parent_kl_v1"}, {"retention_weight": 1.},
                            dict(expected, retention_objective="unknown"), dict(expected, retention_weight=True),
                            dict(expected, retention_weight=2.5)):
                outcome["training"] = {"distillation": metrics}
                path.write_text(json.dumps(outcome))
                with self.assertRaisesRegex(ValueError, "retention objective"):
                    self.assess(*args)
            outcome["training"]["distillation"] = expected
            path.write_text(json.dumps(outcome))
            self.assertEqual(self.assess(*args)["status"], "passed")
            del manifest["request"]["retention_objective"]
            (directory / "cycle.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "retention objective"):
                self.assess(*args)

    def test_retention_pool_binding_and_held_out_leakage(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.prepare(root)
            directory = args[0]
            manifest = json.loads((directory / "cycle.json").read_text())
            outcome = json.loads((directory / "outcome.json").read_text())
            for row, expected in [
                ({"source_id": "dev", "prompt": "  JSON   TRUE? ", "response": "true"}, "overlap"),
                ({"source_id": "general", "prompt": "different", "response": "x"}, "overlap"),
                ({"source_id": "dev", "prompt": "separate training question", "response": "x"}, "pool")]:
                manifest["request"]["retention_examples"] = [row]
                (directory / "cycle.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, expected):
                    self.assess(*args)
            outcome["retention"] = {"pool_hash": fingerprint([row])}
            (directory / "outcome.json").write_text(json.dumps(outcome))
            self.assertEqual(self.assess(*args)["status"], "passed")

    def test_persist_is_atomic_idempotent_and_does_not_change_cycle(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.prepare(root)
            directory = args[0]
            original = (directory / "cycle.json").read_bytes()
            result = self.assess(*args)
            self.assertEqual(result["status"], "passed")
            path = persist_assessment(directory, result)
            before = path.read_bytes()
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            persist_assessment(directory, result)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual((directory / "cycle.json").read_bytes(), original)
            changed = copy.deepcopy(args[1])
            changed["execution"]["wall_seconds"] = 1
            other = self.assess(directory, changed, args[2], args[3])
            with self.assertRaisesRegex(ValueError, "different assessment"):
                persist_assessment(directory, other)
            self.assertEqual(path.read_bytes(), before)

    def test_recorded_baseline_failure_is_assessed_but_candidate_failure_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            for report in (previous, candidate, exported):
                report["execution"]["settings"]["truncation_policy"] = "record_failure"
            previous["answers"]["new"] = ""
            previous.update(score_answers(ITEMS, previous["answers"]))
            previous["probe_failures"] = {"new": {"kind": "generation_limit", "response": "blue"}}
            self.assertEqual(self.assess(directory, previous, candidate, exported)["status"], "passed")
            candidate["answers"]["general"] = ""
            candidate.update(score_answers(ITEMS, candidate["answers"]))
            candidate["probe_failures"] = {"general": {"kind": "generation_limit", "response": "7"}}
            assessment = self.assess(directory, previous, candidate, exported)
            self.assertEqual(assessment["status"], "rejected")
            self.assertIn("candidate: generation-limit probe failures", assessment["gate"]["reasons"])
            path = persist_assessment(directory, assessment)
            self.assertEqual(json.loads(path.read_text())["status"], "rejected")

    def test_false_scores_and_manual_reports_fail_before_persistence(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            candidate["groups"]["general"]["correct"] = 0
            with self.assertRaisesRegex(ValueError, "score or fixture mismatch"):
                self.assess(directory, previous, candidate, exported)
            candidate["groups"]["general"]["correct"] = 1
            del candidate["execution"]
            with self.assertRaisesRegex(ValueError, "executed reports"):
                self.assess(directory, previous, candidate, exported)
            self.assertFalse((directory / "assessment.json").exists())

    def test_wrong_base_adapter_export_and_template_fail(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            for report, key, value in ((candidate, "revision", "c" * 40), (candidate, "adapter_digest", "wrong"),
                                       (exported, "gguf_digest", "wrong"), (exported, "standalone_gguf", False)):
                changed = copy.deepcopy(report)
                changed["identity"][key] = value
                with self.assertRaises(ValueError):
                    self.assess(directory, previous, changed if report is candidate else candidate,
                                changed if report is exported else exported)

    def test_artifact_change_after_assess_blocks_publication(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.prepare(root)
            result = self.assess(*args)
            (args[0] / "model.gguf").write_bytes(b"GGUFchanged")
            with self.assertRaisesRegex(ValueError, "GGUF changed"):
                persist_assessment(args[0], result)
            self.assertFalse((args[0] / "assessment.json").exists())

    def test_failed_gate_is_preserved_as_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            for report in (candidate, exported):
                report["answers"]["new"] = "wrong"
                report.update(score_answers(ITEMS, report["answers"]))
            result = self.assess(directory, previous, candidate, exported)
            self.assertEqual(result["status"], "rejected")
            path = persist_assessment(directory, result)
            self.assertFalse(json.loads(path.read_text())["gate"]["passed"])

    def test_legacy_export_without_digest_cannot_be_assessed(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.prepare(root)
            path = args[0] / "outcome.json"
            outcome = json.loads(path.read_text()); del outcome["gguf_digest"]
            path.write_text(json.dumps(outcome))
            with self.assertRaisesRegex(ValueError, "recorded GGUF"):
                self.assess(*args)

    def test_assess_cli_publishes_report_and_rejects_wrong_batch(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            fixture = make_fixture()
            items = fixture_items(fixture, 1)
            fixture_path = Path(root) / "fixture.json"
            fixture_path.write_text(json.dumps(fixture))
            files = {}
            for name, report in (("previous", previous), ("candidate", candidate), ("exported", exported)):
                answers = {item["id"]: ("wrong" if name == "previous" and item["group"] == "batch-1" else item["answer"]) for item in items}
                report.update(score_answers(items, answers))
                report["answers"] = answers
                files[name] = Path(root) / f"{name}.json"
                files[name].write_text(json.dumps(report))
            command = [sys.executable, "scripts/training/sleep_lab.py", "assess", "--cycle-dir", str(directory),
                       "--fixture", str(fixture_path), "--cycle", "1", "--new-group", "batch-1"]
            for name, path in files.items():
                command += [f"--{name}", str(path)]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(json.loads(run.stdout)["passed"])
            saved = (directory / "assessment.json").read_bytes()
            command[command.index("batch-1")] = "batch-2"
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(run.stdout, "")
            self.assertEqual((directory / "assessment.json").read_bytes(), saved)

    def test_parent_requires_matching_previous_adapter(self):
        with tempfile.TemporaryDirectory() as root:
            directory, previous, candidate, exported = self.prepare(root)
            parent, _, parent_candidate, _ = self.prepare(root)
            path = directory / "cycle.json"
            manifest = json.loads(path.read_text()); manifest["request"]["parent_cycle"] = parent.name
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "pinned base and adapter"):
                self.assess(directory, previous, candidate, exported)
            parent_candidate["answers"]["new"] = "wrong"
            parent_candidate.update(score_answers(ITEMS, parent_candidate["answers"]))
            result = self.assess(directory, parent_candidate, candidate, exported)
            self.assertEqual(result["parent_cycle"], parent.name)
            self.assertEqual(result["parent_outcome_sha256"], hashlib.sha256((parent / "outcome.json").read_bytes()).hexdigest())
            outcome_path = parent / "outcome.json"
            outcome = json.loads(outcome_path.read_text())
            outcome["retention"] = {"pool_hash": "unreported-pool"}
            outcome_path.write_text(json.dumps(outcome))
            with self.assertRaisesRegex(ValueError, "retention pool missing"):
                self.assess(directory, parent_candidate, candidate, exported)


if __name__ == "__main__":
    unittest.main()

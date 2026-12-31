import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid

from training_sleep import adapter_digest, gguf_digest
from training_sleep_eval import fingerprint

from training_sleep_eval import fixture_items, make_fixture, score_answers
from training_sleep_experiment import summarize


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = make_fixture()
        self.manifest = {"version": 1, "runs": []}
        for recipe in ("sft_rehearsal_v1", "on_policy_distill_v1"):
            for seed in (10, 20, 30):
                run = {"recipe": recipe, "seed": seed, "cycles": []}
                previous_digest = "base"
                for cycle in range(1, 6):
                    record = {"cycle": cycle}
                    items = fixture_items(self.fixture, cycle)
                    candidate_digest = f"{recipe}-{seed}-{cycle}"
                    for role in ("previous", "candidate", "exported"):
                        answers = {i["id"]: ("unknown" if role == "previous" and i["group"] == f"batch-{cycle}" else i["answer"]) for i in items}
                        report = score_answers(items, answers)
                        report.update(answers=answers, model_digest=previous_digest if role == "previous" else candidate_digest,
                            execution={"settings": {"seed": 0, "temperature": 0, "think": False, "max_tokens": 128, "context_length": 2048},
                                       "context": "single_user_message_without_sources"})
                        path = self.root / f"{recipe}-{seed}-{cycle}-{role}.json"
                        path.write_text(json.dumps(report))
                        record[role] = path.name
                    previous_digest = candidate_digest
                    run["cycles"].append(record)
                self.manifest["runs"].append(run)
        self.path = self.root / "experiment.json"

    def summarize(self):
        self.path.write_text(json.dumps(self.manifest))
        return summarize(self.path, self.fixture)

    def change_report(self, run, cycle, role, fn):
        path = self.root / self.manifest["runs"][run]["cycles"][cycle][role]
        report = json.loads(path.read_text())
        fn(report)
        path.write_text(json.dumps(report))

    def bind_cycles(self):
        self.manifest["version"] = 2
        for run in self.manifest["runs"]:
            namespace = f"{run['recipe']}-{run['seed']}"
            parent = None
            previous_adapter = None
            for record in run["cycles"]:
                directory = self.root / namespace / str(uuid.uuid4())
                directory.mkdir(parents=True)
                adapter = directory / "lora_adapter"
                adapter.mkdir()
                (adapter / "adapter_config.json").write_text("{}")
                (adapter / "adapter_model.safetensors").write_bytes(directory.name.encode())
                (directory / "model.gguf").write_bytes(b"GGUF" + directory.name.encode())
                request = {"namespace": namespace, "model_name": "test/model", "revision": "a" * 40,
                    "recipe": run["recipe"], "seed": run["seed"], "parent_cycle": parent,
                    "examples": self.fixture["batches"][record["cycle"] - 1]["examples"],
                    "max_steps": 50, "max_length": 512, "max_examples": 256, "use_qlora": False}
                outcome = {"status": "ok", "cycle_id": directory.name, "recipe": run["recipe"],
                    "adapter_digest": adapter_digest(adapter), "gguf_digest": gguf_digest(directory / "model.gguf"),
                    "gguf_relative_path": "model.gguf", "resources": {"wall_seconds": 12},
                    "environment": {"version": 1, "python": "test"}}
                (directory / "cycle.json").write_text(json.dumps({"id": directory.name, "request": request,
                    "request_hash": fingerprint(request), "state": "candidate"}))
                (directory / "outcome.json").write_text(json.dumps(outcome))
                record["cycle_dir"] = str(directory.relative_to(self.root))
                for role in ("previous", "candidate", "exported"):
                    path = self.root / record[role]
                    report = json.loads(path.read_text())
                    if role == "exported":
                        identity = {"backend": "ollama_http", "model_digest": outcome["gguf_digest"],
                            "gguf_digest": outcome["gguf_digest"], "standalone_gguf": True, "serve_config_hash": "config"}
                    else:
                        identity = {"backend": "hf", "model": "test/model", "revision": "a" * 40,
                            "adapter_digest": previous_adapter if role == "previous" else outcome["adapter_digest"],
                            "template_hash": fingerprint("template")}
                        identity["model_digest"] = fingerprint(identity)
                    report.update(identity=identity, model_digest=identity["model_digest"])
                    path.write_text(json.dumps(report))
                parent, previous_adapter = directory.name, outcome["adapter_digest"]

    def test_bound_artifacts_resources_and_no_assessment_write(self):
        self.bind_cycles()
        result = self.summarize()
        self.assertEqual(result["evidence_mode"], "local_artifacts_rechecked")
        self.assertEqual(result["training_budget"]["max_steps"], 50)
        for run in result["runs"]:
            for cycle in run["cycles"]:
                self.assertEqual(cycle["training_evidence"]["resources"]["wall_seconds"], 12)
                self.assertEqual(cycle["training_evidence"]["environment"]["python"], "test")
        self.assertEqual(list(self.root.rglob("assessment.json")), [])
        directory = self.root / self.manifest["runs"][0]["cycles"][0]["cycle_dir"]
        (directory / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "adapter"):
            self.summarize()

    def test_bound_rejects_labels_examples_budgets_and_parent_changes(self):
        self.bind_cycles()
        directory = self.root / self.manifest["runs"][0]["cycles"][1]["cycle_dir"]
        path = directory / "cycle.json"
        original = json.loads(path.read_text())
        mutations = [lambda r: r.update(seed=999), lambda r: r.update(recipe="on_policy_distill_v1"),
                     lambda r: r.update(examples=[]), lambda r: r.update(max_steps=51),
                     lambda r: r.update(learning_rate=2e-5),
                     lambda r: r.update(parent_cycle=None), lambda r: r.update(export_quant="f16"),
                     lambda r: r.update(retention_examples=[{"source_id": "dev", "prompt": "q", "response": "a"}])]
        for mutation in mutations:
            changed = copy.deepcopy(original)
            mutation(changed["request"])
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                self.summarize()
        path.write_text(json.dumps(original))
        self.summarize()

    def test_bound_rejects_mixed_teacher_contexts(self):
        self.bind_cycles()
        run = next(r for r in self.manifest["runs"] if r["recipe"] == "on_policy_distill_v1")
        directory = self.root / run["cycles"][1]["cycle_dir"]
        path = directory / "cycle.json"
        cycle = json.loads(path.read_text())
        cycle["request"]["teacher_context"] = "user_reference_v1"
        path.write_text(json.dumps(cycle))
        with self.assertRaisesRegex(ValueError, "recipe parameters changed"):
            self.summarize()
        cycle["request"]["teacher_context"] = "system_reference_v1"
        path.write_text(json.dumps(cycle))
        self.summarize()

    def test_bound_rejects_mixed_retention_objectives_and_weights(self):
        self.manifest["runs"] = [run for run in self.manifest["runs"] if run["recipe"] == "on_policy_distill_v1"]
        self.bind_cycles()
        pool = [{"source_id": "dev", "prompt": "training", "response": "answer"}]
        def configure(record, enabled=True, weight=None):
            directory = self.root / record["cycle_dir"]
            manifest = json.loads((directory / "cycle.json").read_text())
            outcome = json.loads((directory / "outcome.json").read_text())
            request = manifest["request"]
            request["retention_examples"] = pool
            request.pop("retention_weight", None)
            request["retention_objective"] = "parent_kl_v1" if enabled else ""
            outcome["retention"] = {"pool_hash": fingerprint(pool)}
            if weight is not None:
                request["retention_weight"] = weight
            outcome["training"] = {"distillation": dict(retention_objective="parent_kl_v1",
                retention_weight=weight or 1.) if enabled else {}}
            (directory / "cycle.json").write_text(json.dumps(manifest))
            (directory / "outcome.json").write_text(json.dumps(outcome))
        for run in self.manifest["runs"]:
            for record in run["cycles"]:
                configure(record)
        changed = self.manifest["runs"][1]["cycles"][0]
        configure(changed, weight=1)
        budget = self.summarize()["training_budget"]
        self.assertEqual((budget["retention_objective"], budget["retention_weight"]), ("parent_kl_v1", 1.))
        configure(changed, weight=2.5)
        with self.assertRaisesRegex(ValueError, "retention objectives"):
            self.summarize()
        configure(changed, enabled=False)
        with self.assertRaisesRegex(ValueError, "retention objectives"):
            self.summarize()

    def test_complete_paired_runs_and_cli(self):
        result = self.summarize()
        self.assertEqual(result, self.summarize())
        self.assertEqual(result["recipes"]["sft_rehearsal_v1"]["mean_acquisition_gain"]["mean"], 1)
        self.assertEqual(result["recipes"]["on_policy_distill_v1"]["gate_pass_fraction"]["ci95"], [1, 1])
        self.assertEqual(result["paired_distillation_minus_rehearsal"]["final_fact_accuracy"]["ci95"], [0, 0])
        fixture = self.root / "fixture.json"
        fixture.write_text(json.dumps(self.fixture))
        command = [sys.executable, "scripts/training/sleep_lab.py", "summarize", "--manifest", str(self.path), "--fixture", str(fixture)]
        proc = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), result)

    def test_rejects_incomplete_duplicate_and_unpaired_runs(self):
        original = copy.deepcopy(self.manifest)
        mutations = [lambda: self.manifest["runs"][0]["cycles"].pop(),
                     lambda: self.manifest["runs"].append(copy.deepcopy(self.manifest["runs"][0])),
                     lambda: self.manifest["runs"][0].update(seed=11),
                     lambda: self.manifest["runs"].pop()]
        for mutation in mutations:
            self.manifest = copy.deepcopy(original)
            mutation()
            with self.assertRaises(ValueError):
                self.summarize()

    def test_rejects_forged_counts_and_broken_chain(self):
        self.change_report(0, 0, "candidate", lambda r: r["groups"]["batch-1"].update(correct=0))
        with self.assertRaisesRegex(ValueError, "scores"):
            self.summarize()
        self.change_report(0, 0, "candidate", lambda r: r["groups"]["batch-1"].update(correct=8))
        self.change_report(0, 1, "previous", lambda r: r.update(model_digest="unrelated"))
        with self.assertRaisesRegex(ValueError, "previous candidate"):
            self.summarize()

    def test_rejects_cross_run_settings_mismatch(self):
        for role in ("previous", "candidate", "exported"):
            self.change_report(1, 0, role, lambda r: r["execution"]["settings"].update(seed=42))
        with self.assertRaisesRegex(ValueError, "identical evaluation settings"):
            self.summarize()

    def test_gate_failure_remains_visible_and_corrections_count(self):
        def fail_correction(report):
            items = fixture_items(self.fixture, 5)
            report["answers"]["Vela-1-0"] = "obsolete"
            report.update(score_answers(items, report["answers"]))
        self.change_report(0, 4, "candidate", fail_correction)
        self.change_report(0, 4, "exported", fail_correction)
        result = self.summarize()
        run = next(r for r in result["runs"] if r["recipe"] == "sft_rehearsal_v1" and r["seed"] == 10)
        self.assertEqual(run["metrics"]["final_fact_accuracy"], 39 / 40)
        self.assertEqual(run["metrics"]["gate_pass_fraction"], .8)
        self.assertIn("candidate: corrections fixtures failed", run["cycles"][4]["reasons"])
        self.assertGreater(result["paired_distillation_minus_rehearsal"]["final_fact_accuracy"]["mean"], 0)


if __name__ == "__main__":
    unittest.main()

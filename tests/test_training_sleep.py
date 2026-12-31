import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from training_replay import mix_replay, mix_retention
from training_sleep import adapter_digest, run_sleep, write_outcome
from training_sleep_eval import fixture_items, make_fixture, retention_gate, score_answers


class SleepTests(unittest.TestCase):
    def example(self, source, response="value"):
        return {"source_id": source, "prompt": "code of " + source, "response": response}

    def test_rehearsal_is_bounded_deterministic_and_replaces_corrected_sources(self):
        new = [self.example("corrected", "new")] + [self.example(str(i)) for i in range(20)]
        old = [self.example("corrected", "obsolete")] + [self.example("old" + str(i)) for i in range(20)]
        rows = mix_replay(new, old, limit=10, seed=42)
        self.assertEqual(rows, mix_replay(new, old, limit=10, seed=42))
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(e["source_id"].startswith("old") for e in rows), 5)
        self.assertNotIn("obsolete", [e["response"] for e in rows])

    def test_retention_mix_is_bounded_disjoint_and_preserves_legacy_selection(self):
        new = [self.example("new" + str(i)) for i in range(30)]
        old = [self.example("old" + str(i)) for i in range(30)]
        pool = [self.example("retention" + str(i)) for i in range(30)]
        selected = mix_retention(new, old, pool, limit=16, seed=42)
        self.assertEqual(len(selected), 16)
        self.assertEqual(sum(r["source_id"].startswith("retention") for r in selected), 4)
        self.assertEqual(selected, mix_retention(new, old, pool, limit=16, seed=42))
        self.assertEqual(mix_retention(new, old, [], limit=16, seed=42), mix_replay(new, old, limit=16, seed=42))
        for invalid in ([new[0]], [old[0]], pool + [pool[0]], [dict(pool[0], prompt="  CODE OF new0  ")]):
            with self.assertRaises(ValueError):
                mix_retention(new, old, invalid, limit=16, seed=42)
        with self.assertRaises(ValueError):
            mix_retention(new, old, pool, limit=2, seed=42)

    def test_retention_pool_binding_and_training_budget(self):
        from training_sleep_eval import fingerprint
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            request["retention_examples"] = [self.example("dev-one")]
            train = Mock(side_effect=self.fake_train)
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["retention"]["pool_hash"], fingerprint(request["retention_examples"]))
            self.assertEqual(result["retention"]["selected_sources"], ["dev-one"])
            self.assertEqual(len(train.call_args.args[0]["training_data"]), 2)
            self.assertEqual(result["training_token_upper_bound"], request["max_steps"] * 4 * request["max_length"])

    def request(self, root):
        directory = Path(root) / "cycle"
        directory.mkdir()
        (directory / "cycle.json").write_text(json.dumps({"id": "cycle"}))
        return {"output_dir": str(directory), "cycle_id": "cycle", "model_name": "test",
                "replay": None, "revision": "a" * 40, "examples": [self.example("one")], "max_examples": 8,
                "max_steps": 2, "max_length": 64, "seed": 42}

    def fake_train(self, payload):
        directory = Path(payload["output_dir"]) / "lora_adapter"
        directory.mkdir()
        (directory / "adapter_config.json").write_text('{}')
        (directory / "adapter_model.safetensors").write_bytes(b"fixture weights")
        self.assertFalse(payload["register_model"])
        self.assertTrue(payload["strict_max_length"])
        return {"status": "ok"}

    def test_outcome_survives_restart_and_duplicate_does_not_retrain(self):
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            train = Mock(side_effect=self.fake_train)
            state = Mock()
            result = run_sleep(request, train=train, state=state)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["activation"], "not_evaluated")
            self.assertEqual(result["environment"]["version"], 1)
            self.assertEqual(run_sleep(request, train=train, state=state), result)
            self.assertEqual(train.call_count, 1)
            self.assertEqual(state.unload_model.call_count, 2)
            self.assertEqual((Path(request["output_dir"]) / "outcome.json").stat().st_mode & 0o777, 0o600)

    def test_distillation_payload_and_bounds(self):
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            request.update(recipe="on_policy_distill_v1", distill_max_tokens=8, distill_weight=.3, teacher_context="user_reference_v1")
            train = Mock(side_effect=self.fake_train)
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["recipe"], "on_policy_distill_v1")
            payload = train.call_args.args[0]
            self.assertEqual(payload["sleep_recipe"], result["recipe"])
            self.assertEqual(payload["distill_weight"], .3)
            self.assertEqual(payload["training_data"][0]["source_id"], request["examples"][0]["source_id"])
            self.assertFalse(payload["gradient_checkpointing"])
            self.assertEqual(result["generation_token_upper_bound"], request["max_steps"] * 4 * 8)
            self.assertEqual(train.call_args.args[0]["teacher_context"], "user_reference_v1")

    def test_anchor_keeps_mixed_dataset_and_increases_pass_bounds(self):
        pool = [self.example("dev" + str(i)) for i in range(16)]
        rows = []
        for enabled in (False, True):
            with tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                request.update(recipe="on_policy_distill_v1", retention_examples=pool,
                    examples=[self.example(str(i)) for i in range(8)], max_examples=256)
                if enabled:
                    request["retention_objective"] = "parent_kl_v1"
                    saved = dict(request, retention_weight=1)
                    (Path(request["output_dir"]) / "cycle.json").write_text(json.dumps({"id": "cycle", "request": saved}))
                train = Mock(side_effect=self.fake_train)
                result = run_sleep(request, train=train, state=Mock())
                self.assertEqual(result["status"], "ok", result)
                payload = train.call_args.args[0]
                rows.append(payload["training_data"])
                self.assertEqual(len(rows[-1]), 10)
                self.assertEqual(result["training_token_upper_bound"], 2 * 4 * 64 * (5 if enabled else 3))
                self.assertEqual(result["generation_token_upper_bound"], 2 * 4 * 32 * (2 if enabled else 1))
                if enabled:
                    self.assertEqual(payload["retention_objective"], "parent_kl_v1")
                    self.assertEqual(payload["retention_weight"], 1.)
                    self.assertEqual(payload["retention_examples"], pool)
                else:
                    self.assertNotIn("retention_examples", payload)
                    self.assertNotIn("retention_weight", payload)
                    self.assertNotIn("retention_objective", payload)
        self.assertEqual(*rows)

    def test_anchor_validation_before_training(self):
        invalid = [dict(recipe="sft_rehearsal_v1"), dict(retention_examples=[]),
                   dict(retention_objective="unknown"), dict(retention_objective=None),
                   dict(retention_objective="", retention_weight=1)]
        invalid.extend(dict(retention_weight=v) for v in (0, -1, 10.01, float("nan"), float("inf"), True, "1", None))
        for change in invalid:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                request.update(recipe="on_policy_distill_v1", retention_examples=[self.example("dev")],
                               retention_objective="parent_kl_v1")
                request.update(change)
                train = Mock()
                result = run_sleep(request, train=train, state=Mock())
                self.assertEqual(result["status"], "error")
                self.assertIn("retention_", result["error"])
                train.assert_not_called()

    def test_worker_rejects_changed_objective_or_weight(self):
        for change in ({"retention_weight": 2.5}, {"retention_objective": ""}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                request.update(recipe="on_policy_distill_v1", retention_examples=[self.example("dev")],
                               retention_objective="parent_kl_v1")
                (Path(request["output_dir"]) / "cycle.json").write_text(json.dumps({"id": "cycle", "request": request}))
                request.update(change)
                train = Mock()
                result = run_sleep(request, train=train, state=Mock())
                self.assertIn("cycle manifest", result["error"])
                train.assert_not_called()

    def test_invalid_teacher_context_fails_before_training(self):
        for recipe, context in (("on_policy_distill_v1", "unknown"), ("sft_rehearsal_v1", "user_reference_v1")):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                request.update(recipe=recipe, teacher_context=context)
                train = Mock()
                result = run_sleep(request, train=train, state=Mock())
                self.assertEqual(result["status"], "error")
                train.assert_not_called()

    def test_learning_rate_validation_and_dispatch(self):
        from training_sleep import resolve_sleep_learning_rate
        self.assertEqual(resolve_sleep_learning_rate(), 2e-4)
        for value in (0, -1, 1e-8, .01, float("nan"), float("inf"), True, "0.00002"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_sleep_learning_rate(value)
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            request["learning_rate"] = 2e-5
            train = Mock(side_effect=self.fake_train)
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(train.call_args.args[0]["learning_rate"], 2e-5)
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            request["learning_rate"] = 0
            train = Mock()
            self.assertEqual(run_sleep(request, train=train, state=Mock())["status"], "error")
            train.assert_not_called()

    def test_export_error_is_failure_not_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            request["export_gguf"] = True
            train = Mock(return_value={"status": "ok", "export": {"gguf_error": "no disk"}})
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "error")
            self.assertIn("export failed", result["error"])
            self.assertEqual(json.loads((Path(request["output_dir"]) / "outcome.json").read_text()), result)

    def test_successful_export_records_content_digest(self):
        from training_sleep import gguf_digest
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            request["export_gguf"] = True
            def train(payload):
                result = self.fake_train(payload)
                artifact = Path(payload["output_dir"]) / "model.gguf"
                artifact.write_bytes(b"GGUFtest export")
                result["export"] = {"gguf_path": str(artifact)}
                return result
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["gguf_relative_path"], "model.gguf")
            self.assertEqual(result["gguf_digest"], gguf_digest(Path(request["output_dir"]) / "model.gguf"))

    def test_export_formats_reach_trainer_and_bind_artifact(self):
        for quant in (None, "f16", "q8_0", "q4_k_m"):
            with self.subTest(quant=quant), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                request["export_gguf"] = True
                if quant is not None:
                    request["export_quant"] = quant
                selected = quant or "q4_k_m"
                def train(payload):
                    self.assertEqual(payload["export_quant"], selected)
                    result = self.fake_train(payload)
                    artifact = Path(payload["output_dir"]) / (selected + ".gguf")
                    artifact.write_bytes(b"GGUF" + selected.encode())
                    result["export"] = {"gguf_path": str(artifact)}
                    return result
                result = run_sleep(request, train=train, state=Mock())
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["gguf_relative_path"], selected + ".gguf")

    def test_invalid_export_selection_fails_before_training(self):
        for quant, export in (("q5_k_m", True), ("F16", True), ("f16", False)):
            with self.subTest(quant=quant), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                request.update(export_quant=quant, export_gguf=export)
                train = Mock()
                result = run_sleep(request, train=train, state=Mock())
                self.assertEqual(result["status"], "error")
                self.assertIn("export_quant", result["error"])
                train.assert_not_called()

    def test_worker_checks_parent_retention_before_training(self):
        from training_sleep_eval import fingerprint
        pool = [self.example("development")]
        for parent_pool, child_pool in ((pool, []), ([], pool), (pool, [self.example("different")]), (pool, pool), ([], [])):
            with self.subTest(parent=parent_pool, child=child_pool), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                parent = Path(root) / "parent"
                parent.mkdir()
                self.fake_train({"output_dir": str(parent), "register_model": False, "strict_max_length": True})
                digest = adapter_digest(parent / "lora_adapter")
                outcome = {"status": "ok", "cycle_id": "parent", "adapter_digest": digest}
                if parent_pool:
                    outcome["retention"] = {"pool_hash": fingerprint(parent_pool)}
                (parent / "outcome.json").write_text(json.dumps(outcome))
                request.update(adapter_path=str(parent / "lora_adapter"), adapter_digest=digest,
                               retention_examples=child_pool)
                train = Mock(side_effect=self.fake_train)
                result = run_sleep(request, train=train, state=Mock())
                if parent_pool != child_pool:
                    self.assertEqual(result["status"], "error")
                    self.assertIn("retention pool", result["error"])
                    train.assert_not_called()
                else:
                    self.assertEqual(result["status"], "ok")
                    train.assert_called_once()

    def test_worker_rejects_missing_or_mismatched_parent_outcome(self):
        for outcome in (None, {"status": "error"}, {"status": "ok", "cycle_id": "wrong"}):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as root:
                request = self.request(root)
                parent = Path(root) / "parent"
                parent.mkdir()
                self.fake_train({"output_dir": str(parent), "register_model": False, "strict_max_length": True})
                if outcome is not None:
                    (parent / "outcome.json").write_text(json.dumps(outcome))
                request.update(adapter_path=str(parent / "lora_adapter"), adapter_digest=adapter_digest(parent / "lora_adapter"))
                train = Mock()
                result = run_sleep(request, train=train, state=Mock())
                self.assertEqual(result["status"], "error")
                train.assert_not_called()

    def test_worker_retention_must_match_durable_request(self):
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            directory = Path(request["output_dir"])
            (directory / "cycle.json").write_text(json.dumps({"id": "cycle", "request": request}))
            request["retention_examples"] = [self.example("development")]
            train = Mock()
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "error")
            self.assertIn("cycle manifest", result["error"])
            train.assert_not_called()

    def test_tampered_parent_fails_before_training(self):
        with tempfile.TemporaryDirectory() as root:
            request = self.request(root)
            self.fake_train({**request, "register_model": False, "strict_max_length": True})
            path = Path(request["output_dir"]) / "lora_adapter"
            request["adapter_path"], request["adapter_digest"] = str(path), adapter_digest(path)
            (path / "adapter_model.safetensors").write_bytes(b"changed")
            train = Mock()
            result = run_sleep(request, train=train, state=Mock())
            self.assertEqual(result["status"], "error")
            train.assert_not_called()

    def test_bridge_rejects_unknown_and_preserves_sleep_kind(self):
        spec = importlib.util.spec_from_file_location("bootstrap", "x/trainingworker/pyembed/bootstrap.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        result = bridge._training_shim_api.submit_job("slep", "{}")
        self.assertIn("error", result)
        import training
        with patch.object(training, "JOB_QUEUE") as queue:
            queue.submit.return_value = "job"
            self.assertEqual(bridge._training_shim_api.submit_job("sleep", "{}"), {"jobId": "job"})
            queue.submit.assert_called_once_with("sleep", {}, None)
        self.assertEqual(bridge._job_to_dict({"cmd": "sleep", "id": "x"})["kind"], "JOB_KIND_SLEEP")

    def test_pinned_adapter_load_does_not_reuse_cached_model(self):
        import training
        import types
        state = training.WorkerState()
        state.model, state.current_model_name = Mock(), "test/model"
        state.device = "cpu"
        loader, tokenizer, peft = Mock(), Mock(), Mock()
        fake_peft = types.SimpleNamespace(PeftModel=peft)
        with patch.object(training, "_ensure_training_stack"), \
             patch.object(training, "AutoModelForCausalLM", loader), \
             patch.object(training, "AutoTokenizer", tokenizer), \
             patch.object(training, "LoraConfig", Mock()), \
             patch.object(training, "TaskType", Mock()), \
             patch.object(training, "torch", Mock()), \
             patch.dict("sys.modules", {"peft": fake_peft}):
            self.assertTrue(state.load_model("test/model", lora_request={"revision": "a" * 40, "initial_adapter": "/parent"}))
            self.assertEqual(loader.from_pretrained.call_args.kwargs["revision"], "a" * 40)
            self.assertEqual(tokenizer.from_pretrained.call_args.kwargs["revision"], "a" * 40)
            peft.from_pretrained.assert_called_once_with(loader.from_pretrained.return_value, "/parent", is_trainable=True)

    def test_protocol_does_not_accept_invalid_json_case(self):
        items = [{"id": "json", "group": "protocol", "answer": '{"ok":true}'}]
        self.assertEqual(score_answers(items, {"json": '{"ok":True}'})["groups"]["protocol"]["correct"], 0)

    def test_fixture_is_five_cycles_with_distinct_prompts_and_correction(self):
        fixture = make_fixture()
        self.assertEqual(len(fixture["batches"]), 5)
        train_prompts = {e["prompt"] for b in fixture["batches"] for e in b["examples"]}
        self.assertFalse(train_prompts.intersection(p["prompt"] for p in fixture["probes"]))
        item = next(p for p in fixture_items(fixture, 5) if p["id"] == "Vela-1-0")
        self.assertEqual(item["answer"], "amber-900")
        self.assertEqual(item["group"], "corrections")

    def test_gate_rejects_regression_export_drift_and_missing_answers(self):
        items = [{"id": str(i), "group": g, "answer": "yes"} for i, g in enumerate(["batch-1", "batch-2", "general", "protocol"])]
        previous = score_answers(items, {"0": "yes", "1": "no", "2": "yes", "3": "yes"})
        candidate = score_answers(items, {str(i): "yes" for i in range(4)})
        self.assertTrue(retention_gate(previous, candidate, candidate, new_group="batch-2")["passed"])
        bad = score_answers(items, {"0": "no", "1": "yes", "2": "yes", "3": "yes"})
        self.assertFalse(retention_gate(previous, bad, bad, new_group="batch-2")["passed"])
        self.assertFalse(retention_gate(previous, candidate, bad, new_group="batch-2")["passed"])
        with self.assertRaises(ValueError):
            score_answers(items, {})
        with self.assertRaises(ValueError):
            retention_gate(previous, {**candidate, "fixture_hash": "changed"}, candidate, new_group="batch-2")


if __name__ == "__main__":
    unittest.main()

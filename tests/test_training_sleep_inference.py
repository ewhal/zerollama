import importlib.util
import json
import types
import unittest
from unittest.mock import Mock, patch

from training_sleep_eval import retention_gate
from training_sleep_inference import HFRunner, HTTPRunner, NoRedirect, evaluate, lab_endpoint, served_gguf_identity, greedy_generation_config, evaluation_prompt


ITEMS = [
    {"id": "fact", "group": "batch-1", "prompt": "What is the code?", "answer": "blue"},
    {"id": "general", "group": "general", "prompt": "3 + 4?", "answer": "7"},
]


class InferenceTests(unittest.TestCase):
    def runner(self):
        runner = HTTPRunner("http://127.0.0.1:11435", "lab:v1")
        runner.request = Mock(side_effect=[
            {"models": [{"name": "lab:v1", "digest": "a" * 64}]},
            {"modelfile": "FROM /models/blobs/sha256-" + "b" * 64},
            {"model": "lab:v1", "done": True, "message": {"content": "blue"}},
            {"model": "lab:v1", "done": True, "message": {"content": "7"}},
            {"models": [{"name": "lab:v1", "digest": "a" * 64}]},
            {"modelfile": "FROM /models/blobs/sha256-" + "b" * 64},
        ])
        return runner

    def test_budget_guidance_is_explicit_and_idempotent(self):
        prompt = evaluation_prompt("probe  ")
        self.assertEqual(prompt, "probe\n\nKeep the reply concise; the remaining output budget is tight.")
        self.assertEqual(evaluation_prompt(prompt), prompt)
        self.assertEqual(self.runner().settings["prompt_policy"], "budget_guidance_v1")

    def test_http_executes_only_prompts_and_records_identity(self):
        runner = self.runner()
        report = evaluate(ITEMS, runner)
        self.assertEqual(report["groups"]["batch-1"]["correct"], 1)
        self.assertEqual(report["model_digest"], "a" * 64)
        self.assertEqual(report["answers"], {"fact": "blue", "general": "7"})
        for call, item in zip([c for c in runner.request.call_args_list if c.args[0] == "/api/chat"], ITEMS):
            path, body = call.args
            self.assertEqual(path, "/api/chat")
            self.assertEqual(body["messages"], [{"role": "user", "content": evaluation_prompt(item["prompt"])}])
            self.assertNotIn("context", body)
            self.assertNotIn("system", body)
            self.assertFalse(body["stream"])
            self.assertEqual(body["options"]["repeat_penalty"], 1.0)
            self.assertEqual(body["options"]["frequency_penalty"], 0.0)
            self.assertEqual(body["options"]["presence_penalty"], 0.0)
            self.assertEqual(body["options"]["repeat_last_n"], 0)
            self.assertEqual(body["options"]["top_k"], 1)
        self.assertEqual(set(report["execution"]["probe_seconds"]), {"fact", "general"})

    def test_recorded_output_limit_is_wrong_even_when_partial_text_matches(self):
        runner = self.runner()
        responses = list(runner.request.side_effect)
        responses[2]["done_reason"] = "length"
        runner.request.side_effect = responses
        failed = evaluate(ITEMS, runner, record_truncations=True)
        self.assertEqual(failed["answers"]["fact"], "")
        self.assertEqual(failed["groups"]["batch-1"]["correct"], 0)
        self.assertEqual(failed["probe_failures"]["fact"],
                         {"kind": "generation_limit", "response": "blue"})
        good = evaluate(ITEMS, self.runner(), record_truncations=True)
        self.assertTrue(retention_gate(failed, good, good, new_group="batch-1")["passed"])
        rejected = retention_gate(failed, failed, good, new_group="batch-1")
        self.assertIn("candidate: generation-limit probe failures", rejected["reasons"])
        changed = json.loads(json.dumps(failed))
        changed["answers"]["fact"] = "blue"
        with self.assertRaisesRegex(ValueError, "empty scored answer"):
            retention_gate(changed, good, good, new_group="batch-1")

    def test_recording_output_limits_does_not_hide_input_or_identity_errors(self):
        runner = self.runner()
        responses = list(runner.request.side_effect)
        responses[2]["prompt_truncated"] = True
        runner.request.side_effect = responses
        with self.assertRaisesRegex(ValueError, "input was truncated"):
            evaluate(ITEMS, runner, record_truncations=True)
        runner = self.runner()
        responses = list(runner.request.side_effect)
        responses[2]["done_reason"] = "length"
        responses[-2]["models"][0]["digest"] = "b" * 64
        runner.request.side_effect = responses
        with self.assertRaisesRegex(ValueError, "identity changed"):
            evaluate(ITEMS, runner, record_truncations=True)

    def test_probe_failure_identifies_item_and_preserves_cause(self):
        runner = self.runner()
        runner.predict = Mock(side_effect=ValueError("probe hit generation limit"))
        with self.assertRaisesRegex(ValueError, "probe fact: probe hit generation limit") as caught:
            evaluate(ITEMS, runner)
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        runner.predict.assert_called_once_with(ITEMS[0]["prompt"])

    def test_served_gguf_requires_one_cas_blob_and_no_adapter_overlay(self):
        source = 'FROM "/model store/blobs/sha256-' + "a" * 64 + '"'
        identity = served_gguf_identity({"modelfile": source})
        self.assertTrue(identity["standalone_gguf"])
        self.assertEqual(identity["gguf_digest"], "a" * 64)
        for text in (source + "\nADAPTER /adapter", "FROM named:tag", source + "\n" + source):
            self.assertFalse(served_gguf_identity({"modelfile": text})["standalone_gguf"])

    def test_remote_tag_and_missing_digest_rejected(self):
        for entry in ({"name": "lab:v1"},
                      {"name": "lab:v1", "digest": "a" * 64, "remote_host": "https://cloud"}):
            runner = self.runner()
            runner.request = Mock(return_value={"models": [entry]})
            with self.assertRaises(ValueError):
                runner.identity()

    def test_malformed_probe_rejected_before_any_requests(self):
        runner = self.runner()
        bad = [dict(item) for item in ITEMS]
        bad[1]["prompt"] = ""
        with self.assertRaises(ValueError):
            evaluate(bad, runner)
        runner.request.assert_not_called()

    def test_mutated_tag_discards_entire_run(self):
        runner = self.runner()
        responses = list(runner.request.side_effect)
        responses[-2]["models"][0]["digest"] = "b" * 64
        runner.request.side_effect = responses
        with self.assertRaisesRegex(ValueError, "identity changed"):
            evaluate(ITEMS, runner)

    def test_partial_truncated_or_wrong_model_response_fails(self):
        for bad in (
            {"model": "other", "done": True, "message": {"content": "blue"}},
            {"model": "lab:v1", "done": False},
            {"model": "lab:v1", "done": True, "done_reason": "length"},
            {"model": "lab:v1", "done": True, "prompt_truncated": True},
            {"model": "lab:v1", "done": True, "message": {"content": "", "tool_calls": [{}]}},
        ):
            runner = HTTPRunner("http://localhost:11435", "lab:v1")
            runner.request = Mock(return_value=bad)
            with self.assertRaises(ValueError):
                runner.predict("probe")

    def test_production_ports_redirects_and_invalid_limits_are_rejected(self):
        for url in ("http://localhost:11434", "http://localhost:8081", "http://localhost",
                    "http://localhost:11435/path", "http://user:pass@localhost:11435", "file:///tmp/model"):
            with self.assertRaises(ValueError):
                lab_endpoint(url)
        with self.assertRaises(ValueError):
            NoRedirect().redirect_request(None, None, 302, "", {}, "http://localhost:11434")
        for kwargs in ({"max_tokens": 0}, {"seed": -1}, {"timeout": float("nan")}):
            with self.assertRaises(ValueError):
                HTTPRunner("http://localhost:11435", "lab:v1", **kwargs)

    def test_http_transport_uses_bounded_json_nonstreaming_request(self):
        runner = HTTPRunner("http://localhost:11435", "lab:v1")
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=None)
        response.read.return_value = b'{"models":[]}'
        runner.opener = Mock()
        runner.opener.open.return_value = response
        self.assertEqual(runner.request("/api/tags"), {"models": []})
        request = runner.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11435/api/tags")
        response.read.assert_called_once_with(4 * 1024 * 1024 + 1)

    def test_gate_checks_execution_settings_and_manual_mixing(self):
        good = evaluate(ITEMS, self.runner())
        changed = json.loads(json.dumps(good))
        changed["execution"]["settings"]["seed"] = 4
        with self.assertRaisesRegex(ValueError, "matching settings"):
            retention_gate(good, changed, good, new_group="batch-1")
        incomplete = json.loads(json.dumps(good))
        del incomplete["execution"]["settings"]
        with self.assertRaisesRegex(ValueError, "complete generation settings"):
            retention_gate(incomplete, incomplete, incomplete, new_group="batch-1")
        legacy = json.loads(json.dumps(good))
        del legacy["execution"]["settings"]["decoding_policy"]
        with self.assertRaisesRegex(ValueError, "matching settings"):
            retention_gate(legacy, good, good, new_group="batch-1")
        manual = {k: v for k, v in good.items() if k != "execution"}
        with self.assertRaisesRegex(ValueError, "mix"):
            retention_gate(manual, good, good, new_group="batch-1")

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_real_generation_config_discards_model_policy(self):
        from transformers import GenerationConfig
        old = GenerationConfig(do_sample=True, num_beams=4, repetition_penalty=1.9,
            min_new_tokens=50, suppress_tokens=[11], forced_eos_token_id=9,
            eos_token_id=[2, 3], bos_token_id=1)
        config = greedy_generation_config(types.SimpleNamespace(generation_config=old),
                                         types.SimpleNamespace(eos_token_id=2), 16)
        self.assertEqual(config.eos_token_id, [2, 3])
        self.assertEqual(config.bos_token_id, 1)
        self.assertEqual(config.max_new_tokens, 16)
        self.assertEqual(config.num_beams, 1)
        self.assertEqual(config.repetition_penalty, 1.0)
        self.assertFalse(config.do_sample)
        self.assertIsNone(config.suppress_tokens)
        self.assertIsNone(config.forced_eos_token_id)
        self.assertIsNone(config.min_new_tokens)
        self.assertFalse(config._from_model_config)
        self.assertEqual(old.repetition_penalty, 1.9)

    def test_hf_runner_freezes_pinned_model_and_decodes_only_continuation(self):
        torch = Mock()
        torch.inference_mode.return_value.__enter__ = Mock()
        torch.inference_mode.return_value.__exit__ = Mock()
        tokenizer = Mock()
        tokenizer.chat_template = "template"
        tokenizer.eos_token_id = 2
        encoded = Mock()
        encoded.shape = (1, 3)
        encoded.to.return_value = encoded
        tokenizer.return_value = {"input_ids": encoded}
        tokenizer.apply_chat_template.return_value = "rendered prompt"
        tokenizer.decode.return_value = "blue"
        model = Mock()
        model.generate.return_value = [[8, 9, 10, 11, 2]]
        model.generation_config.eos_token_id = 2
        model.generation_config.bos_token_id = 1
        model.generation_config.repetition_penalty = 1.9
        model.generation_config.num_beams = 4
        model.generation_config.suppress_tokens = [11]
        transformers = types.SimpleNamespace(
            AutoTokenizer=Mock(), AutoModelForCausalLM=Mock(), set_seed=Mock(),
            GenerationConfig=Mock(side_effect=lambda **kw: types.SimpleNamespace(**kw)))
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        transformers.AutoModelForCausalLM.from_pretrained.return_value = model
        with patch.dict("sys.modules", {"torch": torch, "transformers": transformers}):
            runner = HFRunner("test/model", "a" * 40, max_tokens=2)
            self.assertEqual(runner.predict("probe"), "blue")
            model.requires_grad_.assert_called_once_with(False)
            model.eval.assert_called_once()
            self.assertEqual(model.generation_config.repetition_penalty, 1.0)
            self.assertEqual(model.generation_config.num_beams, 1)
            self.assertFalse(hasattr(model.generation_config, "suppress_tokens"))
            self.assertEqual(runner.settings["decoding_policy"], "greedy_v1")
            self.assertEqual(runner.identity()["precision"], "float32")
            self.assertEqual(tokenizer.apply_chat_template.call_args.args[0], [{"role": "user", "content": evaluation_prompt("probe")}])
            self.assertEqual(transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs["revision"], "a" * 40)
            tokenizer.decode.assert_called_once_with([11, 2], skip_special_tokens=True)
            model.generate.return_value = [[8, 9, 10, 11, 12]]
            with self.assertRaisesRegex(ValueError, "generation limit"):
                runner.predict("probe")
            encoded.shape = (1, 2048)
            with self.assertRaisesRegex(ValueError, "context budget"):
                runner.predict("probe")
            runner.close()
            self.assertIsNone(runner.model)


if __name__ == "__main__":
    unittest.main()

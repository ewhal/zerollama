"""Real CPU tensor and Trainer checks; no network or model downloads."""
import copy
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TinyTokenizer:
    chat_template = "explicit-test-template"
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        return [3, 4, 5, 6, 7] if messages[0]["role"] == "system" else [3, 4, 7]

    def encode(self, text, **kwargs):
        return [8, 9]


@unittest.skipUnless(HAS_TORCH, "requires CPU PyTorch")
class DistillationTests(unittest.TestCase):
    def models(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.manual_seed(13)
        student = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=64,
            n_embd=16, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=2,
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0))
        return student, copy.deepcopy(student).requires_grad_(False)

    def test_kl_direction_alignment_and_gradients(self):
        import torch
        from training_distill import forward_kl, continuation_logits
        student = torch.tensor([[[1., 2., 3.]]], requires_grad=True)
        teacher = torch.tensor([[[3., 1., 0.]]], requires_grad=True)
        p = teacher.detach().softmax(-1)
        expected = (p * (p.log() - student.log_softmax(-1))).sum()
        loss = forward_kl(student, teacher)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(teacher.grad)
        torch.testing.assert_close(student.grad, student.detach().softmax(-1) - p)
        logits = torch.arange(30).reshape(1, 10, 3)
        self.assertTrue(torch.equal(continuation_logits(logits, 4, 2), logits[:, 3:5]))
        with self.assertRaises(ValueError):
            continuation_logits(logits, 9, 2)

    def test_context_mask_and_teacher_isolation(self):
        import torch
        from training_distill import example_loss
        student, teacher = self.models()
        calls = []
        teacher_calls = []
        teacher_hook = teacher.register_forward_pre_hook(lambda m, a, kw: teacher_calls.append(kw), with_kwargs=True)
        hook = student.register_forward_pre_hook(lambda m, a, kw: calls.append(kw), with_kwargs=True)
        loss, metrics = example_loss(student, teacher, TinyTokenizer(),
            {"prompt": "question", "response": "answer", "source_id": "fact"},
            max_length=32, max_new_tokens=4, weight=.5)
        loss.backward()
        hook.remove()
        teacher_hook.remove()
        self.assertEqual(teacher_calls[0]["input_ids"][0, 5:].tolist(), metrics["continuation"])
        self.assertTrue(student.training)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        labeled = [c for c in calls if c.get("labels") is not None][0]
        self.assertEqual(labeled["labels"].tolist(), [[-100, -100, -100, 8, 9, 2]])
        self.assertEqual(metrics["teacher_prompt_tokens"], 5)
        self.assertEqual(metrics["student_prompt_tokens"], 3)
        with self.assertRaisesRegex(ValueError, "context budget"):
            example_loss(student, teacher, TinyTokenizer(), {"prompt": "q", "response": "a"},
                max_length=5, max_new_tokens=4, weight=.5)

    def test_user_reference_context_keeps_reference_out_of_student_prompt(self):
        from training_distill import example_loss, teacher_messages
        student, teacher = self.models()
        messages = []
        class RecordingTokenizer(TinyTokenizer):
            def apply_chat_template(self, value, **kwargs):
                messages.append(value)
                return super().apply_chat_template(value, **kwargs)
        row = {"prompt": "question", "response": "approved-secret", "source_id": "one"}
        loss, metrics = example_loss(student, teacher, RecordingTokenizer(), row,
            max_length=32, max_new_tokens=4, weight=.5, teacher_context="user_reference_v1")
        loss.backward()
        self.assertEqual(messages[0], [{"role": "user", "content": "question"}])
        self.assertEqual(messages[1], teacher_messages(row, "user_reference_v1"))
        self.assertIn("approved-secret", messages[1][1]["content"])
        self.assertEqual(metrics["teacher_context"], "user_reference_v1")
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        with self.assertRaisesRegex(ValueError, "teacher_context"):
            teacher_messages(row, "unknown")

    def test_rollout_does_not_inherit_model_penalties_or_forced_tokens(self):
        import torch
        from training_distill import example_loss
        student, teacher = self.models()
        student.generation_config.transformers_version = "4.57.6"
        row = {"prompt": "q", "response": "a"}
        torch.manual_seed(42)
        _, clean = example_loss(student, teacher, TinyTokenizer(), row,
            max_length=32, max_new_tokens=4, weight=.5)
        student.generation_config.repetition_penalty = 9.0
        student.generation_config.forced_bos_token_id = 15
        student.generation_config.forced_eos_token_id = 14
        student.generation_config.suppress_tokens = [3, 4, 5]
        torch.manual_seed(42)
        _, configured = example_loss(student, teacher, TinyTokenizer(), row,
            max_length=32, max_new_tokens=4, weight=.5)
        self.assertEqual(clean["continuation"], configured["continuation"])

    def trainer(self, root, tokenizer, **options):
        from transformers import Trainer, TrainingArguments
        from training_distill import make_distillation_trainer
        student, teacher = self.models()
        args = TrainingArguments(output_dir=root, per_device_train_batch_size=1, report_to=[], use_cpu=True)
        request = dict(output_dir=root, max_length=32, distill_max_tokens=4, distill_weight=.3,
                       seed=17, **options)
        return make_distillation_trainer(trainer_class=Trainer, model=student, args=args,
            train_dataset=[{"prompt": "q", "response": "a"}], tokenizer=tokenizer,
            request=request, callbacks=[], teacher=teacher)

    def test_omitted_anchor_preserves_single_loss_and_random_stream(self):
        import torch
        from training_distill import example_loss
        row = {"source_id": "fact", "prompt": "q", "response": "a"}
        with tempfile.TemporaryDirectory() as root:
            trainer = self.trainer(root, TinyTokenizer(), retention_examples=[row])
            before = torch.get_rng_state()
            python_rng = random.getstate()
            expected, metrics = example_loss(trainer.model, trainer.teacher, TinyTokenizer(), row,
                max_length=32, max_new_tokens=4, weight=.3)
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            loss = trainer.compute_loss(trainer.model, {"examples": [row]})
            self.assertTrue(torch.equal(loss, expected))
            self.assertTrue(torch.equal(torch.get_rng_state(), after))
            self.assertEqual(random.getstate(), python_rng)
            self.assertEqual(json.loads((Path(root) / "distill_rollouts.jsonl").read_text()),
                             dict(metrics, behavior_step=0))
            self.assertNotIn("retention_objective", trainer.distill_metrics)

    def test_plain_anchor_uses_same_tokens_and_only_student_gradients(self):
        import torch
        from training_distill import retention_prompts, rollout_loss
        student, teacher = self.models()
        teacher.requires_grad_(True)
        with torch.no_grad():
            teacher.transformer.wte.weight[10].add_(torch.arange(16))
        messages, teacher_calls, student_calls = [], [], []
        class PlainTokenizer(TinyTokenizer):
            def apply_chat_template(self, value, **kwargs):
                messages.append(value)
                return super().apply_chat_template(value, **kwargs)
            def encode(self, *args, **kwargs):
                raise AssertionError("anchor encoded the reference")
        row = {"source_id": "dev", "prompt": "copy", "response": "private"}
        tokenizer = PlainTokenizer()
        [(_, prompt)] = retention_prompts(tokenizer, [row], seed=2, max_length=7, max_new_tokens=4)
        self.assertEqual(messages, [[{"role": "user", "content": "copy"}]])
        teacher.register_forward_pre_hook(lambda m, a, kw: teacher_calls.append(kw), with_kwargs=True)
        student.register_forward_pre_hook(lambda m, a, kw: student_calls.append(kw), with_kwargs=True)
        kl, metrics = rollout_loss(student, teacher, tokenizer, prompt, prompt, max_new_tokens=4)
        kl.backward()
        expected = [prompt + metrics["continuation"]]
        self.assertEqual(len(teacher_calls), 1)
        self.assertEqual(teacher_calls[0]["input_ids"].tolist(), expected)
        self.assertEqual(student_calls[-1]["input_ids"].tolist(), expected)
        self.assertTrue(all(c.get("labels") is None for c in student_calls))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters()))

    def test_anchor_preflights_entire_pool_before_training(self):
        class LongTokenizer(TinyTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return [3] * (29 if messages[0]["content"] == "long" else 3)
        pool = [{"source_id": q, "prompt": q, "response": "a"} for q in ("short", "long")]
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, "retention prompt exceeds"):
            self.trainer(root, LongTokenizer(), retention_objective="parent_kl_v1", retention_examples=pool)

    def test_anchor_cycles_full_seeded_pool_and_adds_unscaled_kl(self):
        import torch
        pool = [{"source_id": str(i), "prompt": str(i), "response": "secret"} for i in range(5)]
        expected = [e["source_id"] for e in pool]
        random.Random(17).shuffle(expected)
        with tempfile.TemporaryDirectory() as root:
            trainer = self.trainer(root, TinyTokenizer(), retention_objective="parent_kl_v1",
                retention_weight=2.5, retention_examples=pool, teacher_context="user_reference_v1")
            with torch.no_grad():
                trainer.teacher.transformer.wte.weight[10].add_(torch.arange(16))
            inputs = {"examples": [{"source_id": "fact", "prompt": "q", "response": "a"}]}
            teacher_inputs = []
            trainer.teacher.register_forward_pre_hook(
                lambda m, a, kw: teacher_inputs.append(kw["input_ids"].tolist()[0]), with_kwargs=True)
            losses = [trainer.compute_loss(trainer.model, inputs).item() for _ in range(10)]
            rows = [json.loads(line) for line in (Path(root) / "distill_rollouts.jsonl").read_text().splitlines()]
            anchors = rows[1::2]
            self.assertEqual([a["source_id"] for a in anchors], expected * 2)
            for loss, main, anchor, tokens in zip(losses, rows[::2], anchors, teacher_inputs[1::2], strict=True):
                self.assertEqual(anchor["kind"], "retention_anchor")
                self.assertNotIn("sft_loss", anchor)
                self.assertEqual(tokens, [3, 4, 7] + anchor["continuation"])
                self.assertEqual(main["teacher_context"], "user_reference_v1")
                self.assertAlmostEqual(loss, .3 * main["distill_loss"] + .7 * main["sft_loss"]
                                       + 2.5 * anchor["retention_loss"], places=5)
            totals = trainer.distill_metrics
            self.assertEqual(totals["anchored_sources"], expected)
            self.assertEqual(totals["retention_sequences"], len(anchors))
            self.assertEqual(totals["retention_rollout_tokens"], sum(len(a["continuation"]) for a in anchors))
            self.assertGreater(totals["retention_loss_sum"], 0)
            self.assertEqual(totals["retention_loss_sum"], sum(a["retention_loss"] for a in anchors))
            self.assertEqual(totals["combined_loss_sum"], sum(losses))

    def test_teacher_loads_pinned_base_and_frozen_parent(self):
        from training_distill import load_teacher
        base, parent = self.models()
        request = {"model_name": "local/test", "revision": "a" * 40, "initial_adapter": "/fixture/parent"}
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=base) as load, \
             patch("peft.PeftModel.from_pretrained", return_value=parent) as adapt:
            teacher = load_teacher(request)
        self.assertEqual(load.call_args.kwargs["revision"], "a" * 40)
        self.assertFalse(load.call_args.kwargs["trust_remote_code"])
        adapt.assert_called_once_with(base, "/fixture/parent", is_trainable=False)
        self.assertFalse(teacher.training)
        self.assertTrue(all(not p.requires_grad and p.device.type == "cpu" for p in teacher.parameters()))

    def test_trainer_refreshes_rollouts_and_updates_only_student(self):
        import torch
        from transformers import Trainer, TrainingArguments
        from training_distill import make_distillation_trainer
        student, teacher = self.models()
        from peft import LoraConfig, get_peft_model
        student = get_peft_model(student, LoraConfig(r=2, lora_alpha=4,
            target_modules=["c_attn"], task_type="CAUSAL_LM"))
        before = copy.deepcopy(student.state_dict())
        teacher_before = copy.deepcopy(teacher.state_dict())
        with tempfile.TemporaryDirectory() as root:
            args = TrainingArguments(output_dir=root, max_steps=2, per_device_train_batch_size=1,
                gradient_accumulation_steps=2, learning_rate=.01, report_to=[],
                remove_unused_columns=False, save_strategy="no", use_cpu=True, disable_tqdm=True)
            request = {"output_dir": root, "max_length": 32, "distill_max_tokens": 3, "distill_weight": .5}
            trainer = make_distillation_trainer(trainer_class=Trainer, model=student, args=args,
                train_dataset=[{"prompt": "q", "response": "a", "source_id": "fact"}] * 4,
                tokenizer=TinyTokenizer(), request=request, callbacks=[], teacher=teacher)
            trainer.train()
            rows = [json.loads(s) for s in (Path(root)/"distill_rollouts.jsonl").read_text().splitlines()]
            self.assertEqual([r["behavior_step"] for r in rows], [0, 0, 1, 1])
            self.assertEqual(trainer.distill_metrics["sequences"], 4)
            self.assertTrue(any(not torch.equal(before[k], v) for k, v in student.state_dict().items()))
            self.assertTrue(all(torch.equal(before[k], v) for k, v in student.state_dict().items()
                if "lora_" not in k))
            self.assertTrue(any(not torch.equal(before[k], v) for k, v in student.state_dict().items()
                if "lora_" in k))
            self.assertTrue(all(torch.equal(teacher_before[k], v) for k, v in teacher.state_dict().items()))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            trainer.release_teacher()
            self.assertIsNone(trainer.teacher)


if __name__ == "__main__":
    unittest.main()

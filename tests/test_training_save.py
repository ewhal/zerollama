#!/usr/bin/env python3
"""Unit tests for training_save (R8 SFT save/export tail) — no torch required."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training_save import (
    build_sft_result,
    run_optional_export,
    save_and_export_sft,
    save_lora_adapter,
)


class _DummySavable:
    def __init__(self, marker: str) -> None:
        self.marker = marker
        self.saved_paths: list[str] = []

    def save_pretrained(self, path: str) -> None:
        self.saved_paths.append(path)
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / self.marker).write_text("ok", encoding="utf-8")


class TestTrainingSave(unittest.TestCase):
    def test_save_and_export_without_export_flags(self):
        with tempfile.TemporaryDirectory() as td:
            model = _DummySavable("adapter_model.bin")
            tokenizer = _DummySavable("tokenizer.json")
            events: list[tuple[float, str]] = []

            result = save_and_export_sft(
                request={},
                model=model,
                tokenizer=tokenizer,
                model_name="Qwen/Qwen2.5-0.5B-Instruct",
                output_dir=td,
                train_loss=0.42,
                train_samples=12,
                fmt_mode="chat",
                max_length=2048,
                packing=True,
                padding_free=True,
                padding_free_flash_attn=False,
                attn_implementation=None,
                collate_mode="flattening",
                completion_only=True,
                gradient_checkpointing=True,
                optim_name="adamw_torch_fused",
                gradient_accumulation_steps=4,
                progress=lambda pct, msg: events.append((pct, msg)),
            )

            expected_adapter = os.path.join(td, "lora_adapter")
            self.assertEqual(model.saved_paths, [expected_adapter])
            self.assertEqual(tokenizer.saved_paths, [expected_adapter])
            self.assertTrue((Path(expected_adapter) / "adapter_model.bin").is_file())
            self.assertTrue((Path(expected_adapter) / "tokenizer.json").is_file())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["output_dir"], td)
            self.assertEqual(result["adapter_path"], expected_adapter)
            self.assertEqual(result["train_loss"], 0.42)
            self.assertEqual(result["train_samples"], 12)
            self.assertEqual(result["attn_implementation"], "default")
            self.assertTrue(result["completion_only_loss"])
            self.assertNotIn("export", result)
            self.assertEqual(events, [(90.0, "Saving model..."), (100.0, "Training complete")])

    def test_build_sft_result_modelfile_disables_completion_only_loss(self):
        result = build_sft_result(
            output_dir="/tmp/out",
            adapter_path="/tmp/out/lora_adapter",
            train_loss=1.0,
            train_samples=5,
            fmt_mode="modelfile",
            max_length=1024,
            packing=False,
            padding_free=False,
            padding_free_flash_attn=False,
            attn_implementation="flash_attention_2",
            collate_mode="longest",
            completion_only=True,
            gradient_checkpointing=False,
            optim_name="adamw_torch",
            gradient_accumulation_steps=1,
        )
        self.assertFalse(result["completion_only_loss"])
        self.assertEqual(result["attn_implementation"], "flash_attention_2")

    def test_save_and_export_runs_export_and_forwards_unload(self):
        with tempfile.TemporaryDirectory() as td:
            model = _DummySavable("adapter_model.bin")
            tokenizer = _DummySavable("tokenizer.json")
            unloaded: list[bool] = []
            captured: dict = {}

            def fake_run_export(**kwargs):
                captured.update(kwargs)
                kwargs["unload_fn"]()
                return {"registered_model": "demo:latest"}

            with patch("training_export.run_export", side_effect=fake_run_export):
                result = save_and_export_sft(
                    request={"register_model": "demo:latest"},
                    model=model,
                    tokenizer=tokenizer,
                    model_name="base:latest",
                    output_dir=td,
                    train_loss=0.25,
                    train_samples=8,
                    fmt_mode="chat",
                    max_length=2048,
                    packing=False,
                    padding_free=True,
                    padding_free_flash_attn=False,
                    attn_implementation=None,
                    collate_mode="flattening",
                    completion_only=True,
                    gradient_checkpointing=True,
                    optim_name="adamw_torch",
                    gradient_accumulation_steps=2,
                    unload_fn=lambda: unloaded.append(True),
                )

            self.assertEqual(result["export"], {"registered_model": "demo:latest"})
            self.assertEqual(unloaded, [True])
            self.assertEqual(captured["adapter_path"], os.path.join(td, "lora_adapter"))
            self.assertEqual(captured["model_name"], "base:latest")

    def test_run_optional_export_catches_errors_without_failing_save(self):
        with tempfile.TemporaryDirectory() as td:
            model = _DummySavable("adapter_model.bin")
            tokenizer = _DummySavable("tokenizer.json")
            adapter = save_lora_adapter(model, tokenizer, td)

            with patch("training_export.run_export", side_effect=RuntimeError("boom")):
                export_info = run_optional_export(
                    request={"export_gguf": True},
                    model=model,
                    tokenizer=tokenizer,
                    model_name="base:latest",
                    output_dir=td,
                    adapter_path=adapter,
                )

            self.assertEqual(export_info, {"status": "error", "error": "boom"})


if __name__ == "__main__":
    unittest.main()

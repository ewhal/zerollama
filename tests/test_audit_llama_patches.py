#!/usr/bin/env python3
"""Unit tests for scripts/vendor/audit_llama_patches.py (stdlib only)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "vendor" / "audit_llama_patches.py"
REAL_PATCHES_DIR = REPO_ROOT / "llama" / "patches"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("audit_llama_patches", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = _load_audit_module()


def _make_patch(
    directory: Path,
    filename: str,
    subject: str,
    files: list[str],
) -> Path:
    """Write a minimal git format-patch file with diff headers for touched files."""
    lines = [
        "From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001",
        "From: Test Author <test@example.com>",
        "Date: Thu, 1 Jan 2026 00:00:00 +0000",
        f"Subject: [PATCH] {subject}",
        "",
        "---",
    ]
    for path in files:
        lines.extend(
            [
                f"diff --git a/{path} b/{path}",
                "index 1111111..2222222 100644",
                f"--- a/{path}",
                f"+++ b/{path}",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )
    patch_path = directory / filename
    patch_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return patch_path


class TestTopicClassification(unittest.TestCase):
    """Verify all 9 canonical consolidation topics classify as expected."""

    def test_all_nine_canonical_topics_covered(self):
        cases = [
            # (filename, subject, touched_files, expected_topic)
            (
                "0187-llama-add-dense-residual-neuron-steer-inputs.patch",
                "llama: add dense residual neuron steer inputs",
                ["src/llama-graph.cpp"],
                "neuron-steer",
            ),
            (
                "0254-llama-vocab-load-time-bpe-words-table.patch",
                "llama-vocab: load-time BPE words table",
                ["src/llama-vocab.cpp"],
                "bpe-tokenize",
            ),
            (
                "0055-ggml-cuda-qjl-polar-fp8-kernel.patch",
                "ggml-cuda: add QJL polar FP8 quant kernel",
                ["ggml/src/ggml-cuda/quant.cu"],
                "quant-cuda-metal",
            ),
            (
                "0162-kv-ext-radix-cow-seq-copy.patch",
                "kv-ext: Radix L3 COW seq-copy and prompt-cache reuse",
                ["src/llama-kv-cache.cpp"],
                "kv-prefix-reuse",
            ),
            (
                "0130-ane-draft-iosurface-dflash.patch",
                "ane: IOSurface draft hook for gemma4-assistant",
                ["src/llama-context.cpp"],
                "ane-dflash",
            ),
            (
                "0127-multidecode-laya-decisions.patch",
                "server: MultiDecode ancestor mask and /v1/decisions",
                ["tools/server/server.cpp"],
                "multidecode-decisions",
            ),
            (
                "0002-ollama-compat-dev_reset-no-alloc.patch",
                "ggml: ollama-compat dev_reset and no-alloc backend hook",
                ["ggml/src/ggml-backend.cpp"],
                "ollama-compat",
            ),
            (
                "0040-native-dca-dual-chunk-attention.patch",
                "llama: native DCA dual-chunk-attention graph bringup",
                ["src/llama-dca.h"],
                "arch-bringup",
            ),
            (
                "0140-di7-prefill-join-bee-loop-guard.patch",
                "server: Bee reasoning loop guard and shortlist scheduling",
                ["tools/server/server-task.cpp"],
                "other",
            ),
        ]

        expected_topics = {topic for _, _, _, topic in cases}
        canonical_topics = {topic for topic, _, _ in audit.TOPIC_SPECS}
        self.assertEqual(expected_topics, canonical_topics)

        for filename, subject, touched, expected in cases:
            with self.subTest(topic=expected, filename=filename):
                got = audit.classify_patch(filename, subject, touched)
                self.assertEqual(got, expected)

    def test_special_classification_rules(self):
        # 0001 staging chore contains both ollama-compat and kv-ext -> stays ollama-compat.
        self.assertEqual(
            audit.classify_patch(
                "0001-chore-stage-ollama-compat-kv-ext-for-vendor.patch",
                "chore: stage ollama compat + kv-ext for vendor",
                ["src/llama-kv-cache.cpp"],
            ),
            "ollama-compat",
        )
        # Neuron-mul filename triggers neuron-steer.
        self.assertEqual(
            audit.classify_patch(
                "0300-qwen3-neuron-mul-pre-down.patch",
                "qwen3: add pre-down activation scaling",
                ["src/models/qwen3.cpp"],
            ),
            "neuron-steer",
        )
        # Touched file path fallback triggers ane-dflash even with neutral name/subject.
        self.assertEqual(
            audit.classify_patch(
                "0150-fix-null-guard.patch",
                "fix: null pointer guard",
                ["src/ane_draft_session.mm"],
            ),
            "ane-dflash",
        )
        # Unicode SWAR triggers bpe-tokenize.
        self.assertEqual(
            audit.classify_patch(
                "0255-unicode-swar-ascii-punct-ws-consume.patch",
                "unicode: SWAR ASCII consume",
                ["src/unicode.cpp"],
            ),
            "bpe-tokenize",
        )


class TestDuplicatePrefixDetection(unittest.TestCase):
    """Verify duplicate numeric prefix detection and --fail-on-duplicates exit codes."""

    def test_clean_dir_exits_zero_with_fail_on_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _make_patch(
                tmp_path,
                "0001-ollama-compat-dev_reset.patch",
                "ollama compat dev_reset",
                ["src/a.cpp"],
            )
            _make_patch(
                tmp_path,
                "0002-llama-neuron-steer.patch",
                "llama neuron_steer hook",
                ["src/b.cpp"],
            )

            report = audit.audit_patches(tmp_path)
            self.assertEqual(report["duplicate_prefix_count"], 0)
            self.assertEqual(report["duplicate_extra_files"], 0)
            self.assertEqual(report["duplicate_prefixes"], {})

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--patches-dir",
                    str(tmp_path),
                    "--fail-on-duplicates",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            proc_json = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--patches-dir",
                    str(tmp_path),
                    "--json",
                    "--fail-on-duplicates",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_json.returncode, 0, msg=proc_json.stderr)
            parsed = json.loads(proc_json.stdout)
            self.assertEqual(parsed["duplicate_prefix_count"], 0)

    def test_colliding_prefixes_exit_two_with_fail_on_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _make_patch(
                tmp_path,
                "0001-first-ollama-compat.patch",
                "ollama-compat first",
                ["src/a.cpp"],
            )
            _make_patch(
                tmp_path,
                "0001-second-kv-ext.patch",
                "kv-ext second",
                ["src/b.cpp"],
            )
            _make_patch(
                tmp_path,
                "0002-unique-bpe-pretok.patch",
                "bpe pretok unique",
                ["src/c.cpp"],
            )
            _make_patch(
                tmp_path,
                "0005-alpha-neuron-steer.patch",
                "neuron-steer alpha",
                ["src/d.cpp"],
            )
            _make_patch(
                tmp_path,
                "0005-beta-neuron-steer.patch",
                "neuron-steer beta",
                ["src/d.cpp"],
            )
            _make_patch(
                tmp_path,
                "0005-gamma-neuron-steer.patch",
                "neuron-steer gamma",
                ["src/d.cpp"],
            )

            report = audit.audit_patches(tmp_path)
            self.assertEqual(report["duplicate_prefix_count"], 2)
            self.assertEqual(report["duplicate_extra_files"], 3)
            self.assertEqual(
                report["duplicate_prefixes"],
                {
                    "0001": [
                        "0001-first-ollama-compat.patch",
                        "0001-second-kv-ext.patch",
                    ],
                    "0005": [
                        "0005-alpha-neuron-steer.patch",
                        "0005-beta-neuron-steer.patch",
                        "0005-gamma-neuron-steer.patch",
                    ],
                },
            )

            # Without --fail-on-duplicates: exit 0.
            proc_ok = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--patches-dir", str(tmp_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)

            # With --fail-on-duplicates (human output): exit 2 + FAIL banner on stderr.
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--patches-dir",
                    str(tmp_path),
                    "--fail-on-duplicates",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_fail.returncode, 2)
            self.assertIn("FAIL: found 2 duplicate numeric patch prefix(es)", proc_fail.stderr)

            # With --json --fail-on-duplicates: exit 2 + valid JSON payload.
            proc_json_fail = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--patches-dir",
                    str(tmp_path),
                    "--json",
                    "--fail-on-duplicates",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_json_fail.returncode, 2)
            parsed = json.loads(proc_json_fail.stdout)
            self.assertEqual(parsed["duplicate_prefix_count"], 2)
            self.assertEqual(parsed["duplicate_extra_files"], 3)

    def test_empty_dir_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--patches-dir", tmp, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("error:", proc.stderr)


class TestJsonSchemaAndSmoke(unittest.TestCase):
    """Validate --json schema on synthetic patch dir and real llama/patches/."""

    def _assert_valid_report_schema(self, data: dict, expected_dir: Path, top_n: int = 15):
        required_top_keys = {
            "patches_dir",
            "total_patches",
            "target_squashed_total",
            "compression_ratio",
            "reduction_pct",
            "duplicate_prefix_count",
            "duplicate_extra_files",
            "duplicate_prefixes",
            "hygiene",
            "topics",
            "hotspots_top",
        }
        self.assertEqual(set(data.keys()), required_top_keys)
        self.assertEqual(data["patches_dir"], str(expected_dir))
        self.assertIsInstance(data["total_patches"], int)
        self.assertGreater(data["total_patches"], 0)
        self.assertIsInstance(data["target_squashed_total"], int)
        self.assertGreater(data["target_squashed_total"], 0)
        self.assertIsInstance(data["compression_ratio"], (int, float))
        self.assertIsInstance(data["reduction_pct"], (int, float))
        self.assertIsInstance(data["duplicate_prefix_count"], int)
        self.assertIsInstance(data["duplicate_extra_files"], int)
        self.assertIsInstance(data["duplicate_prefixes"], dict)
        self.assertEqual(data["duplicate_prefix_count"], len(data["duplicate_prefixes"]))
        self.assertEqual(
            data["duplicate_extra_files"],
            sum(len(v) - 1 for v in data["duplicate_prefixes"].values()),
        )

        # Hygiene block
        hygiene = data["hygiene"]
        self.assertEqual(
            set(hygiene.keys()),
            {"patches_touching_rej", "rej_only_ghost_patches", "todo_stub_patches"},
        )
        self.assertIsInstance(hygiene["patches_touching_rej"], int)
        self.assertIsInstance(hygiene["rej_only_ghost_patches"], list)
        self.assertIsInstance(hygiene["todo_stub_patches"], list)

        # Topics block
        topics = data["topics"]
        self.assertIsInstance(topics, list)
        self.assertEqual(len(topics), len(audit.TOPIC_SPECS))
        self.assertEqual(
            [t["topic"] for t in topics],
            [t for t, _, _ in audit.TOPIC_SPECS],
        )
        required_topic_keys = {
            "topic",
            "count",
            "pct_of_total",
            "target_squashed",
            "ratio",
            "description",
            "patches",
        }
        topic_total = 0
        for entry in topics:
            self.assertEqual(set(entry.keys()), required_topic_keys)
            self.assertIsInstance(entry["count"], int)
            self.assertEqual(entry["count"], len(entry["patches"]))
            self.assertIsInstance(entry["pct_of_total"], (int, float))
            self.assertIsInstance(entry["target_squashed"], int)
            self.assertIsInstance(entry["ratio"], (int, float))
            self.assertIsInstance(entry["description"], str)
            topic_total += entry["count"]
        self.assertEqual(topic_total, data["total_patches"])

        # Hotspots block
        hotspots = data["hotspots_top"]
        self.assertIsInstance(hotspots, list)
        self.assertLessEqual(len(hotspots), top_n)
        counts = []
        for item in hotspots:
            self.assertEqual(set(item.keys()), {"file", "patch_count"})
            self.assertIsInstance(item["file"], str)
            self.assertIsInstance(item["patch_count"], int)
            self.assertGreater(item["patch_count"], 0)
            counts.append(item["patch_count"])
        self.assertEqual(counts, sorted(counts, reverse=True))

    def test_json_schema_on_synthetic_tmp_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _make_patch(
                tmp_path,
                "0001-llama-neuron-steer-core.patch",
                "=?UTF-8?q?llama:=20neuron=5Fsteer=20core?=",
                ["src/llama-graph.cpp", "include/llama.h"],
            )
            _make_patch(
                tmp_path,
                "0002-qwen3-neuron-steer-hook.patch",
                "qwen3: add neuron-steer hook",
                ["src/llama-graph.cpp", "src/models/qwen3.cpp"],
            )
            _make_patch(
                tmp_path,
                "0003-bpe-pretok-swar.patch",
                "bpe: swar-ascii pretok",
                ["src/llama-graph.cpp", "src/unicode.cpp"],
            )
            _make_patch(
                tmp_path,
                "0004-ghost-fp8-rej.patch",
                "ggml-cuda: fp8 leftover rej",
                ["ggml/src/ggml-cuda/fp8.cu.rej"],
            )
            _make_patch(
                tmp_path,
                "0005-metal-m4-prefill-stub.patch",
                "ggml-metal: m4-prefill stub",
                ["ggml/src/ggml-metal/m4.todo"],
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--patches-dir",
                    str(tmp_path),
                    "--json",
                    "--top",
                    "3",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(proc.stdout)
            self._assert_valid_report_schema(data, tmp_path, top_n=3)

            self.assertEqual(data["total_patches"], 5)
            self.assertEqual(data["duplicate_prefix_count"], 0)
            self.assertEqual(data["hygiene"]["patches_touching_rej"], 1)
            self.assertEqual(
                data["hygiene"]["rej_only_ghost_patches"],
                ["0004-ghost-fp8-rej.patch"],
            )
            self.assertEqual(
                data["hygiene"]["todo_stub_patches"],
                ["0005-metal-m4-prefill-stub.patch"],
            )
            self.assertEqual(data["hotspots_top"][0]["file"], "src/llama-graph.cpp")
            self.assertEqual(data["hotspots_top"][0]["patch_count"], 3)

            by_topic = {t["topic"]: t for t in data["topics"]}
            self.assertEqual(by_topic["neuron-steer"]["count"], 2)
            self.assertEqual(by_topic["bpe-tokenize"]["count"], 1)
            self.assertEqual(by_topic["quant-cuda-metal"]["count"], 2)
            self.assertEqual(by_topic["other"]["count"], 0)
            self.assertEqual(by_topic["other"]["target_squashed"], 0)

    def test_json_smoke_on_real_llama_patches_dir(self):
        self.assertTrue(
            REAL_PATCHES_DIR.is_dir(),
            f"Expected real patches dir at {REAL_PATCHES_DIR}",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--patches-dir",
                str(REAL_PATCHES_DIR),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self._assert_valid_report_schema(data, REAL_PATCHES_DIR, top_n=15)
        self.assertGreater(len(data["hotspots_top"]), 0)
        self.assertGreater(data["compression_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()

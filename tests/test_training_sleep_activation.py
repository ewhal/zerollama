import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_training_sleep_assessment as assessment_fixtures

ITEMS = assessment_fixtures.ITEMS
from training_sleep_assessment import build_assessment, persist_assessment
from training_sleep_activation import (
    load_state,
    pinned_manifest,
    reset_fast_memory_steering,
    transition,
)
from training_sleep_eval import score_answers


class ActivationTests(unittest.TestCase):
    def candidate(self, root, parent=None, reject=False):
        models = Path(root) / "models"
        helper = assessment_fixtures.AssessmentTests()
        directory, previous, candidate, exported = helper.prepare(models / "sleep")
        if parent:
            manifest_path = directory / "cycle.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["request"]["parent_cycle"] = parent.name
            manifest_path.write_text(json.dumps(manifest))
            previous["identity"] = copy.deepcopy(candidate["identity"])
            previous["model_digest"] = previous["identity"]["model_digest"]
        blobs = models / "blobs"
        blobs.mkdir(exist_ok=True)
        gguf = (directory / "model.gguf").read_bytes()
        config = b'{"model_format":"gguf"}'
        layers = []
        for data, media in ((gguf, "application/vnd.ollama.image.model"), (config, "application/vnd.docker.container.image.v1+json")):
            digest = hashlib.sha256(data).hexdigest()
            (blobs / ("sha256-" + digest)).write_bytes(data)
            layers.append({"digest": "sha256:" + digest, "size": len(data), "mediaType": media})
        raw = json.dumps({"schemaVersion": 2, "config": layers[1], "layers": [layers[0]]}).encode()
        source = models / "manifests" / "registry.ollama.ai" / "library" / "evaluated" / "latest"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        exported["model_digest"] = digest
        exported["identity"]["model_digest"] = digest
        if reject:
            for report in (candidate, exported):
                report["answers"]["new"] = "wrong"
                report.update(score_answers(ITEMS, report["answers"]))
        assessment = build_assessment(directory, ITEMS, previous, candidate, exported, new_group="batch-1")
        persist_assessment(directory, assessment)
        return directory, models, assessment

    def test_promote_child_and_rollback_keep_versions_and_increment_generation(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            state = transition(first.parent, expected_generation=0, cycle_id=first.name)
            self.assertEqual(state["generation"], 1)
            self.assertEqual(state["current"]["cycle_id"], first.name)
            self.assertTrue(pinned_manifest(models, first.name).exists())
            second, _, _ = self.candidate(root, parent=first)
            state = transition(second.parent, expected_generation=1, cycle_id=second.name)
            self.assertEqual(state["generation"], 2)
            self.assertEqual(state["history"][0]["cycle_id"], first.name)
            state = transition(second.parent, expected_generation=2, rollback=True)
            self.assertEqual(state["generation"], 3)
            self.assertEqual(state["current"]["cycle_id"], first.name)
            self.assertTrue(pinned_manifest(models, second.name).exists())
            self.assertEqual(load_state(first.parent), state)

    def test_stale_generation_and_wrong_parent_cannot_change_active_pointer(self):
        with tempfile.TemporaryDirectory() as root:
            first, _, _ = self.candidate(root)
            transition(first.parent, expected_generation=0, cycle_id=first.name)
            original = (first.parent / "active.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "generation changed"):
                transition(first.parent, expected_generation=0, cycle_id=first.name)
            unrelated, _, _ = self.candidate(root)
            with self.assertRaisesRegex(ValueError, "parent is not"):
                transition(first.parent, expected_generation=1, cycle_id=unrelated.name)
            self.assertEqual((first.parent / "active.json").read_bytes(), original)

    def test_corrupt_registry_blob_does_not_activate(self):
        with tempfile.TemporaryDirectory() as root:
            directory, models, evidence = self.candidate(root)
            blob = models / "blobs" / ("sha256-" + evidence["gguf_digest"])
            blob.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "blob digest"):
                transition(directory.parent, expected_generation=0, cycle_id=directory.name)
            self.assertFalse((directory.parent / "active.json").exists())

    def test_failed_assessment_cannot_be_promoted(self):
        with tempfile.TemporaryDirectory() as root:
            directory, _, _ = self.candidate(root, reject=True)
            with self.assertRaisesRegex(ValueError, "passing assessment"):
                transition(directory.parent, expected_generation=0, cycle_id=directory.name)
            self.assertFalse((directory.parent / "active.json").exists())

    def test_state_write_failure_leaves_previous_active_reference(self):
        with tempfile.TemporaryDirectory() as root:
            first, _, _ = self.candidate(root)
            transition(first.parent, expected_generation=0, cycle_id=first.name)
            original = (first.parent / "active.json").read_bytes()
            child, _, _ = self.candidate(root, parent=first)
            with patch("training_sleep_activation.save_state", side_effect=OSError("no disk")):
                with self.assertRaises(OSError):
                    transition(child.parent, expected_generation=1, cycle_id=child.name)
            self.assertEqual((first.parent / "active.json").read_bytes(), original)

    def test_concurrent_promoters_cannot_both_advance_the_same_generation(self):
        with tempfile.TemporaryDirectory() as root:
            directory, _, _ = self.candidate(root)
            def promote():
                try:
                    return transition(directory.parent, expected_generation=0, cycle_id=directory.name)["generation"]
                except ValueError:
                    return "conflict"
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: promote(), range(2)))
            self.assertCountEqual(results, [1, "conflict"])
            self.assertEqual(load_state(directory.parent)["generation"], 1)

    def test_rollback_rechecks_pinned_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            transition(first.parent, expected_generation=0, cycle_id=first.name)
            second, _, _ = self.candidate(root, parent=first)
            transition(first.parent, expected_generation=1, cycle_id=second.name)
            pinned_manifest(models, first.name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "pinned manifest"):
                transition(first.parent, expected_generation=2, rollback=True)
            self.assertEqual(load_state(first.parent)["current"]["cycle_id"], second.name)

    def _seed_fast_memory(
        self,
        models: Path,
        namespace: str,
        *,
        active_cycle_id: str = "cyc_1000_aaaaaa",
        previous_cycle_ids: list[str] | None = None,
    ) -> tuple[Path, Path]:
        ns_dir = models / "sleep-steer" / namespace
        cycles_dir = ns_dir / "cycles"
        cycles_dir.mkdir(parents=True, exist_ok=True)
        cycle_file = cycles_dir / f"{active_cycle_id}.json"
        cycle_payload = {
            "cycle_id": active_cycle_id,
            "namespace": namespace,
            "model_name": "qwen3:8b",
            "status": "active",
            "neurons": [{"layer": 10, "n": 42, "raw": 1.5, "mode": "add"}],
        }
        cycle_file.write_text(json.dumps(cycle_payload, indent=2) + "\n", encoding="utf-8")
        active_file = ns_dir / "active.json"
        active_payload = {
            "namespace": namespace,
            "active_cycle_id": active_cycle_id,
            "model_name": "qwen3:8b",
            "blob_digest": "sha256:1234",
            "fingerprint": {"architecture": "qwen3", "block_count": 36},
            "neurons": [{"layer": 10, "n": 42, "raw": 1.5, "mode": "add"}],
            "previous_cycle_ids": list(previous_cycle_ids or ["cyc_0001_000000"]),
            "activated_at": "2026-12-30T12:00:00Z",
            "forced": True,
        }
        active_file.write_text(json.dumps(active_payload, indent=2) + "\n", encoding="utf-8")
        return active_file, cycle_file

    def test_promote_resets_active_fast_memory_steering_and_keeps_cycle_history(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            ns = first.parent.name
            active_file, cycle_file = self._seed_fast_memory(models, ns)
            original_cycle_bytes = cycle_file.read_bytes()

            state = transition(first.parent, expected_generation=0, cycle_id=first.name)
            self.assertEqual(state["generation"], 1)

            reset = json.loads(active_file.read_text(encoding="utf-8"))
            self.assertEqual(reset["namespace"], ns)
            self.assertEqual(reset["active_cycle_id"], "")
            self.assertEqual(reset["model_name"], "")
            self.assertEqual(reset["blob_digest"], "")
            self.assertEqual(reset["fingerprint"], {})
            self.assertEqual(reset["neurons"], [])
            self.assertFalse(reset["forced"])
            self.assertNotIn("activated_at", reset)
            self.assertEqual(
                reset["previous_cycle_ids"],
                ["cyc_0001_000000", "cyc_1000_aaaaaa"],
            )
            self.assertEqual(
                reset["reset_reason"],
                f"slow-memory sleep promotion to cycle {first.name}",
            )
            self.assertEqual(cycle_file.read_bytes(), original_cycle_bytes)

    def test_rollback_also_resets_active_fast_memory_steering(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            ns = first.parent.name
            transition(first.parent, expected_generation=0, cycle_id=first.name)
            second, _, _ = self.candidate(root, parent=first)
            transition(first.parent, expected_generation=1, cycle_id=second.name)

            active_file, cycle_file = self._seed_fast_memory(
                models, ns, active_cycle_id="cyc_2000_bbbbbb", previous_cycle_ids=["cyc_1000_aaaaaa"]
            )
            original_cycle_bytes = cycle_file.read_bytes()

            state = transition(first.parent, expected_generation=2, rollback=True)
            self.assertEqual(state["current"]["cycle_id"], first.name)

            reset = json.loads(active_file.read_text(encoding="utf-8"))
            self.assertEqual(reset["active_cycle_id"], "")
            self.assertEqual(reset["neurons"], [])
            self.assertEqual(
                reset["previous_cycle_ids"],
                ["cyc_1000_aaaaaa", "cyc_2000_bbbbbb"],
            )
            self.assertEqual(
                reset["reset_reason"],
                f"slow-memory sleep rollback to cycle {first.name}",
            )
            self.assertEqual(cycle_file.read_bytes(), original_cycle_bytes)

    def test_promote_and_rollback_without_sleep_steer_dir_create_no_side_effects(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            self.assertFalse((models / "sleep-steer").exists())

            transition(first.parent, expected_generation=0, cycle_id=first.name)
            self.assertFalse((models / "sleep-steer").exists())

            second, _, _ = self.candidate(root, parent=first)
            transition(first.parent, expected_generation=1, cycle_id=second.name)
            transition(first.parent, expected_generation=2, rollback=True)
            self.assertFalse((models / "sleep-steer").exists())

    def test_reset_fast_memory_false_preserves_active_steering(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            ns = first.parent.name
            active_file, _ = self._seed_fast_memory(models, ns)
            original_active = active_file.read_bytes()

            transition(
                first.parent,
                expected_generation=0,
                cycle_id=first.name,
                reset_fast_memory=False,
            )
            self.assertEqual(active_file.read_bytes(), original_active)

    def test_reset_fast_memory_caps_history_at_32_and_posts_when_host_set(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root) / "models"
            prev = [f"cyc_{i:04d}" for i in range(32)]
            active_file, _ = self._seed_fast_memory(
                models,
                "agent",
                active_cycle_id="cyc_latest",
                previous_cycle_ids=prev,
            )

            captured = {}

            class _FakeResponse:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return b'{"namespace":"agent","reset_reason":"done"}'

            def _fake_urlopen(req, timeout=None):
                captured["url"] = req.full_url
                captured["body"] = json.loads(req.data.decode("utf-8"))
                captured["timeout"] = timeout
                return _FakeResponse()

            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                out = reset_fast_memory_steering(
                    models,
                    "agent",
                    reason="  consolidated  ",
                    ollama_host="http://127.0.0.1:11435/",
                )

            saved = json.loads(active_file.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["previous_cycle_ids"]), 32)
            self.assertEqual(saved["previous_cycle_ids"][0], "cyc_0001")
            self.assertEqual(saved["previous_cycle_ids"][-1], "cyc_latest")
            self.assertEqual(saved["reset_reason"], "consolidated")
            self.assertEqual(captured["url"], "http://127.0.0.1:11435/api/sleep/steer/reset")
            self.assertEqual(captured["body"], {"namespace": "agent", "reason": "consolidated"})
            self.assertEqual(out["http_reset"]["status"], "ok")

    def test_sleep_lab_cli_keep_fast_memory_flag(self):
        with tempfile.TemporaryDirectory() as root:
            first, models, _ = self.candidate(root)
            ns = first.parent.name
            active_file, _ = self._seed_fast_memory(models, ns)
            original_active = active_file.read_bytes()

            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/training/sleep_lab.py",
                    "promote",
                    "--cycle-dir",
                    str(first),
                    "--expected-generation",
                    "0",
                    "--keep-fast-memory",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(proc.stdout)["generation"], 1)
            self.assertEqual(active_file.read_bytes(), original_active)

            second, _, _ = self.candidate(root, parent=first)
            proc2 = subprocess.run(
                [
                    sys.executable,
                    "scripts/training/sleep_lab.py",
                    "promote",
                    "--cycle-dir",
                    str(second),
                    "--expected-generation",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(proc2.stdout)["generation"], 2)
            reset = json.loads(active_file.read_text(encoding="utf-8"))
            self.assertEqual(reset["active_cycle_id"], "")
            self.assertEqual(reset["neurons"], [])


if __name__ == "__main__":
    unittest.main()

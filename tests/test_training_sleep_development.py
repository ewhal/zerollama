import json
import subprocess
import sys
import unittest

from training_replay import mix_retention, retention_key
from training_sleep_eval import fixture_items, make_development_fixture, make_fixture


class DevelopmentFixtureTests(unittest.TestCase):
    def test_deterministic_disjoint_training_and_evaluation(self):
        fixture = make_development_fixture()
        self.assertEqual(fixture, make_development_fixture())
        self.assertEqual(fixture["purpose"], "development_only")
        self.assertEqual(len(fixture["batches"]), 5)
        self.assertEqual(len(fixture["retention_examples"]), 16)
        knowledge = [e for b in fixture["batches"] for e in b["examples"]]
        training = knowledge + fixture["retention_examples"]
        self.assertFalse({retention_key(e["prompt"]) for e in training} &
                         {retention_key(p["prompt"]) for p in fixture["probes"]})
        self.assertFalse({e["source_id"] for e in fixture["retention_examples"]} &
                         {p["id"] for p in fixture["probes"]})
        legacy = make_fixture()
        self.assertFalse({p["id"] for p in fixture["probes"]} & {p["id"] for p in legacy["probes"]})
        self.assertFalse({retention_key(e["prompt"]) for e in training} &
                         {retention_key(p["prompt"]) for p in legacy["probes"]})
        selected = mix_retention(fixture["batches"][0]["examples"], [], fixture["retention_examples"], limit=256, seed=0)
        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(e["source_id"].startswith("dev-retention") for e in selected), 2)

    def test_probe_coverage_and_correction(self):
        fixture = make_development_fixture()
        first = fixture_items(fixture, 1)
        self.assertEqual(sum(p["group"] == "general" for p in first), 16)
        self.assertEqual(sum(p["group"] == "protocol" for p in first), 8)
        self.assertEqual(sum(p["group"] == "batch-1" for p in first), 8)
        final = fixture_items(fixture, 5)
        correction = next(p for p in final if p["id"] == "Lyra-dev-1-0")
        self.assertEqual((correction["group"], correction["answer"]), ("corrections", "silver-12000"))
        self.assertEqual(len({p["id"] for p in final}), len(final))

    def test_cli_profiles_and_legacy_default(self):
        command = [sys.executable, "scripts/training/sleep_lab.py", "fixture"]
        self.assertEqual(json.loads(subprocess.check_output(command)), make_fixture())
        self.assertEqual(json.loads(subprocess.check_output(command + ["--profile", "development_v1"])), make_development_fixture())

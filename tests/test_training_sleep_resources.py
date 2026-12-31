import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training_sleep import run_sleep
from training_sleep_resources import CycleResources, sample_resources


class ResourceTests(unittest.TestCase):
    def test_maxima_unavailable_metrics_and_sampler_cleanup(self):
        sample = Mock(side_effect=[{"host_rss_bytes": 10}, {"host_rss_bytes": 30},
                                   {"host_rss_bytes": 20}, {}])
        resources = CycleResources(sample=sample, interval=60).start()
        with resources.stage("train"):
            pass
        report = resources.finish()
        self.assertEqual(report["observed_max_bytes"], {"host_rss_bytes": 30})
        self.assertEqual(report["samples"], 4)
        self.assertEqual(report["sample_errors"], 0)
        self.assertFalse(resources.thread.is_alive())
        self.assertGreaterEqual(report["wall_seconds"], report["stage_seconds"]["train"])
        self.assertEqual(report["measurement"], "sampled_process_usage_not_guaranteed_peak")

    def test_failed_stage_and_unavailable_sampler_do_not_hide_failure(self):
        resources = CycleResources(sample=Mock(side_effect=OSError("unavailable")), interval=60).start()
        with self.assertRaisesRegex(RuntimeError, "training failure"):
            with resources.stage("train"):
                raise RuntimeError("training failure")
        report = resources.finish()
        self.assertEqual(report["observed_max_bytes"], {})
        self.assertEqual(report["sample_errors"], 4)
        self.assertIn("train", report["stage_seconds"])
        self.assertFalse(resources.thread.is_alive())

    def test_does_not_initialize_accelerators(self):
        torch = Mock()
        torch.cuda.is_initialized.return_value = False
        with patch.dict(sys.modules, {"torch": torch, "training": None}):
            values = sample_resources()
        torch.cuda.memory_stats.assert_not_called()
        torch.cuda.init.assert_not_called()
        torch.mps.current_allocated_memory.assert_not_called()
        self.assertNotIn("cuda_allocated_bytes", values)

    def test_aggregates_current_cuda_usage(self):
        torch = Mock()
        torch.cuda.is_initialized.return_value = True
        torch.cuda.device_count.return_value = 2
        torch.cuda.memory_stats.side_effect = [
            {"allocated_bytes.all.current": 10, "reserved_bytes.all.current": 20},
            {"allocated_bytes.all.current": 5, "reserved_bytes.all.current": 30}]
        with patch.dict(sys.modules, {"torch": torch, "training": None}):
            values = sample_resources()
        self.assertEqual(values["cuda_allocated_bytes"], 15)
        self.assertEqual(values["cuda_reserved_bytes"], 50)
        torch.cuda.reset_peak_memory_stats.assert_not_called()

    def test_mps_only_for_loaded_worker_model(self):
        torch = Mock()
        torch.cuda.is_initialized.return_value = False
        torch.mps.current_allocated_memory.return_value = 12
        torch.mps.driver_allocated_memory.return_value = 24
        training = SimpleNamespace(STATE=SimpleNamespace(device="mps", model=object()))
        with patch.dict(sys.modules, {"torch": torch, "training": training}):
            values = sample_resources()
        self.assertEqual(values["mps_allocated_bytes"], 12)
        self.assertEqual(values["mps_driver_bytes"], 24)

    def test_failed_isolation_and_release_persist_metrics_and_stop_thread(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "cycle"
            directory.mkdir()
            (directory / "cycle.json").write_text(json.dumps({"id": "cycle"}))
            request = {"output_dir": str(directory), "cycle_id": "cycle"}
            state = Mock()
            state.unload_model.side_effect = [RuntimeError("isolate failed"), RuntimeError("release failed")]
            monitor = CycleResources(sample=lambda: {"host_rss_bytes": 1}, interval=60)
            train = Mock()
            with patch("training_sleep.CycleResources", return_value=monitor):
                result = run_sleep(request, train=train, state=state)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["environment"]["version"], 1)
            self.assertIn("isolate failed", result["error"])
            self.assertIn("release failed", result["error"])
            self.assertEqual(json.loads((directory / "outcome.json").read_text()), result)
            self.assertFalse(monitor.thread.is_alive())
            train.assert_not_called()
            with patch("training_sleep.CycleResources") as factory:
                self.assertEqual(run_sleep(request, train=train, state=state), result)
                factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()

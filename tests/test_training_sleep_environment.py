import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from training_sleep_environment import runtime_environment


class EnvironmentTests(unittest.TestCase):
    def test_no_torch_import_or_secret_environment_capture(self):
        with patch.dict(sys.modules, {"torch": None}), patch.dict("os.environ", {
                "OMP_NUM_THREADS": "4", "PRIVATE_API_KEY": "secret"}, clear=True):
            result = runtime_environment()
        self.assertEqual(result["thread_environment"], {"OMP_NUM_THREADS": "4"})
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("torch", result)

    def test_rocm_build_and_initialized_device_recorded(self):
        torch = SimpleNamespace(__version__="test", version=SimpleNamespace(hip="7.15", cuda=None),
            get_num_threads=lambda: 4, get_num_interop_threads=lambda: 8, cuda=Mock())
        torch.cuda.is_initialized.return_value = True
        torch.cuda.current_device.return_value = 0
        torch.cuda.get_device_properties.return_value = SimpleNamespace(name="AMD test", total_memory=123)
        with patch.dict(sys.modules, {"torch": torch}):
            result = runtime_environment()
        self.assertEqual(result["torch"]["hip"], "7.15")
        self.assertEqual(result["torch"]["current_device"]["name"], "AMD test")
        torch.cuda.is_initialized.return_value = False
        torch.cuda.reset_mock()
        with patch.dict(sys.modules, {"torch": torch}):
            result = runtime_environment()
        self.assertNotIn("current_device", result["torch"])
        torch.cuda.get_device_properties.assert_not_called()
        torch.cuda.init.assert_not_called()

    def test_metadata_and_runtime_errors_are_best_effort(self):
        with patch("training_sleep_environment.metadata.version", side_effect=OSError("private path")), \
                patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            result = runtime_environment()
        self.assertIn("torch_runtime", result["unavailable"])
        self.assertNotIn("private path", json.dumps(result))

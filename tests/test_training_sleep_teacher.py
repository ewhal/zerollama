import unittest
from unittest.mock import Mock

from training_sleep_eval import retention_gate
from training_sleep_inference import ProbeTruncated
from training_sleep_teacher import check_teacher


class TeacherTests(unittest.TestCase):
    def runner(self):
        runner = Mock()
        runner.identity.return_value = {"backend": "hf", "device": "cpu", "model_digest": "base"}
        runner.settings = {"max_tokens": 32}
        return runner

    def test_privileged_context_and_diagnostic_cannot_pass_retention_gate(self):
        rows = [{"source_id": "one", "prompt": "training question", "response": "blue"}]
        runner = self.runner()
        runner.predict_messages.return_value = "blue"
        report = check_teacher(rows, runner)
        runner.predict_messages.assert_called_once_with([
            {"role": "system", "content": "Approved reference answer for this question:\nblue"},
            {"role": "user", "content": "training question"}])
        self.assertEqual(report["exact_matches"], 1)
        self.assertEqual(report["settings"]["prompt_policy"], "teacher_context_v1")
        self.assertNotIn("execution", report)
        with self.assertRaises(ValueError):
            retention_gate(report, report, report, new_group="batch-1")

    def test_selected_context_is_used_and_recorded(self):
        runner = self.runner()
        runner.predict_messages.return_value = "blue"
        report = check_teacher([{"source_id": "one", "prompt": "q", "response": "blue"}],
                               runner, teacher_context="user_reference_v1")
        self.assertEqual(report["teacher_context"], "user_reference_v1")
        self.assertEqual(runner.predict_messages.call_args.args[0][1]["content"],
                         "Question: q\nApproved reference answer: blue")

    def test_output_limit_is_recorded_not_a_match(self):
        runner = self.runner()
        runner.predict_messages.side_effect = ProbeTruncated("blue")
        report = check_teacher([{"source_id": "one", "prompt": "q", "response": "blue"}], runner)
        self.assertEqual(report["exact_matches"], 0)
        self.assertTrue(report["answers"][0]["generation_limit"])
        self.assertEqual(report["answers"][0]["teacher"], "blue")

    def test_bad_inputs_backend_and_identity_change_fail(self):
        runner = self.runner()
        for rows in ([], [{"source_id": "one", "prompt": "q"}]):
            with self.assertRaises(ValueError):
                check_teacher(rows, runner)
        runner.predict_messages.assert_not_called()
        rows = [{"source_id": "one", "prompt": "q", "response": "blue"}]
        runner.identity.return_value = {"backend": "hf", "device": "cuda"}
        with self.assertRaisesRegex(ValueError, "CPU"):
            check_teacher(rows, runner)
        runner = self.runner()
        runner.identity.side_effect = [runner.identity.return_value, {"model_digest": "changed"}]
        runner.predict_messages.return_value = "blue"
        with self.assertRaisesRegex(ValueError, "identity changed"):
            check_teacher(rows, runner)

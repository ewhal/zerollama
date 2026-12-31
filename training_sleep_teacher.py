"""Privileged training-example diagnostic, never held-out retention evidence."""
from training_distill import teacher_messages, resolve_teacher_context
from training_sleep_environment import runtime_environment
from training_sleep_eval import fingerprint, normalize
from training_sleep_inference import ProbeTruncated


def check_teacher(examples, runner, *, teacher_context=None):
    teacher_context = resolve_teacher_context(teacher_context)
    if not isinstance(examples, list) or not 1 <= len(examples) <= 512:
        raise ValueError("teacher check requires 1..512 training examples")
    for row in examples:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip()
                                            for k in ("source_id", "prompt", "response")):
            raise ValueError("each training example requires source_id, prompt, and response")
    identity = runner.identity()
    if (identity.get("backend") != "hf" or identity.get("device") != "cpu"
        or identity.get("precision", "float32") != "float32"):
        raise ValueError("on-policy v1 teacher diagnostic requires the float32 CPU HF runner")
    answers = []
    for row in examples:
        truncated = False
        try:
            answer = runner.predict_messages(teacher_messages(row, teacher_context))
        except ProbeTruncated as exc:
            answer, truncated = exc.response, True
        if not isinstance(answer, str):
            raise ValueError("teacher returned a non-text answer")
        answers.append({"source_id": row["source_id"], "prompt": row["prompt"],
            "reference": row["response"], "teacher": answer,
            "generation_limit": truncated,
            "exact_match": not truncated and normalize(answer) == normalize(row["response"])})
    if runner.identity() != identity:
        raise ValueError("teacher identity changed during diagnostic")
    return {"version": 1, "kind": "sleep_teacher_training_diagnostic",
        "context": "privileged_approved_reference_answer", "teacher_context": teacher_context,
        "recipe": "on_policy_distill_v1", "identity": identity,
        "settings": dict(runner.settings, prompt_policy="teacher_context_v1"), "examples_hash": fingerprint(examples),
        "environment": runtime_environment(), "answers": answers,
        "exact_matches": sum(a["exact_match"] for a in answers), "total": len(answers),
        "limitations": ["Privileged training examples, not source-free retention evidence.",
                        "Greedy completions do not characterize all teacher distributions on student rollouts.",
                        "Exact match can reject correct answers with additional wording; inspect raw responses."]}

"""Per-probe export diagnostics; no artifact assessment or activation authority."""
from training_sleep_eval import fingerprint, normalize, score_answers


def compare_export(items, candidate, exported):
    reports = {"candidate": candidate, "exported": exported}
    settings = candidate.get("execution", {}).get("settings")
    if not isinstance(settings, dict) or not {"max_tokens", "context_length", "seed", "temperature", "think"}.issubset(settings):
        raise ValueError("comparison requires executed reports with complete settings")
    for name, report in reports.items():
        execution = report.get("execution", {})
        if (execution.get("settings") != settings or execution.get("context") != "single_user_message_without_sources"
            or not report.get("model_digest")):
            raise ValueError("comparison requires matching settings and source-free execution")
        rescored = score_answers(items, report["answers"])
        if any(report.get(key) != value for key, value in rescored.items()):
            raise ValueError(f"{name} fixture or scores do not match supplied answers")
        failures = report.get("probe_failures", {})
        if not isinstance(failures, dict) or not set(failures).issubset(report["answers"]):
            raise ValueError("invalid probe failure coverage")
        for probe_id, failure in failures.items():
            if (settings.get("truncation_policy") != "record_failure" or not isinstance(failure, dict)
                or failure.get("kind") != "generation_limit" or not isinstance(failure.get("response"), str)
                or report["answers"][probe_id] != ""):
                raise ValueError("invalid generation-limit failure record")
    identity = candidate.get("identity", {})
    if identity.get("backend") != "hf" or exported.get("identity", {}).get("backend") != "ollama_http":
        raise ValueError("comparison requires an HF candidate and a served HTTP export")
    if "precision" in identity and identity["precision"] not in ("float32", "bfloat16"):
        raise ValueError("unsupported HF evaluation precision")
    groups, changes = {}, []
    for item in items:
        group = groups.setdefault(item["group"], {"total": 0, "same_answer": 0,
            "regressions": 0, "improvements": 0, "both_wrong_different": 0,
            "candidate_failures": 0, "exported_failures": 0})
        group["total"] += 1
        # Use exactly the scorer's strict protocol and normalized fact rules.
        norm = str.strip if item["group"] == "protocol" else normalize
        left, right = candidate["answers"][item["id"]], exported["answers"][item["id"]]
        expected = norm(item["answer"])
        left_failed = item["id"] in candidate.get("probe_failures", {})
        right_failed = item["id"] in exported.get("probe_failures", {})
        left_ok, right_ok = not left_failed and norm(left) == expected, not right_failed and norm(right) == expected
        group["candidate_failures"] += int(left_failed)
        group["exported_failures"] += int(right_failed)
        if norm(left) == norm(right) and left_failed == right_failed:
            group["same_answer"] += 1
            continue
        kind = "regression" if left_ok and not right_ok else "improvement" if right_ok and not left_ok else "both_wrong_different"
        group[{"regression": "regressions", "improvement": "improvements"}.get(kind, kind)] += 1
        changes.append({"id": item["id"], "group": item["group"], "kind": kind,
            "reference": item["answer"], "candidate": left, "exported": right,
            "candidate_failed": left_failed, "exported_failed": right_failed})
    return {"version": 1, "kind": "sleep_export_comparison", "evidence_mode": "report_only",
        "fixture_hash": fingerprint(items), "report_hashes": {k: fingerprint(v) for k, v in reports.items()},
        "identities": {k: v.get("identity") for k, v in reports.items()},
        "settings": settings, "groups": groups, "changes": changes,
        "limitations": ["Answer-level agreement is not token/logit parity.",
            "Reports are rescored; model files are not revalidated by this diagnostic.",
            "No acceptance decision or activation; use artifact-bound assessment for gates."]}

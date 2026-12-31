"""Exact-answer lab scoring and fail-closed retention gates (no ML dependency)."""
from __future__ import annotations

import hashlib
import json
import re


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip(".")


def score_answers(items: list[dict], answers: dict[str, str]) -> dict:
    if not items or len({i["id"] for i in items}) != len(items):
        raise ValueError("evaluation requires nonempty, uniquely identified items")
    if set(answers) != {i["id"] for i in items}:
        raise ValueError("answers must cover exactly the evaluation items")
    groups = {}
    for item in items:
        group = groups.setdefault(item["group"], {"correct": 0, "total": 0})
        group["total"] += 1
        answer = answers[item["id"]]
        if item["group"] == "protocol":
            correct = answer.strip() == item["answer"]
        else:
            correct = normalize(answer) == normalize(item["answer"])
        group["correct"] += int(correct)
    return {"fixture_hash": fingerprint(items), "groups": groups,
            "answers_hash": fingerprint(answers)}


def retention_gate(previous: dict, candidate: dict, exported: dict, *, new_group: str) -> dict:
    reports = [previous, candidate, exported]
    if any(r.get("fixture_hash") != previous.get("fixture_hash") for r in reports) or not previous.get("fixture_hash"):
        raise ValueError("all reports must use the same nonempty fixture hash")
    executed = ["execution" in r for r in reports]
    if any(executed):
        if not all(executed):
            raise ValueError("do not mix executed reports with manually scored answers")
        reference = previous["execution"]
        settings = reference.get("settings")
        required = {"max_tokens", "context_length", "seed", "temperature", "think"}
        if not isinstance(settings, dict) or not required.issubset(settings):
            raise ValueError("executed reports require complete generation settings")
        for r in reports:
            execution = r["execution"]
            if (execution.get("settings") != reference.get("settings")
                or execution.get("context") != "single_user_message_without_sources"
                or not r.get("model_digest")):
                raise ValueError("executed reports require matching settings and source-free context")
    keys = set(previous["groups"])
    prior_identity, next_identity = previous.get("identity", {}), candidate.get("identity", {})
    if prior_identity.get("backend") == next_identity.get("backend") == "hf":
        if prior_identity.get("precision") != next_identity.get("precision"):
            raise ValueError("HF baseline and candidate require matching evaluation precision")
    if new_group not in keys or "general" not in keys or len(keys) < 2:
        raise ValueError("new and general evaluation groups are required")
    for report in reports:
        if set(report["groups"]) != keys:
            raise ValueError("report groups differ")
        for k, g in report["groups"].items():
            if (type(g["total"]) is not int or type(g["correct"]) is not int
                or g["total"] <= 0 or not 0 <= g["correct"] <= g["total"]
                or g["total"] != previous["groups"][k]["total"]):
                raise ValueError("invalid or inconsistent score counts")
    def accuracy(r, k):
        g = r["groups"][k]
        return g["correct"] / g["total"]
    reasons = []
    for name, report in zip(("previous", "candidate", "exported"), reports):
        failures = report.get("probe_failures", {})
        if not isinstance(failures, dict):
            raise ValueError("probe_failures must be an object")
        if failures:
            settings = report.get("execution", {}).get("settings", {})
            if settings.get("truncation_policy") != "record_failure":
                raise ValueError("probe failures require explicit record_failure policy")
            for probe_id, failure in failures.items():
                if (not isinstance(failure, dict) or failure.get("kind") != "generation_limit"
                    or not isinstance(failure.get("response"), str)
                    or report.get("answers", {}).get(probe_id) != ""):
                    raise ValueError("generation-limit failures must have an empty scored answer and raw response")
            if name != "previous":
                reasons.append(f"{name}: generation-limit probe failures")
    old = keys - {new_group, "general", "protocol", "corrections"}
    for name, r in (("candidate", candidate), ("exported", exported)):
        if accuracy(r, new_group) + 1e-9 < accuracy(previous, new_group) + .05:
            reasons.append(f"{name}: acquisition gain below 5 percentage points")
        if accuracy(r, "general") + .02 + 1e-9 < accuracy(previous, "general"):
            reasons.append(f"{name}: general capability regression")
        for strict in ("protocol", "corrections"):
            if strict in keys and accuracy(r, strict) < 1:
                reasons.append(f"{name}: {strict} fixtures failed")
        for k in sorted(old):
            if accuracy(r, k) + .05 + 1e-9 < accuracy(previous, k):
                reasons.append(f"{name}: earlier batch {k} regression")
        if old:
            total = sum(r["groups"][k]["total"] for k in old)
            loss = sum(previous["groups"][k]["correct"] - r["groups"][k]["correct"] for k in old) / total
            if loss > .02 + 1e-9:
                reasons.append(f"{name}: aggregate retention regression")
    for k in sorted(keys):
        if abs(accuracy(candidate, k) - accuracy(exported, k)) > .02 + 1e-9:
            reasons.append(f"export parity failed for {k}")
    return {"passed": not reasons, "reasons": reasons, "new_group": new_group,
            "fixture_hash": previous["fixture_hash"], "activation": "manual_lab_report_only",
            "model_digests": {name: report.get("model_digest") for name, report in
                              zip(("previous", "candidate", "exported"), reports)}}


def make_fixture() -> dict:
    """Synthetic facts for five sequential cycles; probes never enter training.

    This small fixture checks plumbing, not statistically significant retention.
    Entity identities intentionally match, while training and probe wording differ.
    """
    batches, probes = [], []
    for batch in range(1, 6):
        examples = []
        for n in range(8):
            entity = f"Vela-{batch}-{n}"
            answer = f"cobalt-{batch * 31 + n * 7}"
            examples.append({"source_id": entity, "prompt": f"State the assigned beacon code of {entity}.", "response": answer})
            probes.append({"id": entity, "group": f"batch-{batch}", "introduced": batch,
                           "prompt": f"What is {entity}'s beacon code? Reply with the code only.", "answer": answer})
        if batch == 5:
            examples.append({"source_id": "Vela-1-0", "prompt": "State the assigned beacon code of Vela-1-0.", "response": "amber-900"})
        batches.append({"batch": batch, "examples": examples})
    probes.extend([
        {"id": "arithmetic", "group": "general", "introduced": 1, "prompt": "What is 3 + 4? Reply with the number only.", "answer": "7"},
        {"id": "protocol", "group": "protocol", "introduced": 1, "prompt": 'Reply with exactly this JSON: {"ok":true}', "answer": '{"ok":true}'},
    ])
    return {"version": 1, "batches": batches, "probes": probes,
            "correction": {"cycle": 5, "id": "Vela-1-0", "answer": "amber-900"}}


def fixture_items(fixture: dict, cycle: int) -> list[dict]:
    if not 1 <= cycle <= 5:
        raise ValueError("cycle must be 1..5")
    items = [dict(p) for p in fixture["probes"] if p["introduced"] <= cycle]
    for p in items:
        if cycle >= fixture["correction"]["cycle"] and p["id"] == fixture["correction"]["id"]:
            p["answer"], p["group"] = fixture["correction"]["answer"], "corrections"
    return items


def make_development_fixture() -> dict:
    """Public development data; never claim it is an untouched final test set.

    Fact identities are separate from the legacy Vela fixture. Retention rows
    and evaluation tasks have disjoint IDs and prompt text, but share task
    families deliberately. This is a small synthetic diagnostic, not a benchmark.
    """
    batches, probes, retention = [], [], []
    for batch in range(1, 6):
        examples = []
        for n in range(8):
            entity = f"Lyra-dev-{batch}-{n}"
            answer = f"violet-{10000 + batch * 97 + n * 13}"
            examples.append({"source_id": entity, "prompt": f"State the assigned beacon code of {entity}.", "response": answer})
            probes.append({"id": entity, "group": f"batch-{batch}", "introduced": batch,
                "prompt": f"What is {entity}'s beacon code? Reply with the code only.", "answer": answer})
        if batch == 5:
            examples.append({"source_id": "Lyra-dev-1-0", "prompt": "State the assigned beacon code of Lyra-dev-1-0.", "response": "silver-12000"})
        batches.append({"batch": batch, "examples": examples})
    for n in range(8):
        # Separate operands, strings and identifiers for rehearsal and probes.
        a, b = 11 + n * 2, 20 + n * 3
        retention.append({"source_id": f"dev-retention-add-{n}",
            "prompt": f"Calculate {a} + {b}. Return only the integer.", "response": str(a + b)})
        text = json.dumps({"training_record": n + 100}, separators=(",", ":"))
        retention.append({"source_id": f"dev-retention-json-{n}",
            "prompt": f"Copy exactly this JSON object: {text}", "response": text})
        a, b = 101 + n * 2, 200 + n * 3
        probes.append({"id": f"dev-general-add-{n}", "group": "general", "introduced": 1,
            "prompt": f"What is {a} + {b}? Reply with the number only.", "answer": str(a + b)})
        word = ("fern", "cedar", "birch", "maple", "willow", "pine", "oak", "elm")[n]
        probes.append({"id": f"dev-general-copy-{n}", "group": "general", "introduced": 1,
            "prompt": f"Repeat exactly this word: {word}", "answer": word})
        text = json.dumps({"evaluation_record": n + 200}, separators=(",", ":"))
        probes.append({"id": f"dev-protocol-{n}", "group": "protocol", "introduced": 1,
            "prompt": f"Reply with exactly this JSON: {text}", "answer": text})
    return {"version": 2, "purpose": "development_only", "profile": "development_v1",
        "batches": batches, "probes": probes, "retention_examples": retention,
        "correction": {"cycle": 5, "id": "Lyra-dev-1-0", "answer": "silver-12000"}}

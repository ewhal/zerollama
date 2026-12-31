"""Bind executed retention evidence to immutable local cycle artifacts.

Assessments are operator-imported lab evidence, not authentication or automatic
permission to activate a model. All scores are recomputed from probe answers.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

from training_distill import resolve_retention_objective
from training_sleep import adapter_digest, gguf_digest, verify_retention_pool, resolve_sleep_learning_rate
from training_sleep_eval import fingerprint, retention_gate, score_answers
from training_replay import retention_key


MAX_EVIDENCE_BYTES = 4 * 1024 * 1024


def read_json(path: Path):
    with path.open("rb") as f:
        raw = f.read(MAX_EVIDENCE_BYTES + 1)
    if len(raw) > MAX_EVIDENCE_BYTES:
        raise ValueError("assessment input exceeds 4 MiB")
    return json.loads(raw), raw


def hf_identity(report: dict, request: dict, expected_adapter):
    identity = report["identity"]
    if "precision" in identity and identity["precision"] not in ("float32", "bfloat16"):
        raise ValueError("unsupported HF evaluation precision")
    if (identity.get("backend") != "hf" or identity.get("model") != request["model_name"]
        or identity.get("revision") != request["revision"]
        or identity.get("adapter_digest") != expected_adapter
        or not identity.get("template_hash")):
        raise ValueError("HF report does not match the cycle's pinned base and adapter")
    actual = fingerprint({k: v for k, v in identity.items() if k not in ("device", "model_digest")})
    if report.get("model_digest") != actual or identity.get("model_digest") != actual:
        raise ValueError("HF model identity digest mismatch")


def cycle_snapshot(directory: Path):
    manifest, _ = read_json(directory / "cycle.json")
    outcome, raw = read_json(directory / "outcome.json")
    if (str(uuid.UUID(manifest["id"])) != directory.name or outcome.get("cycle_id") != manifest["id"]
        or manifest["request"]["namespace"] != directory.parent.name):
        raise ValueError("cycle path/namespace/outcome identity mismatch")
    if outcome.get("status") != "ok" or not manifest.get("request_hash"):
        raise ValueError("assessment requires a successful candidate with an input hash")
    if manifest.get("state") not in ("queued", "candidate"):
        raise ValueError("cycle is not an assessment candidate")
    return manifest, outcome, hashlib.sha256(raw).hexdigest()


def verify_retention_objective(request, outcome):
    objective, weight = resolve_retention_objective(request, recipe=request.get("recipe"))
    metrics = outcome.get("training", {}).get("distillation", {})
    # Historical outcomes have neither field. An enabled anchor must record both,
    # including the resolved weight when the request omitted the default.
    if (metrics.get("retention_objective", "") != objective
        or ("retention_weight" in metrics) != bool(objective)
        or (objective and (type(metrics["retention_weight"]) not in (int, float)
                           or metrics["retention_weight"] != weight))):
        raise ValueError("retention objective or weight does not match recorded training outcome")


def build_assessment(directory: Path, items: list[dict], previous: dict, candidate: dict,
                     exported: dict, *, new_group: str) -> dict:
    directory = directory.resolve()
    manifest, outcome, outcome_hash = cycle_snapshot(directory)
    request = manifest["request"]
    rate = resolve_sleep_learning_rate(request.get("learning_rate"))
    recorded_rate = outcome.get("training", {}).get("learning_rate")
    # Historical outcomes predate rate telemetry and used the fixed 2e-4 default.
    if (recorded_rate is not None or rate != 2e-4) and recorded_rate != rate:
        raise ValueError("learning rate does not match recorded training outcome")
    retention = request.get("retention_examples") or []
    if retention:
        ids = {i["id"] for i in items}
        prompts = {retention_key(i["prompt"]) for i in items}
        if any(e["source_id"] in ids or retention_key(e["prompt"]) in prompts for e in retention):
            raise ValueError("retention examples overlap held-out probes")
    verify_retention_pool(outcome, retention)
    verify_retention_objective(request, outcome)
    if new_group in ("general", "protocol", "corrections"):
        raise ValueError("new_group must be a new knowledge batch")
    groups = {item["group"] for item in items}
    if not {"general", "protocol", new_group}.issubset(groups):
        raise ValueError("assessment requires new-knowledge, general, and protocol probes")
    current_adapter = adapter_digest(directory / "lora_adapter")
    if current_adapter != outcome.get("adapter_digest"):
        raise ValueError("candidate adapter changed since training")
    relative = outcome.get("gguf_relative_path")
    if not relative or not outcome.get("gguf_digest"):
        raise ValueError("candidate needs a recorded GGUF export digest; rerun older cycles")
    gguf = (directory / relative).resolve()
    if not gguf.is_relative_to(directory):
        raise ValueError("GGUF path escapes the cycle directory")
    current_gguf = gguf_digest(gguf)
    if current_gguf != outcome["gguf_digest"]:
        raise ValueError("GGUF changed since export")
    reports = {"previous": previous, "candidate": candidate, "exported": exported}
    for name, report in reports.items():
        if "execution" not in report or "identity" not in report:
            raise ValueError("assessment requires executed reports, not manual scores")
        rescored = score_answers(items, report["answers"])
        for key in ("fixture_hash", "groups", "answers_hash"):
            if report.get(key) != rescored[key]:
                raise ValueError(f"{name} score or fixture mismatch; scores must match answers")
    hf_identity(candidate, request, current_adapter)
    parent_id = request.get("parent_cycle")
    expected_parent = None
    parent_outcome_hash = None
    if parent_id:
        if str(uuid.UUID(parent_id)) != parent_id:
            raise ValueError("invalid parent cycle ID")
        parent_dir = directory.parent / parent_id
        parent, parent_outcome, parent_outcome_hash = cycle_snapshot(parent_dir)
        if (parent["request"].get("retention_examples") or []) != retention:
            raise ValueError("retention pool differs from parent")
        verify_retention_pool(parent_outcome, retention)
        verify_retention_objective(parent["request"], parent_outcome)
        if (parent["request"]["model_name"] != request["model_name"]
            or parent["request"]["revision"] != request["revision"]):
            raise ValueError("parent base revision mismatch")
        expected_parent = adapter_digest(parent_dir / "lora_adapter")
        if expected_parent != parent_outcome.get("adapter_digest"):
            raise ValueError("parent adapter changed since training")
    hf_identity(previous, request, expected_parent)
    if previous["identity"]["template_hash"] != candidate["identity"]["template_hash"]:
        raise ValueError("HF template changed between baseline and candidate")
    export_identity = exported["identity"]
    if (export_identity.get("backend") != "ollama_http"
        or export_identity.get("standalone_gguf") is not True
        or export_identity.get("gguf_digest") != current_gguf
        or not export_identity.get("serve_config_hash")
        or exported.get("model_digest") != export_identity.get("model_digest")):
        raise ValueError("export report does not identify this cycle's standalone GGUF")
    gate = retention_gate(previous, candidate, exported, new_group=new_group)
    return {
        "version": 1, "cycle_id": manifest["id"], "namespace": request["namespace"],
        "request_hash": manifest["request_hash"], "outcome_sha256": outcome_hash,
        "adapter_digest": current_adapter, "gguf_digest": current_gguf,
        "parent_cycle": parent_id, "parent_outcome_sha256": parent_outcome_hash,
        "fixture_hash": fingerprint(items), "items": items, "reports": reports,
        "gate": gate, "status": "passed" if gate["passed"] else "rejected",
        "activation": "not_activated",
    }


def persist_assessment(directory: Path, assessment: dict) -> Path:
    """Publish once with link(2); differing retries cannot overwrite evidence."""
    # Recheck bindings immediately before publication, including idempotent retry.
    reports = assessment["reports"]
    current = build_assessment(directory, assessment["items"], reports["previous"],
        reports["candidate"], reports["exported"], new_group=assessment["gate"]["new_group"])
    if current != assessment:
        raise ValueError("cycle changed before assessment publication")
    target = directory / "assessment.json"
    raw = json.dumps(assessment, sort_keys=True, allow_nan=False).encode()
    if len(raw) > MAX_EVIDENCE_BYTES:
        raise ValueError("assessment evidence exceeds 4 MiB")
    fd, temp = tempfile.mkstemp(prefix=".assessment-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temp, target)
        except FileExistsError:
            existing, _ = read_json(target)
            if existing != assessment:
                raise ValueError("cycle already has different assessment evidence")
        fd_dir = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd_dir)
        finally:
            os.close(fd_dir)
    finally:
        os.unlink(temp)
    return target

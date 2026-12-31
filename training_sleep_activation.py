"""Explicit local promotion/rollback for assessed SLEEP candidates.

No daemon is started or model loaded. A per-namespace file lock and generation
CAS serialize reference updates. Registry manifests are copied to cycle-specific
names; weights and prior manifests are retained.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.error
import urllib.request
import uuid

from training_sleep_assessment import build_assessment, read_json

_SLEEP_STEER_NAMESPACE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_MAX_PREVIOUS_STEER_CYCLES = 32
_DEFAULT_HTTP_RESET_TIMEOUT_SEC = 5.0


def file_hash(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("activation artifacts cannot be symlinks")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_text(value: str) -> str:
    value = value.removeprefix("sha256:")
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("invalid registry SHA256 digest")
    return value


def verify_assessment(directory: Path) -> tuple[dict, str]:
    saved, raw = read_json(directory / "assessment.json")
    reports = saved["reports"]
    current = build_assessment(directory, saved["items"], reports["previous"],
        reports["candidate"], reports["exported"], new_group=saved["gate"]["new_group"])
    if saved != current or current["status"] != "passed":
        raise ValueError("promotion requires unchanged, passing assessment evidence")
    return current, hashlib.sha256(raw).hexdigest()


def verify_registry_manifest(models: Path, raw: bytes, expected_gguf: str) -> None:
    manifest = json.loads(raw)
    layers = manifest["layers"]
    allowed = {"application/vnd.ollama.image." + kind for kind in
               ("model", "template", "system", "params", "messages", "license")}
    if manifest.get("schemaVersion") != 2 or any(layer["mediaType"] not in allowed for layer in layers):
        raise ValueError("activation supports only ordinary standalone text GGUF manifests")
    model_layers = [layer for layer in layers if layer["mediaType"] == "application/vnd.ollama.image.model"]
    if (len(model_layers) != 1 or digest_text(model_layers[0]["digest"]) != expected_gguf
        or any(layer["mediaType"] in ("application/vnd.ollama.image.adapter", "application/vnd.ollama.image.projector") for layer in layers)):
        raise ValueError("registry manifest must contain the assessed standalone GGUF")
    for layer in [manifest["config"], *layers]:
        digest = digest_text(layer["digest"])
        blob = models / "blobs" / ("sha256-" + digest)
        if file_hash(blob) != digest:
            raise ValueError("registry blob digest mismatch")
    config_path = models / "blobs" / ("sha256-" + digest_text(manifest["config"]["digest"]))
    config, _ = read_json(config_path)
    if (config.get("model_format") != "gguf" or config.get("remote_host") or config.get("remote_model")
        or config.get("source_dir") or config.get("backend_paths")
        or config.get("modality_backends", {}).get("inference", "") not in ("", "zerollama-runtime")):
        raise ValueError("activation requires a local GGUF inference configuration")


def sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_manifest(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".sleep-manifest-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != raw:
                raise ValueError("pinned sleep tag already contains different content")
        # Persist newly created ancestor directories before publishing a pointer.
        for directory in path.parents:
            sync_directory(directory)
    finally:
        os.unlink(name)


def load_state(namespace: Path) -> dict:
    path = namespace / "active.json"
    if not path.exists():
        return {"version": 1, "generation": 0, "namespace": namespace.name, "current": None, "history": []}
    state, _ = read_json(path)
    if (state.get("version") != 1 or state.get("namespace") != namespace.name
        or type(state.get("generation")) is not int or state["generation"] < 1
        or not isinstance(state.get("history"), list)):
        raise ValueError("invalid sleep activation state")
    return state


def save_state(namespace: Path, state: dict) -> None:
    raw = json.dumps(state, sort_keys=True, allow_nan=False)
    if len(raw.encode()) > 4 * 1024 * 1024:
        raise ValueError("activation history exceeds 4 MiB")
    fd, name = tempfile.mkstemp(prefix=".active-", dir=namespace)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(raw)
            f.flush(); os.fsync(f.fileno())
        os.replace(name, namespace / "active.json")
        sync_directory(namespace)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def checked_namespace(namespace: Path) -> Path:
    namespace = namespace.resolve()
    if namespace.parent.name != "sleep" or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", namespace.name):
        raise ValueError("expected a models/sleep/<namespace> directory")
    if not namespace.is_dir():
        raise ValueError("sleep namespace does not exist")
    return namespace


def pinned_manifest(models: Path, cycle_id: str) -> Path:
    if str(uuid.UUID(cycle_id)) != cycle_id:
        raise ValueError("invalid active cycle ID")
    return models / "manifests" / "registry.ollama.ai" / "library" / ("sleep-" + cycle_id) / "latest"


def _validate_steer_namespace(namespace: str) -> str:
    if namespace == "":
        return "default"
    if not _SLEEP_STEER_NAMESPACE_RE.fullmatch(namespace):
        raise ValueError(f"invalid sleep-steer namespace: {namespace!r}")
    return namespace


def _fast_memory_active_path(models: Path, namespace: str) -> Path:
    """Return the Go sleepsteer.Store active profile path: <models>/sleep-steer/<ns>/active.json."""
    ns = _validate_steer_namespace(namespace)
    return models / "sleep-steer" / ns / "active.json"


def _write_json_atomic(path: Path, payload: dict) -> None:
    raw = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if len(raw.encode("utf-8")) > 4 * 1024 * 1024:
        raise ValueError("fast-memory active profile exceeds 4 MiB")
    fd, name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(name, 0o644)
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _post_fast_memory_reset(ollama_host: str, namespace: str, reason: str) -> dict:
    url = ollama_host.rstrip("/") + "/api/sleep/steer/reset"
    body = json.dumps({"namespace": namespace, "reason": reason}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_DEFAULT_HTTP_RESET_TIMEOUT_SEC) as resp:
        data = resp.read().decode("utf-8")
        return json.loads(data) if data.strip() else {"status": "ok"}


def reset_fast_memory_steering(
    models: Path,
    namespace: str,
    *,
    reason: str,
    ollama_host: str | None = None,
) -> dict | None:
    """Reset active fast-memory sleep-steer vectors after slow-memory consolidation.

    Matches Go's ``server/sleepsteer`` on-disk schema (``ActiveProfile`` in
    ``server/sleepsteer/types.go`` and ``Store.ResetFastMemory`` in
    ``server/sleepsteer/store.go``) rooted at ``<models>/sleep-steer/<namespace>/active.json``.

    When no active profile file exists and ``ollama_host`` is omitted, returns ``None``
    without creating any directories or files.
    """
    ns = _validate_steer_namespace(namespace)
    reason_text = reason.strip()
    host = (ollama_host or "").strip() or None

    steer_root = models / "sleep-steer"
    ns_dir = steer_root / ns
    active_path = _fast_memory_active_path(models, ns)

    for candidate in (steer_root, ns_dir, active_path):
        if candidate.is_symlink():
            raise ValueError("fast-memory steering artifacts cannot be symlinks")

    result: dict | None = None
    if active_path.exists():
        existing, _ = read_json(active_path)
        prev_raw = existing.get("previous_cycle_ids")
        if prev_raw is None:
            prev: list[str] = []
        elif isinstance(prev_raw, list):
            prev = [item for item in prev_raw if isinstance(item, str) and item]
        else:
            raise ValueError("invalid sleep-steer previous_cycle_ids")
        prior_active = existing.get("active_cycle_id")
        if isinstance(prior_active, str) and prior_active:
            prev.append(prior_active)
        if len(prev) > _MAX_PREVIOUS_STEER_CYCLES:
            prev = prev[-_MAX_PREVIOUS_STEER_CYCLES:]
        # Schema matches Go sleepsteer.ActiveProfile (omit activated_at so time.Time unmarshals to zero).
        reset_profile = {
            "namespace": ns,
            "active_cycle_id": "",
            "model_name": "",
            "blob_digest": "",
            "fingerprint": {},
            "neurons": [],
            "previous_cycle_ids": prev,
            "forced": False,
            "reset_reason": reason_text,
        }
        _write_json_atomic(active_path, reset_profile)
        result = dict(reset_profile)

    if host is not None:
        try:
            http_resp = _post_fast_memory_reset(host, ns, reason_text)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if result is None:
                return {"namespace": ns, "reset_reason": reason_text, "http_reset": {"status": "error", "error": str(exc)}}
            result["http_reset"] = {"status": "error", "error": str(exc)}
        else:
            if result is None:
                return http_resp
            result["http_reset"] = {"status": "ok", "response": http_resp}

    return result


def transition(
    namespace: Path,
    *,
    expected_generation: int,
    cycle_id=None,
    rollback=False,
    reset_fast_memory: bool = True,
    ollama_host: str | None = None,
) -> dict:
    namespace = checked_namespace(namespace)
    if type(expected_generation) is not int or expected_generation < 0:
        raise ValueError("expected_generation must be a nonnegative integer")
    models = namespace.parent.parent
    # Readers see either complete state; writers across CLI processes serialize.
    fd = os.open(namespace / ".activation.lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = load_state(namespace)
        if state["generation"] != expected_generation:
            raise ValueError("active generation changed; inspect active.json before retrying")
        if rollback:
            if not state["history"]:
                raise ValueError("no previous sleep deployment to restore")
            target = state["history"][-1]
            cycle_id = target["cycle_id"]
        else:
            target = None
        destination = pinned_manifest(models, cycle_id)
        directory = namespace / cycle_id
        evidence, evidence_digest = verify_assessment(directory)
        if evidence["namespace"] != namespace.name:
            raise ValueError("assessment namespace mismatch")
        current = state["current"]
        if not rollback and (evidence.get("parent_cycle") or None) != (current["cycle_id"] if current else None):
            raise ValueError("candidate parent is not the active cycle")
        expected_digest = digest_text(evidence["reports"]["exported"]["model_digest"])
        if rollback:
            if target["assessment_digest"] != evidence_digest or target["manifest_digest"] != expected_digest:
                raise ValueError("rollback evidence changed")
            raw = destination.read_bytes()
        else:
            # Locate the exact evaluated registry manifest, never reinterpret a
            # mutable tag name or fetch a remote manifest during activation.
            raw = None
            for path in (models / "manifests").glob("*/*/*/*"):
                if path.is_file() and not path.is_symlink():
                    with path.open("rb") as f:
                        candidate = f.read(4 * 1024 * 1024 + 1)
                    if len(candidate) > 4 * 1024 * 1024:
                        continue
                    if hashlib.sha256(candidate).hexdigest() == expected_digest:
                        raw = candidate
                        break
            if raw is None:
                raise ValueError("evaluated manifest is not registered in this local models store")
        if hashlib.sha256(raw).hexdigest() != expected_digest:
            raise ValueError("pinned manifest digest mismatch")
        verify_registry_manifest(models, raw, evidence["gguf_digest"])
        publish_manifest(destination, raw)
        entry = {"cycle_id": cycle_id, "target": "sleep-" + cycle_id + ":latest",
                 "manifest_digest": expected_digest, "assessment_digest": evidence_digest}
        history = state["history"][:-1] if rollback else [*state["history"], *([current] if current else [])]
        new_state = {"version": 1, "generation": state["generation"] + 1,
                     "namespace": namespace.name, "current": entry, "history": history}
        save_state(namespace, new_state)
        if reset_fast_memory:
            reset_fast_memory_steering(
                models,
                namespace.name,
                reason=f"slow-memory sleep {'rollback' if rollback else 'promotion'} to cycle {cycle_id}",
                ollama_host=ollama_host,
            )
        return new_state

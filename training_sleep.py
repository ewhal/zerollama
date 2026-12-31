"""Manual SLEEP-inspired adapter rehearsal; never promotes or registers a model.

Go creates immutable input manifests and owns admission. This worker writes an
atomic outcome so completion survives loss of the in-memory Python queue.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from training_distill import resolve_retention_objective, resolve_teacher_context
from training_replay import mix_retention
from training_sleep_eval import fingerprint
from training_sleep_resources import CycleResources
from training_sleep_environment import runtime_environment


def adapter_digest(path: str | Path) -> str:
    root = Path(path)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not (root / "adapter_config.json").is_file() or not any(
        p.name in ("adapter_model.safetensors", "adapter_model.bin") for p in files
    ):
        raise ValueError("incomplete adapter artifact")
    digest = hashlib.sha256()
    for p in files:
        if p.is_symlink():
            raise ValueError("adapter artifacts must not be symlinks")
        digest.update(str(p.relative_to(root)).encode() + b"\x00")
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\x00")
    return digest.hexdigest()


def gguf_digest(path: str | Path) -> str:
    path = Path(path)
    if path.is_symlink():
        raise ValueError("GGUF artifact must not be a symlink")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("invalid GGUF artifact header")
        f.seek(0)
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_outcome(directory: Path, result: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=".outcome-", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(result, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, directory / "outcome.json")
        fd_dir = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd_dir)
        finally:
            os.close(fd_dir)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def resolve_sleep_learning_rate(value=None):
    if value is None:
        return 2e-4
    if type(value) not in (int, float) or not math.isfinite(value) or not 1e-7 <= value <= 1e-3:
        raise ValueError("learning_rate must be a finite number between 1e-7 and 1e-3")
    return float(value)


def verify_retention_pool(outcome: dict, pool: list) -> None:
    recorded = outcome.get("retention")
    if not pool:
        if recorded:
            raise ValueError("retention pool missing from cycle request")
    elif not isinstance(recorded, dict) or recorded.get("pool_hash") != fingerprint(pool):
        raise ValueError("retention pool does not match training outcome")


def run_sleep(request: dict, *, train, state) -> dict:
    directory = Path(request["output_dir"])
    cycle_id = request["cycle_id"]
    manifest = json.loads((directory / "cycle.json").read_text())
    if manifest["id"] != cycle_id or directory.name != cycle_id:
        raise ValueError("sleep cycle identity mismatch")
    if (directory / "outcome.json").exists():
        # Never repeat a completed update after a duplicate worker delivery.
        return json.loads((directory / "outcome.json").read_text())
    result = {"status": "error", "cycle_id": cycle_id}
    resources = CycleResources().start()
    try:
        with resources.stage("isolate"):
            state.unload_model(reason="sleep_isolate_candidate")
        with resources.stage("prepare"):
            learning_rate = resolve_sleep_learning_rate(request.get("learning_rate"))
            retention = request.get("retention_examples") or []
            recipe = request.get("recipe") or "sft_rehearsal_v1"
            objective, retention_weight = resolve_retention_objective(request, recipe=recipe)
            if "request" in manifest:
                saved = manifest["request"]
                if (saved.get("retention_examples") or []) != retention:
                    raise ValueError("retention pool differs from cycle manifest")
                if resolve_retention_objective(saved, recipe=saved.get("recipe")) != (objective, retention_weight):
                    raise ValueError("retention objective or weight differs from cycle manifest")
            export_quant = request.get("export_quant") or "q4_k_m"
            if export_quant not in ("f16", "q8_0", "q4_k_m"):
                raise ValueError("export_quant must be f16, q8_0, or q4_k_m")
            if request.get("export_quant") and not request.get("export_gguf"):
                raise ValueError("export_quant requires export_gguf")
            if request.get("adapter_path"):
                if adapter_digest(request["adapter_path"]) != request["adapter_digest"]:
                    raise ValueError("parent adapter digest mismatch")
                parent_dir = Path(request["adapter_path"]).resolve().parent
                parent = json.loads((parent_dir / "outcome.json").read_text())
                if (parent.get("status") != "ok" or parent.get("cycle_id") != parent_dir.name
                    or parent.get("adapter_digest") != request["adapter_digest"]):
                    raise ValueError("parent outcome does not match the adapter")
                verify_retention_pool(parent, retention)
            rows = mix_retention(request["examples"], (request.get("replay") or []), retention,
                              limit=request["max_examples"], seed=request["seed"])
        payload = {
            "model_name": request["model_name"], "revision": request["revision"],
            "output_dir": str(directory),
            "training_data": rows,
            "max_steps": request["max_steps"], "max_length": request["max_length"],
            "learning_rate": learning_rate,
            "seed": request["seed"], "use_lora": True,
            "use_qlora": request.get("use_qlora", False),
            "batch_size": 1, "gradient_accumulation_steps": 4,
            "completion_only_loss": True, "format": "auto",
            "padding_free": False, "padding_free_flash_attn": False,
            "packing": False, "save_strategy": "no", "strict_max_length": True,
            "export_gguf": request.get("export_gguf", False), "register_model": False,
            "export_quant": export_quant,
        }
        if recipe not in ("sft_rehearsal_v1", "on_policy_distill_v1"):
            raise ValueError("unknown sleep recipe")
        if request.get("teacher_context") and recipe != "on_policy_distill_v1":
            raise ValueError("teacher_context requires on_policy_distill_v1")
        if recipe == "on_policy_distill_v1":
            payload["teacher_context"] = resolve_teacher_context(request.get("teacher_context"))
            payload.update(sleep_recipe=recipe,
                distill_max_tokens=request.get("distill_max_tokens") or 32,
                distill_weight=request.get("distill_weight") or 0.5,
                gradient_checkpointing=False, torch_compile=False)
            if objective:
                payload.update(retention_objective=objective, retention_weight=retention_weight,
                    retention_examples=retention)
        if request.get("adapter_path"):
            payload["initial_adapter"] = request["adapter_path"]
        with resources.stage("train_and_export"):
            trained = train(payload)
        if trained.get("status") != "ok":
            raise RuntimeError(trained.get("error", "training failed"))
        export = trained.get("export", {})
        if payload["export_gguf"] and (
            export.get("status") == "error" or export.get("gguf_error")
            or not export.get("gguf_path") or not Path(export["gguf_path"]).is_file()
        ):
            raise RuntimeError(f"candidate export failed: {export}")
        result = {
            "status": "ok", "cycle_id": cycle_id, "stage": "candidate",
            "recipe": recipe, "activation": "not_evaluated",
            "adapter_digest": adapter_digest(directory / "lora_adapter"),
            "training": trained, "selected_examples": len(rows),
            "selected_sources": sorted({e["source_id"] for e in rows}),
            "dataset_token_upper_bound": len(rows) * request["max_length"],
            "training_token_upper_bound": request["max_steps"] * 4 * request["max_length"],
        }
        if recipe == "on_policy_distill_v1":
            # Mixed row: student KL + SFT and teacher KL. Anchor: two KL passes.
            result["training_token_upper_bound"] *= 5 if objective else 3
            rollouts = 2 if objective else 1
            result["generation_token_upper_bound"] = request["max_steps"] * 4 * payload["distill_max_tokens"] * rollouts
        if retention:
            retention_sources = {e["source_id"] for e in retention}
            result["retention"] = {"pool_hash": fingerprint(retention),
                "pool_examples": len(retention), "mix_policy": "bounded_quarter_v1",
                "selected_sources": sorted(e["source_id"] for e in rows if e["source_id"] in retention_sources)}
        if payload["export_gguf"]:
            gguf = Path(export["gguf_path"])
            relative = gguf.resolve().relative_to(directory.resolve())
            result["gguf_digest"] = gguf_digest(gguf)
            result["gguf_relative_path"] = relative.as_posix()
    except Exception as exc:
        result = {"status": "error", "cycle_id": cycle_id, "error": str(exc)}
    finally:
        try:
            with resources.stage("release"):
                state.unload_model(reason="sleep_release_candidate")
        except Exception as exc:
            prior = result.get("error")
            error = f"candidate release failed: {exc}"
            result = {"status": "error", "cycle_id": cycle_id,
                      "error": f"{prior}; {error}" if prior else error}
        finally:
            result["resources"] = resources.finish()
            result["environment"] = runtime_environment()
    write_outcome(directory, result)
    return result

"""Health and KV snapshot builders for InferenceEngine (R3 refactor).

Kept in a mixin so ``runtime/runtime/engine.py`` focuses on load, admission,
and decode orchestration while preserving all ``InferenceEngine`` methods and
``runtime.engine.*`` monkeypatch points used by tests.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from runtime.worker.factory import LlamaBackendKind
from runtime.worker.llama_server import LlamaServerError


class EngineHealthMixin:
    """Health, readiness, and KV diagnostic snapshot methods for InferenceEngine."""

    def _health_llama_backend(self) -> str:
        try:
            return self._resolved_llama_backend().value
        except LlamaServerError:
            raw = str(self.config.llama_backend or "subprocess").strip().lower()
            return raw or "subprocess"

    def _health_llama_cpp(self) -> dict[str, Any] | None:
        if self._resolved_llama_backend() != LlamaBackendKind.LLAMA_CPP_PYTHON:
            return None
        from runtime.worker.llama_cpp_python import llama_cpp_wheel_health

        worker = (
            self._server
            if self._server is not None and self._server.is_running()
            else None
        )
        return llama_cpp_wheel_health(worker)

    def _kv_live_physical_health(self) -> dict[str, Any]:
        from runtime.kv.live_physical import kv_live_physical_health

        return kv_live_physical_health(
            self.config.llama_server_args(),
            default=self.config.llama_parallel_slots,
            backend=self._health_llama_backend(),
        )

    def _health_inprocess_n_seq_max(self) -> int | None:
        """Shared-context sequence count when in-process multi-seq KV is active (>1)."""
        if self._resolved_llama_backend() != LlamaBackendKind.INPROCESS:
            return None
        slots = self._effective_llama_parallel_slots()
        if slots <= 1:
            return None
        srv = self._server
        if srv is None:
            return slots
        session = getattr(srv, "_session", None)
        if session is None:
            return slots
        n = getattr(session, "n_seq_max", None)
        return int(n) if n is not None else slots

    def _health_gguf_path(self) -> Path | None:
        """Loaded model path, else config / model-swap gate (pre-load estimate)."""
        if self._server is not None:
            try:
                resolved = self._server.model.resolve()
                if resolved.is_file():
                    return resolved
            except OSError:
                pass
        if self.config.llama_model:
            p = Path(self.config.llama_model)
            if p.is_file():
                return p
        loaded = self._model_swap.stats().get("loaded_gguf")
        if loaded and loaded != "__default__":
            p = Path(loaded)
            if p.is_file():
                return p
        return None

    def invalidate_health_cache(self) -> None:
        """Drop cached /health after inference or training GPU state changes."""
        with self._health_cache_lock:
            self._health_cache = None
            self._health_cache_at = 0.0

    def health(self) -> dict[str, Any]:
        """Runtime /health snapshot (cached briefly; single-flight rebuild under load)."""
        now = time.monotonic()
        with self._health_cache_lock:
            cached = self._health_cache
            if cached is not None and (now - self._health_cache_at) < self._HEALTH_CACHE_TTL_S:
                return dict(cached)

        with self._health_build_lock:
            now = time.monotonic()
            with self._health_cache_lock:
                cached = self._health_cache
                if cached is not None and (now - self._health_cache_at) < self._HEALTH_CACHE_TTL_S:
                    return dict(cached)
            body = self._health_body()
            with self._health_cache_lock:
                self._health_cache = body
                self._health_cache_at = time.monotonic()
            return dict(body)

    def _health_body(self) -> dict[str, Any]:
        import runtime.engine as _eng

        waiting = len(self.scheduler.waiting)
        running = len(self.scheduler.running)
        mem = _eng.read_host_memory()
        host_mem: dict[str, Any] | None = None
        if mem is not None:
            host_mem = {
                "available": _eng.format_bytes(mem.available_bytes),
                "swap_free": _eng.format_bytes(mem.swap_free_bytes),
                "load_budget": _eng.format_bytes(mem.load_budget_bytes),
            }
        dev_indices = _eng.llama_vram_device_indices(
            self.config.main_gpu,
            self.config.tensor_parallel,
            self.config.device_count,
        )
        free_by_dev = _eng.nvidia_free_vram_by_device(dev_indices)
        gpu_free_bottleneck = (
            min(free_by_dev.values()) if free_by_dev else None
        )
        gpu_mem: list[dict[str, Any]] | None = None
        if free_by_dev:
            probe = _eng.active_vram_probe()
            gpu_mem = [
                {
                    "device": idx,
                    "free": _eng.format_bytes(free_by_dev[idx]),
                    **({"probe": probe} if probe and idx == dev_indices[0] else {}),
                }
                for idx in dev_indices
                if idx in free_by_dev
            ]
        vram_est: dict[str, Any] | None = None
        vram_budget: dict[str, Any] | None = None
        model_path = self._health_gguf_path()
        if model_path is not None:
            vram_est, vram_budget = self.vram_estimate_and_budget(
                model_path,
                prefer_loaded_num_ctx=True,
            )
        from runtime.batch_invariant import batch_invariant_health
        from runtime.go_coordination import go_coordination_health

        go_coord = go_coordination_health()
        admission = self.coordinator.policy_snapshot(
            waiting=waiting,
            running=running,
            gpu_free_bytes=gpu_free_bottleneck,
        )
        if vram_budget:
            admission["vram_load_fits"] = vram_budget.get("fits")
            admission["vram_load_fits_margin"] = vram_budget.get("fits_with_margin")
            if "admission_fits" in vram_budget:
                admission["vram_admission_fits"] = vram_budget["admission_fits"]
        from runtime.gpu_vram import (
            shared_interpreter_embedded,
            vram_probe_effective,
            vram_probe_mode,
        )

        from runtime.autoconfig import autoconfig_health

        llama_cpp_health = self._health_llama_cpp()
        # WHY ctypes getenv: training may Py_Initialize first, freezing Python's
        # os.environ. Go then setenv(ZEROLLAMA_RUNTIME_EMBED_BOOT) for stale-listener
        # detection; os.environ.get misses it and Go never publishes BaseURL.
        embed_boot = os.environ.get("ZEROLLAMA_RUNTIME_EMBED_BOOT", "").strip()
        if not embed_boot:
            embed_boot = _eng._c_environ_get("ZEROLLAMA_RUNTIME_EMBED_BOOT")
            if embed_boot:
                os.environ["ZEROLLAMA_RUNTIME_EMBED_BOOT"] = embed_boot
        body: dict[str, Any] = {
            "status": "ok",
            "autoconfig": autoconfig_health(main_gpu=self.config.main_gpu),
            "inference_state": self.coordinator.state.value,
            "accepts_new_loads": self.coordinator.accepts_new_loads(),
            "admission": admission,
            "go_coordination": go_coord if go_coord else None,
            "model_swap": self._model_swap.stats(),
            "shared_interpreter": shared_interpreter_embedded(),
            "vram_probe_mode": vram_probe_mode(),
            "vram_probe_effective": vram_probe_effective(),
            "host_memory": host_mem,
            "gpu_memory": gpu_mem,
            "vram_estimate": vram_est,
            "vram_budget": vram_budget,
            "vram_autotune": _eng._vram_autotune_for_health(),
            "vram_num_ctx_policy": _eng._vram_num_ctx_policy_for_health(),
            "vram_calibration": _eng._vram_calibration_for_health(),
            "waiting": waiting,
            "running": running,
            "fifo_runtime_oldest": self.scheduler.oldest_waiting_fifo_seq(),
            "kv": _eng.kv_backend_health(),
            "kv_bind": self._kv_bind_health(),
            "kv_physical": self._kv_physical_health(),
            "kv_scheduler_tick": self._kv_scheduler_tick_health(),
            "kv_native_scheduler_tick": self.loop.last_scheduler_tick,
            "kv_physical_recent": self._kv_physical_recent_health(),
            "kv_decode_steps": self._kv_decode_steps_health(),
            "kv_native_stats": self._kv_native_stats_health(),
            "kv_forward_plans": self._kv_forward_plans_health(),
            "kv_continuous_batch": self._kv_continuous_batch_health(),
            "kv_auto_batch": self._kv_auto_batch_health(),
            "batch_invariant": batch_invariant_health(),
            "kv_page_bind": self._kv_page_bind_health(),
            "kv_decode_loop": self._kv_decode_loop_health(),
            "kv_resume": self._kv_resume_health(),
            "kv_live_physical": self._kv_live_physical_health(),
            "kv_scheduler": _eng.kv_scheduler_snapshot(
                self.scheduler,
                self.pools,
                block_size=self.config.block_size,
                slot_snapshot=(
                    self.loop.slot_snapshot()
                    if self.loop.assign_llama_slots
                    else None
                ),
                llama_parallel_slots=self._effective_llama_parallel_slots(),
            ),
            "kv_pools": [
                {
                    "device_id": p.device_id,
                    "num_blocks": p.num_blocks,
                    "block_size": p.block_size,
                    "free": p.num_free,
                    "utilization": round(p.utilization, 4),
                }
                for p in self.pools
            ],
            "llama_server": self._server is not None and self._server.is_running(),
            "llama_server_status": self._llama_server_status_health(),
            "llama_backend": self._health_llama_backend(),
            "llama_backend_source": _eng.llama_backend_source(self.config),
            "llama_backend_requested": self._requested_llama_backend().value,
            "llama_backend_fallback": self._llama_backend_override is not None,
            "kv_inprocess_n_seq_max": self._health_inprocess_n_seq_max(),
            "loaded_vram_num_ctx": self._loaded_vram_num_ctx,
            "llama_model": str(self.config.llama_model)
            if self.config.llama_model
            else None,
            "tensor_parallel": self.config.tensor_parallel,
            "split_mode": self.config.split_mode,
            "speculative_method": self.config.speculative.method,
            "llama_spec_type": self.config.speculative.method,
        }
        if embed_boot:
            body["embed_boot"] = embed_boot
        if llama_cpp_health is not None:
            body["llama_cpp"] = llama_cpp_health
        if self.config.gpu_profile:
            body["gpu_profile"] = self.config.gpu_profile
        from runtime.llama_fork import fork_health

        body["llama_fork"] = fork_health(
            llama_server_bin=self.config.llama_server_bin
        )
        from runtime.llama_cpp_unified import unified_health

        body["llama_cpp_unified"] = unified_health(
            llama_cpp_root=self.config.llama_cpp_root,
            llama_server_bin=self.config.llama_server_bin,
        )
        from runtime.llama_patch_health import llama_patch_health_summary

        body["llama_patches"] = llama_patch_health_summary()
        from runtime.cache_bridge import cache_health
        from runtime.speculative import resolve_method

        draft: Path | None = None
        spec = self.config.speculative
        if (
            spec.draft_model is not None
            and spec.draft_model.is_file()
            and resolve_method(spec.method).startswith("draft")
        ):
            draft = spec.draft_model
        body["llama_cache"] = cache_health(
            model_path,
            self.config.llama_server_args(),
            draft_model=draft,
            num_ctx=self._loaded_vram_num_ctx,
            spec_method=self.config.speculative.method,
        )
        from runtime.readiness import compute_readiness

        body.update(compute_readiness(body))
        return body

    def _llama_server_status_health(self) -> dict[str, Any] | None:
        srv = self._server
        if srv is None:
            return None
        snap = getattr(srv, "status_snapshot", None)
        if callable(snap):
            return snap()
        running = srv.is_running() if hasattr(srv, "is_running") else False
        return {"running": running, "died": not running, "reachable": None}

    def _inprocess_session_for_health(self) -> Any | None:
        """Loaded in-process ``LlamaLoadedSession`` (weights in VRAM), if any."""
        if self._resolved_llama_backend() != LlamaBackendKind.INPROCESS:
            return None
        srv = self._server
        if srv is None or not srv.is_running():
            return None
        return getattr(srv, "_session", None)

    def _inprocess_ctx_for_health(self) -> tuple[Any, Any] | None:
        """``(lib, ctx)`` when multi-seq shared context is active."""
        session = self._inprocess_session_for_health()
        if session is None:
            return None
        ctx = getattr(session, "_ctx", None)
        if ctx is None:
            return None
        lib = getattr(session, "_lib", None)
        if lib is None:
            return None
        return lib, ctx

    def _kv_bind_health(self) -> dict[str, Any]:
        from runtime.kv.bind import kv_bind_health
        from runtime.kv.page_bind import page_bind_stats
        from runtime.kv.physical import kv_bind_physical_level

        backend = self._health_llama_backend()
        inprocess_loaded = self._inprocess_session_for_health() is not None
        stats = page_bind_stats()
        physical_bound = bool(stats.get("physical_pages_bound"))
        tensor_bound = bool(stats.get("tensor_pages_bound"))
        level = kv_bind_physical_level(
            backend, inprocess_weights_loaded=inprocess_loaded
        )
        if physical_bound:
            level = "physical"
        elif tensor_bound:
            level = "tensor"
        return kv_bind_health(
            llama_backend=backend,
            assign_llama_slots=self.loop.assign_llama_slots,
            parallel_slots=self._effective_llama_parallel_slots(),
            physical_bind_level=level,
            physical_pages_bound=physical_bound,
        )

    def _kv_physical_health(self) -> dict[str, Any] | None:
        from runtime.kv.physical import (
            kv_physical_health,
            kv_physical_health_pa_only,
        )

        session = self._inprocess_session_for_health()
        if session is None:
            return None
        running = list(self.scheduler.running)
        block_size = self.config.block_size
        pair = self._inprocess_ctx_for_health()
        if pair is not None:
            lib, ctx = pair
            return kv_physical_health(
                inprocess_ctx=ctx,
                lib=lib,
                running=running,
                block_size=block_size,
            )
        return kv_physical_health_pa_only(running, block_size=block_size)

    def _kv_scheduler_tick_health(self) -> dict[str, int | str]:
        from runtime.kv.native_tick import scheduler_tick_health

        return scheduler_tick_health(self.loop.last_scheduler_tick)

    def _kv_physical_recent_health(self) -> list[dict[str, Any]]:
        from runtime.kv.physical import recent_alignments

        return recent_alignments()

    def _kv_decode_steps_health(self) -> dict[str, int | str | bool] | None:
        from runtime.kv.native_decode import decode_steps_health

        return decode_steps_health(llama_backend=self._health_llama_backend())

    def _kv_native_stats_health(self) -> dict[str, int] | None:
        from runtime.kv.native_stats import native_kv_stats

        return native_kv_stats()

    def _kv_forward_plans_health(self) -> list[dict[str, Any]]:
        from runtime.kv.forward_plan import kv_forward_plans_for_requests
        from runtime.kv.page_migration_plan import migration_plan_summary
        from runtime.kv.physical import current_pos_by_request_from_physical

        pos_by_id = current_pos_by_request_from_physical(self._kv_physical_health())
        reqs = list(self.scheduler.waiting) + list(self.scheduler.running)
        plans = kv_forward_plans_for_requests(
            reqs,
            block_size=self.config.block_size,
            current_pos_by_request_id=pos_by_id or None,
        )
        probe_by_slot = self._tensor_probe_by_running_kv_slot()
        layers_expected = self._tensor_layers_expected_for_health()
        last_probe_row = None
        for plan in plans:
            if plan.get("state") != "running":
                continue
            slot = plan.get("kv_slot")
            if slot is None:
                continue
            probe = probe_by_slot.get(int(slot))
            if not probe:
                if last_probe_row is None:
                    from runtime.kv.page_bind import page_bind_last_probe_row_for_health

                    last_probe_row = page_bind_last_probe_row_for_health()
                if (
                    last_probe_row is not None
                    and int(last_probe_row["kv_slot"]) == int(slot)
                ):
                    probe = last_probe_row["probe"]
            if not probe:
                continue
            summary = migration_plan_summary(
                probe,
                block_size=self.config.block_size,
                kv_slot=int(slot),
                tensor_layers_expected=layers_expected,
            )
            if summary:
                plan["page_migration_summary"] = summary
        return plans

    def _tensor_layers_expected_for_health(self) -> int | None:
        """Expected full-attention layer count for hybrid models (v36/v40)."""
        try:
            gguf = self._health_gguf_path()
            if gguf is None:
                return None
            from runtime.gguf_estimate import gguf_arch_hints
            from runtime.kv.hybrid_kv_coordinator import build_hybrid_kv_coordinator

            coord = build_hybrid_kv_coordinator(
                gguf_arch_hints(gguf),
                self.config.num_ctx if self.config else None,
            )
            if coord.kind in ("hybrid", "sliding_window"):
                return coord.full_layer_count
        except Exception:
            pass
        return None

    def _tensor_probe_by_running_kv_slot(self) -> dict[int, dict[str, Any]]:
        """Live tensor probes keyed by kv_slot for running requests."""
        from runtime.kv.page_bind import page_bind_tensor_probe_for_ctx
        from runtime.kv.tensor_probe import tensor_probe_available

        out: dict[int, dict[str, Any]] = {}
        if not tensor_probe_available():
            return out
        pair = self._inprocess_ctx_for_health()
        if pair is None:
            return out
        lib, ctx = pair
        seen: set[int] = set()
        for req in self.scheduler.running:
            slot = req.kv_slot
            if slot is None or slot < 0 or slot in seen:
                continue
            seen.add(slot)
            probe = page_bind_tensor_probe_for_ctx(
                lib, ctx, seq_id=slot, kv_slot=slot
            )
            if probe:
                out[slot] = probe
        return out

    def _kv_continuous_batch_health(self) -> dict[str, Any]:
        from runtime.kv.forward_plan import kv_continuous_batch_forward_plan
        from runtime.kv.physical import current_pos_by_request_from_physical

        running = list(self.scheduler.running)
        pos_by_id = current_pos_by_request_from_physical(self._kv_physical_health())
        return kv_continuous_batch_forward_plan(
            running,
            block_size=self.config.block_size,
            current_pos_by_request_id=pos_by_id or None,
            parallel_slots=self._effective_llama_parallel_slots(),
        )

    def _kv_auto_batch_health(self) -> dict[str, Any]:
        from runtime.kv.auto_batch import native_auto_batch_enabled
        from runtime.kv.stream_auto_batch import native_stream_auto_batch_enabled

        out: dict[str, Any] = {
            "non_stream": self._auto_batch.stats(),
            "stream": self._stream_auto_batch.stats(),
        }
        if not native_auto_batch_enabled():
            out["non_stream"].setdefault(
                "note",
                "set ZEROLLAMA_KV_AUTO_BATCH=1 + inprocess multiseq + linked batch decode",
            )
        if not native_stream_auto_batch_enabled():
            out["stream"].setdefault(
                "note",
                "set ZEROLLAMA_KV_AUTO_BATCH_STREAM=1 + inprocess multiseq + linked batch decode",
            )
        return out

    def _kv_page_bind_health(self) -> dict[str, Any]:
        from runtime.kv.backend import native_available
        from runtime.kv.page_bind import (
            page_bind_health,
            page_bind_tensor_probe_for_ctx,
        )

        # WHY only probe running requests: slot 0 with no active bind would
        # return aligned=True trivially and mislead the operator into thinking
        # a live seq has been verified.  Omit probe when nothing is running.
        tensor_probe = None
        probe_kv_slot: int | None = None
        pair = self._inprocess_ctx_for_health()
        if pair is not None:
            lib, ctx = pair
            for req in self.scheduler.running:
                slot = req.kv_slot
                if slot is not None and slot >= 0:
                    probe_kv_slot = slot
                    tensor_probe = page_bind_tensor_probe_for_ctx(
                        lib, ctx, seq_id=slot, kv_slot=slot
                    )
                    break

        # v36: resolve GGUF layer-group coordinator so page_bind_health can emit
        # kv_full_layers / kv_swa_layers / tensor_layers_expected.
        # WHY lazy + best-effort: the coordinator is a read-only GGUF parse; errors
        # must not break /health when the model file is temporarily unavailable.
        kv_coordinator = None
        try:
            gguf = self._health_gguf_path()
            if gguf is not None:
                from runtime.gguf_estimate import gguf_arch_hints
                from runtime.kv.hybrid_kv_coordinator import build_hybrid_kv_coordinator

                arch = gguf_arch_hints(gguf)
                num_ctx = self.config.num_ctx if self.config else None
                kv_coordinator = build_hybrid_kv_coordinator(arch, num_ctx)
        except Exception:
            pass

        return page_bind_health(
            native_ext_available=native_available(),
            tensor_probe=tensor_probe,
            kv_coordinator=kv_coordinator,
            kv_slot=probe_kv_slot,
            block_size=self.config.block_size,
            overlay_bind_donor_id=self._kv_overlay_donor_id,
            overlay_donor_base=self._kv_overlay_donor_ptr,
            overlay_donor_size=self._kv_overlay_donor_size,
            overlay_catalog_ctx=self._overlay_catalog_ctx_args(probe_kv_slot),
        )

    def _overlay_catalog_ctx_args(
        self, kv_slot: int | None
    ) -> tuple[int, int, int] | None:
        """``(ctx_ptr, seq_id, kv_slot)`` for v51 donor page catalog, or None."""
        if kv_slot is None or kv_slot < 0:
            return None
        pair = self._inprocess_ctx_for_health()
        if pair is None:
            return None
        from runtime.worker.libllama_ctypes import _ctx_ptr

        ctx_ptr = _ctx_ptr(pair[1])
        if not ctx_ptr:
            return None
        return int(ctx_ptr), int(kv_slot), int(kv_slot)

    def _kv_decode_loop_health(self) -> dict[str, Any]:
        from runtime.kv.native_decode_loop import decode_loop_status

        return decode_loop_status()

    def _kv_resume_health(self) -> dict[str, Any]:
        """In-process KV resume operator probe (Phase 15 v18).

        WHY: v16–v17 resume is session-local on ``LlamaLoadedSession``; without
        this field operators cannot tell whether L3 prefix reuse is armed for
        the loaded in-process model (needs ``llama_parallel_slots > 1``).
        """
        backend = self._health_llama_backend()
        parallel = self._effective_llama_parallel_slots()
        session = self._inprocess_session_for_health()
        owners: dict[str, str] = {}
        if session is not None:
            snap = getattr(session, "resume_owner_snapshot", None)
            if callable(snap):
                owners = {str(slot): owner for slot, owner in snap().items()}
        active = (
            backend == "inprocess"
            and parallel > 1
            and session is not None
            and getattr(session, "_ctx", None) is not None
        )
        note: str | None = None
        if backend != "inprocess":
            note = "subprocess: L3 resume uses llama-server cache_prompt + id_slot"
        elif parallel <= 1:
            note = (
                "single-seq in-process uses per-request ctx; "
                "resume requires llama_parallel_slots>1"
            )
        spec_health = self._prefix_cache_policy(
            None, self._loaded_vram_num_ctx
        ).to_spec().to_health()
        from runtime.env import (
            kv_unified_enabled,
            kv_unified_operator_note,
            kv_unified_sizing_status,
            kv_unified_source,
        )
        from runtime.kv.prefix_block_pool import build_model_scope, prefix_block_pool_health
        from runtime.kv.radix_prefix_share import radix_share_health

        model_hash = self._model_hash_for_cache()
        scope = build_model_scope(model_hash=model_hash) if model_hash else None
        block_pool_health = prefix_block_pool_health(model_scope=scope)
        block_pool_health["radix_share"] = radix_share_health(model_scope=scope)
        session_unified = bool(getattr(session, "kv_unified", False)) if session else False
        unified = session_unified or kv_unified_enabled()
        out = {
            "active": active,
            "llama_parallel_slots": parallel,
            "owners_by_slot": owners,
            "subprocess_slot_seq_pos": self._subprocess_slots.snapshot()
            if backend == "subprocess"
            else {},
            "owner_key_pinned": "cache:{prompt_cache_key}",
            "owner_key_unpinned": "request_id",
            "note": note,
            "prefix_cache_spec": spec_health,
            "prefix_block_pool": block_pool_health,
            "kv_unified": unified,
            "kv_unified_source": kv_unified_source(),
        }
        # v54/v55/v57: advisory note + sizing probe + idle purge stats when unified.
        if unified:
            out["kv_unified_note"] = kv_unified_operator_note()
            sizing = kv_unified_sizing_status(
                n_ctx=self._loaded_vram_num_ctx, n_parallel=parallel
            )
            if sizing is not None:
                out["kv_unified_sizing"] = sizing
            from runtime.kv.idle_slot_purge import idle_slot_purge_health

            out["kv_unified_idle_purge"] = idle_slot_purge_health()
        from runtime.kv.l3_r6_readiness import l3_r6_metadata_readiness

        out["l3_r6_metadata"] = l3_r6_metadata_readiness(
            n_ctx=self._loaded_vram_num_ctx,
            n_parallel=parallel,
            backend=backend,
        )
        return out

    def kv_snapshot(self) -> dict[str, Any]:
        """KV-focused subset for ``/internal/kv-snapshot`` (loopback debug)."""
        return {
            "kv": self.health().get("kv"),
            "kv_bind": self._kv_bind_health(),
            "kv_scheduler": self.health().get("kv_scheduler"),
            "kv_physical": self._kv_physical_health(),
            "kv_physical_recent": self._kv_physical_recent_health(),
            "kv_scheduler_tick": self._kv_scheduler_tick_health(),
            "kv_decode_steps": self._kv_decode_steps_health(),
            "kv_native_stats": self._kv_native_stats_health(),
            "kv_forward_plans": self._kv_forward_plans_health(),
            "kv_continuous_batch": self._kv_continuous_batch_health(),
            "kv_auto_batch": self._kv_auto_batch_health(),
            "kv_page_bind": self._kv_page_bind_health(),
            "kv_page_migration": self._kv_page_migration_snapshot(),
            "overlay_page_catalog": self._overlay_page_catalog_snapshot(),
            "kv_decode_loop": self._kv_decode_loop_health(),
            "kv_resume": self._kv_resume_health(),
            "kv_live_physical": self._kv_live_physical_health(),
        }

    def _overlay_page_catalog_snapshot(self) -> dict[str, Any] | None:
        """v51: full donor page→offset catalog for loopback debug."""
        if not self._kv_overlay_donor_ptr or not self._kv_overlay_donor_size:
            return None
        from runtime.kv.overlay_bind import donor_buffer_status, overlay_bind_enabled
        from runtime.kv.overlay_page_catalog import build_overlay_page_catalog
        from runtime.kv.page_bind import page_bind_tensor_probe_for_ctx

        if not overlay_bind_enabled() or self._kv_overlay_donor_id is None:
            return None
        status = donor_buffer_status(int(self._kv_overlay_donor_id))
        if not status or not status.get("bound"):
            return {
                "bound": False,
                "note": "donor registered but not consumed by KV alloc",
                "donor_bytes": int(self._kv_overlay_donor_size),
            }
        pair = self._inprocess_ctx_for_health()
        if pair is None:
            return {
                "bound": True,
                "note": "no in-process ctx for page_map",
                "donor_bytes": int(self._kv_overlay_donor_size),
            }
        from runtime.worker.libllama_ctypes import _ctx_ptr

        ctx_ptr = _ctx_ptr(pair[1])
        if not ctx_ptr:
            return None
        kv_slot: int | None = None
        probe: dict[str, Any] | None = None
        for req in self.scheduler.running:
            slot = req.kv_slot
            if slot is not None and slot >= 0:
                kv_slot = int(slot)
                probe = page_bind_tensor_probe_for_ctx(
                    pair[0], pair[1], seq_id=slot, kv_slot=slot
                )
                break
        if kv_slot is None:
            return {
                "bound": True,
                "note": "no running request with kv_slot",
                "donor_bytes": int(self._kv_overlay_donor_size),
            }
        catalog = build_overlay_page_catalog(
            donor_base=int(self._kv_overlay_donor_ptr),
            donor_size=int(self._kv_overlay_donor_size),
            ctx_ptr=int(ctx_ptr),
            seq_id=kv_slot,
            kv_slot=kv_slot,
            block_size=int(self.config.block_size),
            probe=probe,
            max_pages=None,
            include_pages=True,
        )
        if catalog is None:
            return None
        catalog["bound"] = True
        return catalog

    def _page_migration_summary_for_probe(
        self,
        probe: dict[str, Any],
        kv_slot: int | None,
    ) -> dict[str, Any] | None:
        """Lightweight migration summary for snapshot / health (v42)."""
        from runtime.kv.page_bind import page_bind_last_probe_row_for_health
        from runtime.kv.page_migration_plan import migration_plan_summary

        slot = kv_slot
        if slot is None:
            row = page_bind_last_probe_row_for_health()
            if row is not None:
                slot = int(row["kv_slot"])
        if slot is None or slot < 0:
            return None
        return migration_plan_summary(
            probe,
            block_size=self.config.block_size,
            kv_slot=int(slot),
            tensor_layers_expected=self._tensor_layers_expected_for_health(),
        )

    def _kv_page_migration_snapshot(self) -> dict[str, Any] | None:
        """Export v38 copy descriptors for live bound pages (v39 loopback debug).

        WHY on kv_snapshot not /health: migration plans include raw pointers and
        can be large (pages × layers); keep /health lightweight for polling.

        v42 adds ``migration_summary`` on every branch so idle post-decode snapshots
        still report page/layer bind progress without building pages×layers plans.
        """
        from runtime.kv.page_bind import (
            page_bind_last_probe_row_for_health,
            page_bind_last_tensor_probe_for_health,
            page_bind_tensor_probe_for_ctx,
        )
        from runtime.kv.page_migration_plan import (
            build_page_migration_plan,
            migration_include_pointers,
            prepare_migration_plan_for_export,
        )
        from runtime.kv.tensor_probe import tensor_probe_available

        if not tensor_probe_available():
            return None

        pair = self._inprocess_ctx_for_health()

        def _with_summary(
            payload: dict[str, Any], probe: dict[str, Any], slot: int | None
        ) -> dict[str, Any]:
            summary = self._page_migration_summary_for_probe(probe, slot)
            if summary:
                payload["migration_summary"] = summary
            return payload

        if pair is None:
            row = page_bind_last_probe_row_for_health()
            probe = page_bind_last_tensor_probe_for_health()
            if probe is None:
                return None
            slot = int(row["kv_slot"]) if row else None
            return _with_summary(
                {
                    "active": False,
                    "source": "last_tensor_probe",
                    "note": "no in-process ctx; summary from last decode probe only",
                    "probe": probe,
                },
                probe,
                slot,
            )

        lib, ctx = pair
        probe: dict[str, Any] | None = None
        kv_slot: int | None = None
        seq_id: int | None = None
        for req in self.scheduler.running:
            slot = req.kv_slot
            if slot is not None and slot >= 0:
                kv_slot = slot
                seq_id = slot
                probe = page_bind_tensor_probe_for_ctx(
                    lib, ctx, seq_id=slot, kv_slot=slot
                )
                break

        if probe is None or kv_slot is None or seq_id is None:
            row = page_bind_last_probe_row_for_health()
            probe = page_bind_last_tensor_probe_for_health()
            if probe is None:
                return None
            slot = int(row["kv_slot"]) if row else None
            payload: dict[str, Any] = {
                "active": False,
                "source": "last_tensor_probe",
                "note": "no running request with kv_slot",
                "probe": probe,
            }
            if slot is not None and slot >= 0:
                payload["kv_slot"] = slot
            try:
                ctx_ptr = int(ctx) if isinstance(ctx, int) else int(getattr(ctx, "value", 0) or 0)
            except (TypeError, ValueError):
                ctx_ptr = 0
            if ctx_ptr and slot is not None and slot >= 0:
                plan = build_page_migration_plan(
                    ctx_ptr,
                    slot,
                    slot,
                    block_size=self.config.block_size,
                    probe=probe,
                )
                if plan is not None:
                    payload["plan_available"] = True
                    payload["plan"] = prepare_migration_plan_for_export(plan)
                    payload["pointers_redacted"] = not migration_include_pointers()
                else:
                    payload["plan_available"] = False
            return _with_summary(payload, probe, slot)

        try:
            ctx_ptr = int(ctx) if isinstance(ctx, int) else int(getattr(ctx, "value", 0) or 0)
        except (TypeError, ValueError):
            return None

        plan = build_page_migration_plan(
            ctx_ptr,
            seq_id,
            kv_slot,
            block_size=self.config.block_size,
            probe=probe,
        )
        if plan is None:
            return _with_summary(
                {
                    "active": True,
                    "kv_slot": kv_slot,
                    "source": "live_probe",
                    "plan_available": False,
                    "note": "tensor/physical bind not complete — no writable page map yet",
                    "probe": probe,
                },
                probe,
                kv_slot,
            )
        return _with_summary(
            {
                "active": True,
                "kv_slot": kv_slot,
                "source": "live_probe",
                "plan_available": True,
                "plan": prepare_migration_plan_for_export(plan),
                "pointers_redacted": not migration_include_pointers(),
            },
            probe,
            kv_slot,
        )

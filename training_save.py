"""Post-training SFT save, result assembly, and optional export/registration tail (R8).

Why separate from training.py:
  - Keeps process_training_request focused on model load, dataset/collator setup, and
    the Trainer.train() call instead of mixing training execution with artifact save,
    result dict assembly, and T7 Modelfile/GGUF export orchestration.
  - Pure-Python module with no top-level PyTorch/Transformers imports so unit tests
    can exercise the save/export tail directly in bare CI environments.
"""

from __future__ import annotations

import os
import traceback
from typing import Any, Callable, Dict, Optional

ProgressFn = Callable[[float, str], None]
UnloadFn = Callable[[], None]


def _emit_progress(progress: Optional[ProgressFn], pct: float, message: str) -> None:
    if progress is not None:
        progress(pct, message)


def save_lora_adapter(model: Any, tokenizer: Any, output_dir: str) -> str:
    """Save the trained adapter and tokenizer under ``<output_dir>/lora_adapter``."""
    adapter_path = os.path.join(output_dir, "lora_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    return adapter_path


def build_sft_result(
    *,
    output_dir: str,
    adapter_path: str,
    train_loss: Any,
    train_samples: int,
    fmt_mode: str,
    max_length: int,
    packing: bool,
    padding_free: bool,
    padding_free_flash_attn: bool,
    attn_implementation: Optional[str],
    collate_mode: str,
    completion_only: bool,
    gradient_checkpointing: bool,
    optim_name: str,
    gradient_accumulation_steps: int,
) -> Dict[str, Any]:
    """Build the SFT job result payload returned by ``process_training_request``."""
    return {
        "status": "ok",
        "output_dir": output_dir,
        "adapter_path": adapter_path,
        "train_loss": train_loss,
        "train_samples": train_samples,
        "format": fmt_mode,
        "max_length": max_length,
        "packing": packing,
        "padding_free": padding_free,
        "padding_free_flash_attn": padding_free_flash_attn,
        "attn_implementation": attn_implementation or "default",
        "collate": collate_mode,
        # Applied whenever we can split prompt/response (not modelfile).
        "completion_only_loss": bool(completion_only and fmt_mode != "modelfile"),
        "gradient_checkpointing": gradient_checkpointing,
        "optim": optim_name,
        "gradient_accumulation_steps": gradient_accumulation_steps,
    }


def run_optional_export(
    *,
    request: Dict[str, Any],
    model: Any,
    tokenizer: Any,
    model_name: str,
    output_dir: str,
    adapter_path: str,
    progress: Optional[ProgressFn] = None,
    unload_fn: Optional[UnloadFn] = None,
) -> Optional[Dict[str, Any]]:
    """Run T7 register (ADAPTER Modelfile / create) and/or GGUF export if requested.

    Returns ``None`` when neither ``register_model`` nor ``export_gguf`` is requested
    (or when ``run_export`` returns an empty dict). Export failures are caught and
    returned as ``{"status": "error", "error": ...}`` so a completed adapter save is
    preserved.
    """
    if not (request.get("register_model") or request.get("export_gguf")):
        return None
    try:
        from training_export import run_export

        export_info = run_export(
            request=request,
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            output_dir=output_dir,
            adapter_path=adapter_path,
            progress=progress,
            unload_fn=unload_fn,
        )
        return export_info or None
    except Exception as exp_err:
        traceback.print_exc()
        return {"status": "error", "error": str(exp_err)}


def save_and_export_sft(
    *,
    request: Dict[str, Any],
    model: Any,
    tokenizer: Any,
    model_name: str,
    output_dir: str,
    train_loss: Any,
    train_samples: int,
    fmt_mode: str,
    max_length: int,
    packing: bool,
    padding_free: bool,
    padding_free_flash_attn: bool,
    attn_implementation: Optional[str],
    collate_mode: str,
    completion_only: bool,
    gradient_checkpointing: bool,
    optim_name: str,
    gradient_accumulation_steps: int,
    progress: Optional[ProgressFn] = None,
    unload_fn: Optional[UnloadFn] = None,
) -> Dict[str, Any]:
    """Save the LoRA adapter, run optional T7 export/registration, and return the SFT result."""
    _emit_progress(progress, 90.0, "Saving model...")
    adapter_path = save_lora_adapter(model, tokenizer, output_dir)

    result = build_sft_result(
        output_dir=output_dir,
        adapter_path=adapter_path,
        train_loss=train_loss,
        train_samples=train_samples,
        fmt_mode=fmt_mode,
        max_length=max_length,
        packing=packing,
        padding_free=padding_free,
        padding_free_flash_attn=padding_free_flash_attn,
        attn_implementation=attn_implementation,
        collate_mode=collate_mode,
        completion_only=completion_only,
        gradient_checkpointing=gradient_checkpointing,
        optim_name=optim_name,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    export_info = run_optional_export(
        request=request,
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        output_dir=output_dir,
        adapter_path=adapter_path,
        progress=progress,
        unload_fn=unload_fn,
    )
    if export_info:
        result["export"] = export_info

    _emit_progress(progress, 100.0, "Training complete")
    return result

#!/usr/bin/env python3
"""Audit llama/patches/*.patch for topic distribution, file hotspots, and duplicates.

Stdlib-only quilt health checker for zerollama's llama.cpp patch series.

Usage:
    ./scripts/vendor/audit_llama_patches.py
    ./scripts/vendor/audit_llama_patches.py --json
    ./scripts/vendor/audit_llama_patches.py --fail-on-duplicates
    ./scripts/vendor/audit_llama_patches.py --patches-dir llama/patches
"""

from __future__ import annotations

import argparse
import email.header
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ordered topic definitions: (topic_id, target_squashed_patches, description)
TOPIC_SPECS: list[tuple[str, int, str]] = [
    ("neuron-steer", 1, "Single centralized llama-graph hook + C API/server steer state"),
    ("bpe-tokenize", 2, "Unicode SWAR/LUT pretok + llama-vocab id-pair/trie/words-table"),
    ("quant-cuda-metal", 5, "QJL/Polar/TBQ (CPU/CUDA/Metal), native FP8 E4M3/E5M2, backend kernels"),
    ("kv-prefix-reuse", 4, "kv-ext donor bind/grow-shrink/SWA, Radix L3 COW/seq-copy, Kinetic warm-disk"),
    ("ane-dflash", 3, "ANE draft hook/IOSurface, DFlash/gemma4-assistant, Bee B1/DI3/seeded spec"),
    ("multidecode-decisions", 3, "MultiDecode ancestor mask, Laya /v1/decisions, Clef/Strands wires"),
    ("ollama-compat", 2, "Ollama ggml/CGO compat (dev_reset, no-alloc, discovery) + compat loader/mtmd"),
    ("arch-bringup", 2, "Native DCA (hparams/LSE/masks) + optional Kokoro TTS subtree/mount"),
    ("other", 2, "Server scheduling/guardrails (Bee loop guard, DI7 join, shortlist/MoE cache)"),
]

TOPIC_TARGET_COUNTS: dict[str, int] = {t: target for t, target, _ in TOPIC_SPECS}
TOPIC_DESCRIPTIONS: dict[str, str] = {t: desc for t, _, desc in TOPIC_SPECS}

PREFIX_RE = re.compile(r"^(\d+)-")
SUBJECT_RE = re.compile(r"^Subject:\s*(.+)$", re.MULTILINE)
DIFF_PLUS_RE = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.MULTILINE)


def decode_subject(raw: str) -> str:
    """Decode RFC 2047 MIME-encoded git format-patch Subject headers."""
    text = raw.strip()
    # Some double-encoded subjects appear in rebased format-patches; decode up to 2 passes.
    for _ in range(2):
        if "=?" not in text:
            break
        parts = email.header.decode_header(text)
        decoded = []
        for chunk, charset in parts:
            if isinstance(chunk, bytes):
                decoded.append(chunk.decode(charset or "utf-8", errors="replace"))
            else:
                decoded.append(chunk)
        new_text = "".join(decoded)
        if new_text == text:
            break
        text = new_text
    if text.startswith("[PATCH]"):
        text = text[len("[PATCH]") :].strip()
    return text


def extract_touched_files(content: str) -> list[str]:
    """Extract unique repo-relative paths modified by a patch (in order)."""
    seen: set[str] = set()
    files: list[str] = []

    for match in DIFF_GIT_RE.finditer(content):
        path = match.group(2).split("\t", 1)[0].strip()
        if path and path != "/dev/null" and path not in seen:
            seen.add(path)
            files.append(path)

    if not files:
        for match in DIFF_PLUS_RE.finditer(content):
            path = match.group(1).split("\t", 1)[0].strip()
            if path and path != "/dev/null" and path not in seen:
                seen.add(path)
                files.append(path)

    return files


def classify_patch(filename: str, subject: str, touched_files: list[str]) -> str:
    """Assign a patch to one of the 9 canonical consolidation topics."""
    low_name = filename.lower()
    low_subj = subject.lower()
    blob = f"{low_name} {low_subj}"
    files_joined = " ".join(touched_files).lower()

    # 1. neuron-steer (per-arch residual hooks + pre-down mul scaling)
    if "neuron-steer" in low_name or "neuron-mul" in low_name or "neuron_steer" in blob:
        return "neuron-steer"

    # 2. bpe-tokenize (unicode pretok, SWAR, BPE words table, specials trie, pretok_blob)
    if any(
        kw in blob
        for kw in (
            "bpe",
            "pretok",
            "specials-trie",
            "specials trie",
            "specials-byte-trie",
            "specials byte-trie",
            "special-token-partition",
            "special-token partition",
            "unicode:",
            "unicode-",
            "unicode/",
            "src/unicode.h",
            "swar-ascii",
            "swar ascii",
        )
    ):
        return "bpe-tokenize"

    # 3. multidecode-decisions (MultiDecode, Laya /v1/decisions, Clef, Strands)
    if any(
        kw in blob
        for kw in (
            "multidecode",
            "laya",
            "/v1/decisions",
            "--decisions",
            "clef",
            "strands",
        )
    ):
        return "multidecode-decisions"

    # 4. ane-dflash (ANE draft hook/session/IOSurface, dflash, gemma4-assistant, Bee B1, DI3, seeded spec)
    if any(
        kw in blob
        for kw in (
            "ane ",
            "ane-",
            "ane_",
            "dflash",
            "iosurface",
            "hold_ane",
            "gemma4-assistant",
            "accept_by_pos",
            "di3 ",
            "bee b1",
            "adaptive-dflash",
            "adaptive dflash",
            "seeded-speculative",
            "seeded speculative",
        )
    ) or "ane_draft" in files_joined or "dflash-draft" in files_joined:
        return "ane-dflash"

    # 5. kv-prefix-reuse (kv-ext, Radix L3, seq-copy, KV COW, kv grow/shrink, SWA KV, Kinetic prompt cache)
    if any(
        kw in blob
        for kw in (
            "kv-ext",
            "kv_ext",
            "seq-copy",
            "seq_copy",
            "radix",
            "l3-r6b",
            "kv cow",
            "kv grow",
            "kv-grow",
            "swa-kv",
            "swa kv",
            "sliding-window",
            "sliding window",
            "hp_n_swa",
            "v_cells",
            "shared-cells",
            "cell_index_for",
            "ctx-checkpoints",
            "cuda_graph_invalidate",
            "gf_res_prev",
            "kpool",
            "kv cache compile",
            "kv_layer",
            "prompt-cache",
            "prompt cache",
            "prompt-state",
            "prompt state",
            "prompt-marks",
            "prompt marks",
            "prompt's last logits",
            "prompt-s-last-logits",
            "saved-state",
            "saved state",
            "hybrid-prompts",
            "hybrid prompts",
            "cached-prompt",
            "cached prompt",
            "saved-prompt",
            "saved prompt",
            "resumed-prompt",
            "resumed prompt",
            "repeated-prompt",
            "repeated prompt",
            "long-prompt",
            "long prompt",
            "short-window",
            "short window",
            "disk-cache",
            "disk cache",
            "chat-draft",
            "chat draft",
            "gpu-prompt",
            "gpu prompt",
            "swa-cuda",
            "swa cuda",
            "swa-flash-attn",
            "swa flash-attn",
            "session-suffix",
            "session suffix",
        )
    ):
        # Exception: 0001-chore-stage-ollama-compat-kv-ext-for-vendor is staging compat+kv-ext;
        # keep it in ollama-compat if it's the compat staging chore.
        if "ollama-compat" in low_name or "ollama compat" in low_subj:
            return "ollama-compat"
        return "kv-prefix-reuse"

    # 6. arch-bringup (native DCA, Kokoro TTS, moshi, Qwen3-Next MTP, Loyal Hadamard)
    if any(
        kw in blob
        for kw in (
            "kokoro",
            "native-dca",
            "native dca",
            "dual-chunk-attention",
            "dual chunk attention",
            "llama-dca.h",
            "dca-graph",
            "dca graph",
            "dca-and-laya",
            "dca and laya",
            "moshi",
            "graph_mtp",
        )
    ):
        return "arch-bringup"

    # 7. ollama-compat (Ollama CGO/vendor compat, dev_reset, no-alloc, discovery, mtmd, windows/exception)
    if any(
        kw in blob
        for kw in (
            "ollama-compat",
            "ollama compat",
            "compat-loader",
            "compat loader",
            "dev_reset",
            "no-alloc",
            "ollama_vocab",
            "gpu-discovery",
            "gpu discovery",
            "mtmd_input_text",
            "mtmd-audio",
            "string-arr-kv",
            "string arr kv",
            "graph-memory-reporting",
            "graph memory reporting",
            "uncaught-exception",
            "uncaught exception",
            "win-exit",
            "win: exit",
            "equal-full-layer-split",
            "equal full-layer split",
            "zerollama-ggml-scheduler",
            "zerollama ggml scheduler",
        )
    ):
        return "ollama-compat"

    # 8. quant-cuda-metal (QJL/Polar/TBQ, native FP8, Metal/CUDA/HIP/CPU kernels, m4-prefill, UMA GPU, Hadamard)
    if any(
        kw in blob
        for kw in (
            "qjl",
            "polar",
            "tbq",
            "fp8",
            "ggml-cuda",
            "ggml-metal",
            "ggml-cpu",
            "ggml-hip",
            "for-hip",
            "for hip",
            "metal-",
            "metal ",
            "m4-prefill",
            "force_cublas",
            "blackwell",
            "gated_delta_net",
            "gdn ",
            "gdn-",
            "ggml_op_count",
            "ggml_align",
            "argmax",
            "hold_gpu",
            "uma-locals",
            "uma locals",
            "hadamard",
            "eliza-l2",
            "eliza l2",
            "q5_k",
        )
    ):
        return "quant-cuda-metal"

    # 9. other (Bee reasoning loop guard, DI7 prefill join, output-head shortlist, MoE host cache/page-in)
    return "other"


def audit_patches(patches_dir: Path, top_n: int = 15) -> dict[str, Any]:
    patch_paths = sorted(patches_dir.glob("*.patch"))
    if not patch_paths:
        raise FileNotFoundError(f"No *.patch files found in {patches_dir}")

    topic_patches: dict[str, list[dict[str, Any]]] = {t: [] for t, _, _ in TOPIC_SPECS}
    prefix_map: dict[str, list[str]] = defaultdict(list)
    file_counter: Counter[str] = Counter()
    rej_patches: list[str] = []
    rej_only_patches: list[str] = []
    todo_stub_patches: list[str] = []

    for path in patch_paths:
        name = path.name
        content = path.read_text(encoding="utf-8", errors="replace")

        m_prefix = PREFIX_RE.match(name)
        prefix = m_prefix.group(1) if m_prefix else ""
        if prefix:
            prefix_map[prefix].append(name)

        m_subj = SUBJECT_RE.search(content)
        subject = decode_subject(m_subj.group(1)) if m_subj else ""

        touched = extract_touched_files(content)
        for f in touched:
            file_counter[f] += 1

        if any(f.endswith(".rej") for f in touched):
            rej_patches.append(name)
            if touched and all(f.endswith(".rej") for f in touched):
                rej_only_patches.append(name)
        if touched and all(f.endswith(".todo") for f in touched):
            todo_stub_patches.append(name)

        topic = classify_patch(name, subject, touched)
        topic_patches[topic].append(
            {
                "filename": name,
                "prefix": prefix,
                "subject": subject,
                "touched_files": touched,
            }
        )

    duplicates = {
        prefix: sorted(names)
        for prefix, names in sorted(prefix_map.items())
        if len(names) > 1
    }

    total_patches = len(patch_paths)
    # Target count excludes empty topics (if any) using configured topic targets.
    target_total = sum(
        TOPIC_TARGET_COUNTS[t] for t, _, _ in TOPIC_SPECS if len(topic_patches[t]) > 0
    )
    compression_ratio = round(total_patches / target_total, 2) if target_total else 0.0
    reduction_pct = (
        round((1.0 - (target_total / total_patches)) * 100.0, 1)
        if total_patches
        else 0.0
    )

    topics_summary = []
    for topic_id, target_count, desc in TOPIC_SPECS:
        items = topic_patches[topic_id]
        count = len(items)
        effective_target = target_count if count > 0 else 0
        topics_summary.append(
            {
                "topic": topic_id,
                "count": count,
                "pct_of_total": round((count / total_patches) * 100.0, 1)
                if total_patches
                else 0.0,
                "target_squashed": effective_target,
                "ratio": round(count / effective_target, 2)
                if effective_target
                else 0.0,
                "description": desc,
                "patches": [p["filename"] for p in items],
            }
        )

    hotspots = [
        {"file": f, "patch_count": c} for f, c in file_counter.most_common(top_n)
    ]

    return {
        "patches_dir": str(patches_dir),
        "total_patches": total_patches,
        "target_squashed_total": target_total,
        "compression_ratio": compression_ratio,
        "reduction_pct": reduction_pct,
        "duplicate_prefix_count": len(duplicates),
        "duplicate_extra_files": sum(len(v) - 1 for v in duplicates.values()),
        "duplicate_prefixes": duplicates,
        "hygiene": {
            "patches_touching_rej": len(rej_patches),
            "rej_only_ghost_patches": rej_only_patches,
            "todo_stub_patches": todo_stub_patches,
        },
        "topics": topics_summary,
        "hotspots_top": hotspots,
    }


def render_human(report: dict[str, Any]) -> str:
    lines: list[str] = []
    total = report["total_patches"]
    target = report["target_squashed_total"]
    ratio = report["compression_ratio"]
    red = report["reduction_pct"]

    lines.append(f"=== llama.cpp Patch Quilt Audit ({report['patches_dir']}) ===")
    lines.append(
        f"Total patches : {total}  ->  Target topic-squashed: {target} "
        f"({ratio:.2f}x compression, -{red:.1f}%)"
    )
    lines.append("")

    lines.append("Topic Breakdown:")
    lines.append(
        f"  {'Topic':<23} {'Count':>5} {'Share':>6} {'Target':>6} {'Ratio':>7}  Notes"
    )
    lines.append("  " + "-" * 94)
    for t in report["topics"]:
        lines.append(
            f"  {t['topic']:<23} {t['count']:>5} {t['pct_of_total']:>5.1f}% "
            f"{t['target_squashed']:>6} {t['ratio']:>6.2f}x  {t['description']}"
        )
    lines.append("  " + "-" * 94)
    lines.append(
        f"  {'TOTAL':<23} {total:>5} {'100.0%':>6} {target:>6} {ratio:>6.2f}x"
    )
    lines.append("")

    lines.append(f"Top {len(report['hotspots_top'])} Most-Patched Files:")
    for idx, h in enumerate(report["hotspots_top"], 1):
        lines.append(f"  {idx:>2}. {h['patch_count']:>3} patches  {h['file']}")
    lines.append("")

    dups = report["duplicate_prefixes"]
    lines.append(
        f"Duplicate Numeric Prefixes: {len(dups)} colliding prefixes "
        f"({report['duplicate_extra_files']} extra colliding files)"
    )
    if dups:
        for prefix, files in dups.items():
            lines.append(f"  {prefix} (x{len(files)}):")
            for f in files:
                lines.append(f"    - {f}")
    else:
        lines.append("  (none)")
    lines.append("")

    hygiene = report["hygiene"]
    lines.append("Quilt Hygiene Findings:")
    lines.append(
        f"  Patches touching *.rej files : {hygiene['patches_touching_rej']}"
    )
    lines.append(
        f"  Ghost *.rej-only patches     : {len(hygiene['rej_only_ghost_patches'])}"
    )
    for f in hygiene["rej_only_ghost_patches"]:
        lines.append(f"    - {f}")
    lines.append(
        f"  *.todo stub-only patches     : {len(hygiene['todo_stub_patches'])}"
    )
    for f in hygiene["todo_stub_patches"]:
        lines.append(f"    - {f}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit llama/patches/*.patch for topic buckets, hotspots, and duplicate prefixes."
    )
    default_dir = Path(__file__).resolve().parents[2] / "llama" / "patches"
    parser.add_argument(
        "--patches-dir",
        type=Path,
        default=default_dir,
        help=f"Directory containing *.patch files (default: {default_dir})",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=15,
        help="Number of touched-file hotspots to report (default: 15)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human summary",
    )
    parser.add_argument(
        "--fail-on-duplicates",
        action="store_true",
        help="Exit with status 2 if duplicate numeric patch prefixes exist",
    )
    args = parser.parse_args(argv)

    try:
        report = audit_patches(args.patches_dir, top_n=args.top)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_human(report))

    if args.fail_on_duplicates and report["duplicate_prefix_count"] > 0:
        if not args.json:
            print(
                f"\nFAIL: found {report['duplicate_prefix_count']} duplicate numeric patch prefix(es)",
                file=sys.stderr,
            )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

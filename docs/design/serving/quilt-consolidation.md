# llama.cpp Patch Quilt Audit & Neuron-Steer Single-Hook Consolidation

**Status:** Design & operator playbook (verified against pin `b13665` / `868803eb50d0c014f8c68a6ab94a877e90920416`)  
**Audit tool:** [`scripts/vendor/audit_llama_patches.py`](../../../scripts/vendor/audit_llama_patches.py) (Python 3 stdlib-only, supports `--json` and `--fail-on-duplicates`)  
**Related:** [`runtime/LLAMA_CPP_PIN.md`](../../../runtime/LLAMA_CPP_PIN.md) · [`docs/design/serving/llama-cpp-pin-ladder.md`](llama-cpp-pin-ladder.md) · [`Makefile.sync`](../../../Makefile.sync)

---

## 1. Executive Summary

`llama/patches/` has grown to **359 `.patch` files** on pin `b13665` (well past the 183-patch baseline documented in `LLAMA_CPP_PIN.md`). Programmatic audit via `./scripts/vendor/audit_llama_patches.py` reveals three structural problems that make every upstream pin bump unnecessarily brittle:

1. **Per-architecture `neuron-steer` sprawl:** **167 patches (46.5% of the quilt)** — 166 `*neuron-steer*.patch` files plus `0194-neuron-mul-pre-down-scale.patch` — exist almost entirely to paste 1–3 lines into 100+ `src/models/*.cpp` files and append `|| arch == LLM_ARCH_<X>` to a single `if` chain inside `src/llama-graph.cpp` (which is touched by **78 patches**, **70** of them `neuron-steer`).
2. **Colliding numeric prefixes:** **4 prefixes collide** across **11 files** (`0001` ×5, `0254` ×2, `0255` ×2, `0256` ×2). Because `Makefile.sync` expands `$(wildcard llama/patches/*.patch)` in lexicographical order, colliding prefixes apply out of dependency order on a clean `make -f Makefile.sync clean apply-patches`.
3. **Rebase residue in the quilt:** **40 patches** touch `*.rej` conflict leftovers (**4** of which are dead `*.rej`-only ghost patches), and **5 patches** (`0114`–`0118`) only add `*.todo` stub files outside `llama.cpp` (`ml/backend/ggml/ggml/src/ggml-metal/m4-prefill-shipped/PATCH_012*.todo`).

Collapsing `neuron-steer` into **1 centralized hook** in `src/llama-graph.cpp` and topic-squashing the remaining buckets reduces the series from **359 → 24 patches** (**14.96× compression**, **-93.3%** patch count), well under the `<30`-patch target for the next pin bump.

---

## 2. Verified Quilt Inventory (`audit_llama_patches.py`)

Generated on `master` against `llama/patches/` (`359` files):

### 2.1 Topic Breakdown & Compression Target

| Topic | Current | Share | Target Squashed | Compression | Consolidated Scope |
|---|---:|---:|---:|---:|---|
| `neuron-steer` | **167** | 46.5% | **1** | 167.00× | Centralized `build_ffn`/`build_moe_ffn` hook + C API/server steer state + ~10 inlined/recurrent 1-liners |
| `quant-cuda-metal` | **53** | 14.8% | **5** | 10.60× | QJL/Polar/TBQ (CPU, CUDA/HIP, Metal), native FP8 E4M3/E5M2, Hadamard/backend fixes (drops 5 `.todo` stubs & 3 `.rej`-only ghosts) |
| `kv-prefix-reuse` | **42** | 11.7% | **4** | 10.50× | `llama-kv-ext` donor bind/grow-shrink/SWA, Radix L3 COW & `/kv/seq-copy`, Kinetic prompt-cache/warm-disk |
| `bpe-tokenize` | **25** | 7.0% | **2** | 12.50× | `unicode.cpp` SWAR/LUT/ASCII byte-pretok + `llama-vocab.cpp` id-pair/trie/words-table (drops 1 `.rej`-only ghost) |
| `ane-dflash` | **21** | 5.8% | **3** | 7.00× | ANE draft hook/session/IOSurface/UMA, DFlash + `gemma4-assistant`, Bee B1 / DI3 `accept_by_pos` / seeded spec |
| `multidecode-decisions` | **16** | 4.5% | **3** | 5.33× | MultiDecode ancestor mask + `/v1/multidecode`, Laya arch + GPU head + `/v1/decisions`, Clef/Strands wires |
| `ollama-compat` | **16** | 4.5% | **2** | 8.00× | ggml/CGO compat (`dev_reset`, no-alloc sched, GPU discovery, win/mem) + compat loader/`ollama_vocab`/`mtmd` C API |
| `arch-bringup` | **11** | 3.1% | **2** | 5.50× | Native DCA (`llama-dca.h`, hparams, LSE, masks) + optional Kokoro TTS subtree & mount |
| `other` | **8** | 2.2% | **2** | 4.00× | Server guardrails/sched (Bee loop guard, DI7 prefill-join) + host output-head shortlist & MoE host cache |
| **TOTAL** | **359** | **100.0%** | **24** | **14.96×** | **-93.3% patch count** (`<30`-patch target) |

### 2.2 Top 15 Touched-File Hotspots

| Rank | Patches | File in `llama.cpp` | Primary Driver |
|---:|---:|---|---|
| 1 | **78** | `src/llama-graph.cpp` | **70** `neuron-steer` patches (MoE arch whitelist) + 8 non-steer patches |
| 2 | **41** | `tools/server/server-context.cpp` | Kinetic warm-disk, Radix L3, Laya/MultiDecode/Clef/Strands, neuron-steer |
| 3 | **18** | `src/llama-kv-cache.cpp` | `llama-kv-ext`, L3-R6b COW, grow/shrink, kpool, `v_cells` fixes |
| 4 | **18** | `src/llama-context.cpp` | `kv-ext`, DCA, UMA `HOLD_GPU`, neuron-steer C API, shortlist, prompt marks |
| 5 | **16** | `src/llama-vocab.cpp` | Gigatoken/BMTL BPE id-pair, specials trie, `pretok_blob`, words table |
| 6 | **16** | `include/llama.h` | MultiDecode, Laya, Clef, kv grow/shrink, shortlist, neuron-steer C API |
| 7 | **13** | `tools/server/server-warm-disk.h` | Kinetic prompt-cache persistence, ranking, device/model invalidation |
| 8 | **12** | `common/arg.cpp` | L2 KV types, Bee B0/B1, MultiDecode, Laya, SWA KV type, Kinetic flags |
| 9 | **11** | `ggml/src/ggml-cuda/ggml-cuda.cu` | QJL/TBQ, UMA locals, `cuda_graph_invalidate`, GPU discovery |
| 10 | **11** | `tools/server/server-task.h` | Seq-copy, kv grow/shrink, Strands, neuron-steer task params |
| 11 | **11** | `src/unicode.cpp` | ASCII LUT, byte pretok, SWAR punct/ws consume, NFC/pretok port |
| 12 | **10** | `common/common.h` | Shared server/CLI knobs across L2, Bee, MultiDecode, Laya, Kinetic |
| 13 | **10** | `tools/server/server-slot-sched.cpp` | Kinetic prompt cache slot scheduling + neuron-steer hash isolation |
| 14 | **9** | `src/llama-kv-cache.h` | Shared cells ctor, L3-R6b COW, grow/shrink, SWA KV type |
| 15 | **8** | `ggml/src/ggml.c` | QJL/Polar/TBQ ops, FP8 types 51/52, `GGML_OP_COUNT`, win exit |

### 2.3 Duplicate Numeric Prefixes (4 Collisions, 7 Extra Files)

| Prefix | Count | Colliding Patch Filenames | Why It Breaks |
|---|---:|---|---|
| `0001` | ×5 | `0001-chore-stage-ollama-compat-kv-ext-for-vendor.patch`<br>`0001-fix-align-dflash-draft-build_attn_mha-with-quilt-sig.patch`<br>`0001-fix-include-llama-kv-cache.h-in-moshi-create_memory.patch`<br>`0001-fix-only-pointer-deref-member-v_cells-in-pos-range-h.patch`<br>`0001-fix-use-pointer-access-for-v_cells-in-pos-range-help.patch` | Four standalone `git format-patch -1` fixes were dropped directly into `llama/patches/`; they sort ahead of `0017` (`kv-ext`) and `0046` (`dflash-draft.cpp`), so `git am` fails on missing target files/symbols. |
| `0254` | ×2 | `0254-hunyuan-moe-neuron-steer.patch`<br>`0254-llama-vocab-load-time-bpe-words-table.patch` | Independent BPE optimization patches (`0254`–`0256`) collided with per-arch neuron-steer patch numbering. |
| `0255` | ×2 | `0255-bailingmoe-neuron-steer.patch`<br>`0255-unicode-swar-ascii-punct-ws-consume.patch` | Same collision window (`hunyuan-moe` / `bailingmoe` / `jamba` vs `bpe-tokenize`). |
| `0256` | ×2 | `0256-jamba-neuron-steer.patch`<br>`0256-llama-vocab-emit-bpe-tokens-directly.patch` | Same collision window. |

### 2.4 Hygiene Artifacts to Drop

- **40 patches** reference `*.rej` files (`diff --git` includes stale reject files captured during rebases).
- **4 ghost `*.rej`-only patches** (zero effect on any compiled source file; drop unconditionally):
  - `0056-convert-fp8-native-compressed-tensors-tensor.patch` (`conversion/base.py.rej` only)
  - `0068-ggml-cuda-disable-GDN-fused-cache-after-row-per-warp.patch` (`gated_delta_net.cu.rej` only)
  - `0069-ggml-cuda-drop-duplicate-GDN-fused-cache-stub.patch` (`gated_delta_net.cu.rej` only)
  - `0103-fix-restore-pretok_blob-use_blob-decl-in-BPE-tokeniz.patch` (`src/llama-vocab.cpp.rej` only)
- **5 `*.todo` stub-only patches** (not `llama.cpp` paths at all; move notes to docs and drop from quilt):
  - `0114`–`0118` (`ggml-metal-m4-prefill-*.patch` → `ml/backend/ggml/ggml/src/ggml-metal/m4-prefill-shipped/PATCH_0122..0126.todo`)

---

## 3. Single-Hook Consolidation Spec for `neuron-steer` (167 → 1 Patch)

### 3.1 What the 167 Patches Currently Do

Inspecting all 166 `*neuron-steer*.patch` files plus `0194-neuron-mul-pre-down-scale.patch` shows only **four** underlying mechanisms:

1. **Core state, C API, and server isolation** (`0187` + `0189` + `0194`):
   - `src/llama-neuron-steer.h`: `struct llama_neuron_steer` holding per-layer dense residuals (`layers[il]`), routed MoE expert tables (`expert_tables[il]`, `n_embd * n_expert`), shared-expert residuals (`shared[il]`), dense pre-down mul factors (`mul_dense[il]`), and MoE pre-down mul slots (`mul_moe[il]`, up to `MUL_MOE_SLOTS = 8`).
   - `include/llama.h`, `src/llama-context.{h,cpp}`: `llama_set_neuron_residual`, `llama_set_neuron_expert_residual` (`expert == -1` selects shared expert), `llama_clear_neuron_residuals`, plus `llm_graph_params::neuron_steer`.
   - `tools/server/server-{context,schema,slot-sched,task,warm-disk}.*`: `neuron_steer_hash` slot isolation, KV clear on hash mismatch, warm-disk skip when steered, and clear-before-set on every batched decode.
2. **Dense FFN residual** (`0187` + ~130 model patches):
   - Adds `cur = build_neuron_residual(cur, il);` right after `build_ffn(...)` returns (and before any `ffn_post_norm` or residual `ggml_add(ctx0, cur, ffn_inp)`).
   - Creates `llm_graph_input_neuron_steer`, tensor name `"neuron_res_" + std::to_string(il)` (`F32[n_embd]`), callback `cb(vec, "neuron_res", il)`.
3. **Routed MoE + shared-expert residual** (`0189` + ~69 MoE patches):
   - Appends `bool apply_neuron_steer = false` to both `llm_graph_context::build_moe_ffn(...)` overloads in `src/llama-graph.h:1350-1396`, forcing **every** MoE caller (`src/models/*.cpp`) to pass 7–9 trailing `nullptr` arguments just to flip the last `bool` to `true`.
   - Gates the hook in `src/llama-graph.cpp` behind `if (apply_neuron_steer && !weight_before_ffn && (arch == LLM_ARCH_LLAMA || ... || arch == LLM_ARCH_GRANITE))` — a **60+ architecture `||` chain** that caused **70 separate patches** to conflict on the same 5 lines of `src/llama-graph.cpp` (e.g., `0254-hunyuan-moe`, `0255-bailingmoe`, `0256-jamba`, `0342`–`0352`, where `0351-minicpm` and `0352-granite` literally add only a single `|| arch == LLM_ARCH_*` line!).
   - Creates `llm_graph_input_neuron_moe`, tensor name `"neuron_moe_" + std::to_string(il)` (`F32[n_embd, n_expert]`), callback `cb(table, "neuron_moe", il)`, post-add callback `cb(experts, "ffn_moe_neuron", il)`.
   - Shared experts call `build_neuron_shared_residual(ffn_shexp, gate, il)` creating `llm_graph_input_neuron_shared`, tensor name `"neuron_shexp_" + std::to_string(il)` (`F32[n_embd]`), callback `cb(vec, "neuron_shexp", il)`.
4. **Pre-down multiplicative scaling** (`0194-neuron-mul-pre-down-scale.patch`):
   - **Already centralized** inside `build_ffn()` (`build_neuron_mul`, tensor `"neuron_mul_<il>"` `F32[n_ff]`) and `build_moe_ffn()` (`build_neuron_mul_moe`, tensor `"neuron_mul_moe_<il>"` `F32[n_ff, n_expert]`), requiring only **1** model-file exception (`src/models/gemma3n.cpp`).

### 3.2 Centralized Hook Design in `src/llama-graph.cpp`

Follow the precedent already proven by `0194`, and move **both** dense/shared residual and routed MoE residual dispatch into `llm_graph_context::build_ffn()` and `llm_graph_context::build_moe_ffn()`.

#### A. Function Signatures (`src/llama-graph.h`)

Keep upstream `build_ffn` and `build_moe_ffn` signatures **completely unmodified** (drop `bool apply_neuron_steer = false` from both `build_moe_ffn` overloads at `llama/llama.cpp/src/llama-graph.h:1350-1396`):

```cpp
// src/llama-graph.h — unchanged upstream signatures:
ggml_tensor * build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const;

// Both build_moe_ffn overloads keep exact upstream parameter lists (no trailing apply_neuron_steer).

// Centralized helpers on llm_graph_context:
ggml_tensor * build_neuron_residual(ggml_tensor * cur, int il) const;
ggml_tensor * build_neuron_shared_residual(ggml_tensor * cur, int il) const;
ggml_tensor * build_neuron_moe_residual(
         ggml_tensor * experts,
         ggml_tensor * selected_experts,
         ggml_tensor * weights,
             int64_t   n_expert,
                 int   il) const;
ggml_tensor * build_neuron_mul(ggml_tensor * cur, int il) const;
ggml_tensor * build_neuron_mul_moe(ggml_tensor * cur, ggml_tensor * ids, int il) const;
```

#### B. Centralized Dense + Shared-Expert Hook inside `llm_graph_context::build_ffn()`

Place right before `return cur;` in `llama-graph.cpp` (after `build_lora_mm(down, cur)` and optional `down_b`, and therefore **before** any caller's `ffn_post_norm`, `shared_gate` multiply, or residual `ggml_add(ctx0, cur, ffn_inp)`):

```cpp
// In llm_graph_context::build_ffn(...) — right before `if (down)` for mul (0194)
// and right before `return cur;` for residual:

const bool is_trunk_layer =
    neuron_steer != nullptr &&
    down != nullptr &&
    il >= 0 &&
    (uint32_t) il < hparams.n_layer();

const bool is_dense_down =
    is_trunk_layer && (
        down == model.layers[il].ffn_down ||
        (arch == LLM_ARCH_T5ENCODER && down == model.layers[il].ffn_down_enc)
    );
const bool is_shexp_down =
    is_trunk_layer && down == model.layers[il].ffn_down_shexp;

// 1) Pre-down multiplicative steer (0194), scoped to real trunk FFN down projections:
if (is_dense_down) {
    cur = build_neuron_mul(cur, il);
}

if (down) {
    cur = build_lora_mm(down, cur);
}
if (down_b) {
    cb(cur, "ffn_down", il);
    cur = ggml_add(ctx0, cur, down_b);
}

// 2) Post-down additive residual steer (replaces ~135 per-model patches):
if (cur->ne[0] == n_embd) {
    if (is_dense_down) {
        cur = build_neuron_residual(cur, il);        // input tensor: neuron_res_<il>
    } else if (is_shexp_down) {
        cur = build_neuron_shared_residual(cur, il); // input tensor: neuron_shexp_<il>
    }
}

return cur;
```

**Why this handles every single `build_ffn()` edge case automatically:**

1. **Gated shared experts need zero caller changes (algebraic distributivity):** Across all 166 patches, exactly **5** architectures pass a non-null `gate` to `build_neuron_shared_residual(ffn_shexp, gate, il)`: `qwen2moe.cpp`, `qwen35moe.cpp`, `qwen3next.cpp`, `clover-moe.cpp`, and `qwen4exp.cpp`. In all 5, the caller computes `ffn_shexp = build_ffn(..., model.layers[il].ffn_down_shexp, ...)` followed immediately (no intervening norm or nonlinearity) by `ggml_mul(ctx0, ffn_shexp, shared_gate)` where `shared_gate` is a scalar per token `[1, n_tokens]`. By distributivity:
   $$(y_{\text{shexp}} + r_{\text{shexp}}) \odot g_{\text{shared}} = (y_{\text{shexp}} \odot g_{\text{shared}}) + (r_{\text{shexp}} \odot g_{\text{shared}})$$
   Adding `neuron_shexp_<il>` inside `build_ffn()` produces the exact same mathematical result (within 1 ULP) as adding `r * g` after `ggml_mul`, **eliminates** the extra `ggml_repeat` + `ggml_mul` graph nodes inside `build_neuron_shared_residual`, and works identically for all ~35 ungated shared-expert architectures (`deepseek2`, `llama4`, `hunyuan-moe`, `bailingmoe`, `dspark`, etc.).
2. **MTP / NextN blocks stay unhooked automatically:** Every MTP / NextN layer (`qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp`, `deepseek2`, `gemma4-assistant`) executes with `il >= hparams.n_layer()` (in `[n_layer, n_layer_all)`). The single guard `(uint32_t) il < hparams.n_layer()` replaces per-file guards like `0293-qwen4exp` (`const bool steer = (uint32_t) il < hparams.n_layer()`).
3. **Non-FFN `build_ffn()` callers stay unhooked automatically:** Scanning every `src/models/*.cpp` in `b13665` shows only **3** `build_ffn()` calls that do not pass `ffn_down` or `ffn_down_shexp`:
   - `mistral3.cpp` passes `ffn_norm_ada_down` / `ffn_norm_ada_up` (AdaLN conditioning MLP) → `is_dense_down == false`, skipped.
   - `wavtokenizer-dec.cpp` passes `layer.pw1` / `layer.pw2` (audio decoder conv MLP) → skipped.
   - `bitnet.cpp` passes `down = NULL` (applies `ffn_sub_norm` then direct `build_lora_mm(ffn_down)`) → handled in Section 3.3.
   - Scoring heads (`vllm-decision2` on `qwen3.cpp`), codec heads (`qwen3tts` on `qwen3vl.cpp`), and vision expert MLPs (`visexp_ffn_down`) never match `ffn_down` / `ffn_down_shexp` → skipped.
4. **Shared-graph multi-arch files need zero `if (model.arch == ...)` churn:** `deepseek2.cpp` (shared by `deepseek2`, `deepseek2ocr`, `mistral4`), `qwen3.cpp` (shared by `qwen3`, `vllm-decision2`), and `qwen3vl.cpp` (shared by `qwen3vl`, `qwen3tts`) all work uniformly through `down == model.layers[il].ffn_down`. The one intentional asymmetry — `t5.cpp`, where `LLM_ARCH_T5` seq2seq encoder stays unhooked while `LLM_ARCH_T5ENCODER` hooks (`0344`) — is handled cleanly by `(arch == LLM_ARCH_T5ENCODER && down == model.layers[il].ffn_down_enc)`.
5. **Post-FFN sandwich norms stay exact:** Gemma 2/3/4, Gemma 4 Assistant, Gemma Embedding, GLM-4, and OLMo 2 (`0191`, `0192`, `0197`, `0202`, `0204`, `0327`) all apply `ffn_post_norm` (or `ffn_post_norm_1` for Gemma 4's parallel dense MLP branch) *after* `build_ffn()` returns, so adding `neuron_res_<il>` before `build_ffn()` returns keeps the exact pre-post-norm injection point.

#### C. Centralized Routed-MoE Hook inside `llm_graph_context::build_moe_ffn()`

Place right after `if (!weight_before_ffn) { experts = ggml_mul(ctx0, experts, weights); ... }` and before `ggml_build_forward_expand(gf, experts);` in `src/llama-graph.cpp:2905`:

```cpp
// In llm_graph_context::build_moe_ffn(...)
// 1) Inside build_experts lambda, before build_lora_mm_id(down_exps, cur, ids, ...):
if (neuron_steer != nullptr && il >= 0 && (uint32_t) il < hparams.n_layer() && ids != nullptr) {
    cur = build_neuron_mul_moe(cur, ids, il); // input tensor: neuron_mul_moe_<il>
}

// 2) After post-expert weighting (replaces apply_neuron_steer flag + 60-arch whitelist):
if (neuron_steer != nullptr && down_exps != nullptr && il >= 0 && (uint32_t) il < hparams.n_layer()) {
    ggml_tensor * steer_weights = weights;

    if (weight_before_ffn) {
        // Edge case 1 (LLM_ARCH_LLAMA4, patches 0196/0347):
        // Sigmoid routing weight already scaled the expert input; use ones so the
        // residual is raw * W_down_e[:, n] without double-weighting.
        steer_weights = ggml_fill(ctx0,
                ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, weights->ne),
                1.0f);
        cb(steer_weights, "ffn_moe_neuron_ones", il);
    } else if (arch == LLM_ARCH_GEMMA4 && down_exps_s != nullptr) {
        // Edge case 2 (LLM_ARCH_GEMMA4, patch 0192):
        // Gemma 4 folds ffn_down_exps_s inside build_lora_mm_id before experts *= weights;
        // residual must multiply by scale_e * w_e.
        const int64_t n_tokens_cur = experts->ne[2];
        ggml_tensor * s = ggml_reshape_3d(ctx0, down_exps_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens_cur, 1);
        s = ggml_get_rows(ctx0, s, selected_experts);
        steer_weights = ggml_mul(ctx0, weights, s);
    }

    // Edge case 3 (LLM_ARCH_ZAYA1, patch 0313):
    // Router counts one skip class beyond down_exps; size host table to down_exps->ne[2].
    int64_t n_steer_expert = n_expert;
    if (arch == LLM_ARCH_ZAYA1) {
        n_steer_expert = down_exps->ne[2];
    }

    experts = build_neuron_moe_residual(experts, selected_experts, steer_weights, n_steer_expert, il);
    cb(experts, "ffn_moe_neuron", il);
}
```

### 3.3 Complete Inventory of Non-`build_ffn` Exception Call Sites (10 Files)

Exhaustive scan of all 166 `*neuron-steer*.patch` files finds **exactly 10 model-file sites** that bypass `build_ffn()` (either inlining `ffn_down` matmuls or steering non-FFN recurrent/channel-mix projections). All 10 stay as tiny 1–3 line calls bundled inside the **single** consolidated `neuron-steer` patch:

| Group | Model File(s) | Original Patch | Why It Cannot Use `build_ffn()` | Hook Kept in Consolidated Patch |
|---|---|---|---|---|
| **Inlined FFN down** | `src/models/gemma3n.cpp` | `0193`, `0194` | Inlined GeGLU (`build_lora_mm(ffn_down, cur)`) before `ffn_post_norm` | `build_neuron_mul(cur, il)` pre-down + `build_neuron_residual(cur, il)` post-down |
| **Inlined FFN down** | `src/models/bitnet.cpp` | `0250` | Calls `build_ffn(..., down=NULL)` then `ffn_sub_norm` + `build_lora_mm(ffn_down)` | `cur = build_neuron_residual(cur, il);` after `cb(cur, "ffn_down", il)` |
| **Inlined FFN down** | `src/models/apertus.cpp` | `0296` | Custom xIELU activation + direct `build_lora_mm(ffn_down, activated)` | `cur = build_neuron_residual(cur, il);` after `cb(cur, "ffn_down", il)` |
| **Inlined FFN down** | `src/models/ricursive.cpp` | `0298` | Clamped SwiGLU + direct `build_lora_mm(layer.ffn_down, cur, layer.ffn_down_s)` | `cur = build_neuron_residual(cur, il);` before `ffn_post_norm` |
| **Inlined FFN down** | `src/models/kimi-k3.cpp` | `0310` | Direct `ggml_mul_mat(ctx0, layer.ffn_down / ffn_down_shexp, ...)` (latent routed experts unhooked) | `build_neuron_residual` on dense lead + `build_neuron_shared_residual` on `sh` |
| **Inlined FFN down** | `src/models/kimi-k31.cpp` | `0311` | Same as `kimi-k3.cpp` (latent experts + DSA indexer unhooked) | `build_neuron_residual` on dense lead + `build_neuron_shared_residual` on `sh` |
| **Recurrent / SSM** | `src/models/mamba.cpp` | `0314` | No FFN; steers after `build_mamba_layer` / `build_mamba2_layer` | `cur = build_neuron_residual(cur, il);` after SSM out projection |
| **Recurrent / SSM** | `src/models/nemotron-h.cpp` | `0354` | Hybrid: FFN/MoE layers handled centrally; `is_recr(il)` layers have no `ffn_down` | `cur = build_neuron_residual(cur, il);` after `build_mamba2_layer` (`ssm_out`) |
| **Channel-mix** | `src/models/rwkv6-base.cpp`, `rwkv6.cpp`, `models.h` | `0309` | Steers `channel_mix_value` output `v` *before* receptance gate `ggml_mul(ctx0, r, v)` | Pass `il` to `build_rwkv6_channel_mix`; `v = build_neuron_residual(v, il);` |
| **Channel-mix** | `src/models/rwkv7.cpp` | `0308` | Steers after `build_rwkv7_channel_mix` | `cur = build_neuron_residual(cur, il);` |

*(Optional future cleanup: `mamba.cpp` and `nemotron-h.cpp` both call `llm_build_mamba_base::build_mamba{,2}_layer`, so moving the recurrent hook inside `mamba-base.cpp` trims 2 more files.)*

### 3.4 Static vs. Lazy Input Materialization (Performance Tradeoff)

- **Default (parity with `0187`–`0355`):** Keep `llm_graph_input_neuron_*` nodes always materialized and zero-filled (or one-filled for `mul`) when unsteered so `can_reuse()` always returns `true` and toggling steer never triggers graph reallocation.
- **Recommended opt-in follow-up:** On large MoE models (e.g., 128–256 experts × 60 layers), static `[n_embd, n_expert]` F32 tables add tens of MiB of host→device zero copies per unsteered decode. Add `bool llama_neuron_steer::active() const` (checked in `build_ffn`/`build_moe_ffn` and compared against a cached `was_active` bit in `can_reuse()`): unsteered batches pay **zero** graph nodes and **zero** H2D copies, and steered batches trigger one graph rebuild on steer toggle.

---

## 4. Operator Playbook

### 4.1 Phase A — Immediate Clean Re-Export on `b13665` (Zero Functional Change)

Use this procedure to fix the `0001` (×5) and `0254`–`0256` (×2) prefix collisions and remove `*.rej` / `*.todo` residue on the current `b13665` pin before the next upstream bump:

1. **Snapshot the current audit baseline:**
   ```bash
   ./scripts/vendor/audit_llama_patches.py --json > /tmp/quilt-before.json
   ./scripts/vendor/audit_llama_patches.py --fail-on-duplicates || true
   ```
2. **Materialize a clean vendor worktree at `FETCH_REF` (`b13665`):**
   ```bash
   FETCH_REF="$(cat LLAMA_CPP_COMMIT)"
   VENDOR="vendor/llama-cpp-b13665"
   git -C "${VENDOR}" fetch origin "${FETCH_REF}"
   git -C "${VENDOR}" checkout --force -B quilt-clean "${FETCH_REF}"
   ```
3. **Apply the existing series in strict dependency order** (resolving the 4 prefix collisions explicitly):
   - Apply `0001-chore-stage-ollama-compat-kv-ext-for-vendor.patch` **first**; hold the 4 colliding `0001-fix-*` patches aside until after their target patches (`0017` for `v_cells`, `0046` for `dflash-draft`, and post-`0183` for `moshi`).
   - Skip the 4 dead `*.rej`-only ghost patches (`0056`, `0068`, `0069`, `0103`) and 5 `*.todo` stub patches (`0114`–`0118`).
   - Apply `0254-llama-vocab-*`, `0255-unicode-swar-*`, `0256-llama-vocab-*` cleanly before or after the neuron-steer range (they touch disjoint files: `src/llama-vocab.*` and `src/unicode.cpp`).
   - Strip any `*.rej` files tracked in commits via `git rm -f --ignore-unmatch '**/*.rej'` and amend the introducing commit (or a final `filter-repo` / `git rebase -i` scrub).
4. **Re-export cleanly numbered patches (no duplicate prefixes):**
   ```bash
   rm -f llama/patches/*.patch llama/patches/.*.patched
   make -f Makefile.sync format-patches
   ```
   *(Because `git format-patch` generates strictly sequential `0001`..`NNNN` prefixes from the linear commit history, all 4 prefix collisions disappear permanently.)*
5. **Verify & sync vendor → in-tree:**
   ```bash
   ./scripts/vendor/audit_llama_patches.py --fail-on-duplicates
   git -C "${VENDOR}" rev-parse HEAD > LLAMA_CPP_VENDOR_HEAD
   make -f Makefile.sync mark-patches-applied
   ./scripts/vendor/sync_vendor_llama.sh
   ./scripts/vendor/llama_patch_doctor.sh
   ```

### 4.2 Phase B — Adopt `<30`-Patch Topic-Squashed Series on the Next Pin Bump

On the next upstream `llama.cpp` pin bump (e.g., `b13665 → b14xxx`), replace the 359-patch linear history with a **24-patch topic-squashed series** organized by subsystem so every upstream rebase resolves at most ~24 clean commits instead of 359 incremental fixups:

| Slot | Topic | Squashed Patch Name | Replaces (Current Count) |
|---:|---|---|---:|
| `0001` | `ollama-compat` | `0001-ollama-ggml-cgo-compat-dev-reset-no-alloc-discovery.patch` | 10 |
| `0002` | `ollama-compat` | `0002-ollama-compat-loader-vocab-mtmd-c-api-fit.patch` | 6 |
| `0003` | `quant-cuda-metal` | `0003-ggml-qjl-polar-tbq-types-ops-and-cpu-kernels.patch` | 10 |
| `0004` | `quant-cuda-metal` | `0004-ggml-cuda-hip-qjl-polar-tbq-and-backend-fixes.patch` | 15 |
| `0005` | `quant-cuda-metal` | `0005-ggml-metal-qjl-polar-tbq-residency-and-fixes.patch` | 14 *(drops 5 `.todo` stubs)* |
| `0006` | `quant-cuda-metal` | `0006-ggml-native-fp8-e4m3-e5m2-weights-cuda-convert.patch` | 10 *(drops `.rej` ghosts)* |
| `0007` | `quant-cuda-metal` | `0007-llama-loyal-explicit-post-hadamard-and-uma-hold-gpu.patch` | 4 |
| `0008` | `kv-prefix-reuse` | `0008-llama-kv-ext-donor-bind-grow-shrink-and-swa-kv-type.patch` | 13 |
| `0009` | `kv-prefix-reuse` | `0009-server-radix-l3-kv-cow-and-media-seq-copy.patch` | 10 |
| `0010` | `kv-prefix-reuse` | `0010-server-kinetic-prompt-marks-and-warm-disk-cache.patch` | 14 |
| `0011` | `kv-prefix-reuse` | `0011-server-kinetic-saved-logits-resume-and-suffix-draft.patch` | 5 |
| `0012` | `bpe-tokenize` | `0012-unicode-swar-ascii-lut-and-byte-pretok.patch` | 12 |
| `0013` | `bpe-tokenize` | `0013-llama-vocab-id-pair-specials-trie-and-words-table.patch` | 13 *(drops `0103` ghost)* |
| `0014` | `ane-dflash` | `0014-common-ane-dflash-draft-hook-iosurface-and-uma.patch` | 9 |
| `0015` | `ane-dflash` | `0015-llama-eliza-dflash-draft-and-gemma4-assistant.patch` | 8 |
| `0016` | `ane-dflash` | `0016-server-bee-b1-adaptive-dm-di3-accept-by-pos-seeded.patch` | 4 |
| `0017` | `multidecode-decisions` | `0017-llama-multidecode-ancestor-mask-and-server-endpoint.patch` | 6 |
| `0018` | `multidecode-decisions` | `0018-llama-laya-arch-gpu-head-and-v1-decisions.patch` | 7 |
| `0019` | `multidecode-decisions` | `0019-server-clef-score-fields-and-strands-pointer-rows.patch` | 3 |
| `0020` | `arch-bringup` | `0020-llama-native-dca-hparams-lse-and-masks.patch` | 9 |
| `0021` | `arch-bringup` | `0021-tools-kokoro-tts-subtree-and-v1-audio-speech-mount.patch` | 2 |
| `0022` | `other` | `0022-server-bee-loop-guard-and-di7-prefill-join-cadence.patch` | 2 |
| `0023` | `other` | `0023-llama-host-output-shortlist-and-moe-expert-cache.patch` | 6 |
| `0024` | `neuron-steer` | `0024-llama-centralized-neuron-steer-residual-and-mul-hook.patch` | **167** |

**Execution steps on the next pin bump:**

1. Update `LLAMA_CPP_VERSION`, `LLAMA_CPP_COMMIT`, and `Makefile.sync` (`FETCH_HEAD`, `FETCH_REF`, `BUILD_NUMBER`) to the new upstream tag; archive the old series to `llama/patches.obsolete-b13665/`.
2. On a fresh `vendor/llama-cpp-<new>` checkout, replay each topic branch cleanly using `git rebase -i` (squashing fixup commits into the single topic commit) — and for slot `0024`, apply the **centralized hook** from Section 3 instead of replaying `0187`–`0355`.
3. Re-export and verify zero hygiene regressions:
   ```bash
   rm -f llama/patches/*.patch llama/patches/.*.patched
   make -f Makefile.sync format-patches
   ./scripts/vendor/audit_llama_patches.py --fail-on-duplicates
   # Verify clean round-trip from bare upstream ref:
   make -f Makefile.sync clean apply-patches
   git -C vendor/llama-cpp-<new> rev-parse HEAD > LLAMA_CPP_VENDOR_HEAD
   ./scripts/vendor/sync_vendor_llama.sh
   ./scripts/vendor/llama_patch_doctor.sh
   ```
4. **Validation gates before merging:**
   - **Quilt gate:** `./scripts/vendor/audit_llama_patches.py --fail-on-duplicates` passes with `duplicate_prefix_count == 0`, `patches_touching_rej == 0`, `total_patches < 30`.
   - **CGO / Metal gate (Mac):** `./scripts/build/build_zerollama_mac.sh && ./zerollama doctor` and `./scripts/gpu/metal_signoff.sh`.
   - **CUDA gate (Linux GPU host):** `./scripts/build/build_llama_server.sh && ./scripts/phase/l2_cuda_full_gate.sh`.
   - **Neuron-steer parity smoke:** verify identical steered logits (≤1e-4 max abs diff) against the pre-consolidation binary across one model from each path: dense (`llama3.2`), sandwich-norm dense (`gemma2`/`gemma3`), routed + gated shared MoE (`qwen3moe`/`qwen2moe`), `weight_before_ffn` MoE (`llama4`), inlined FFN (`gemma3n`), and recurrent (`mamba` / `nemotron-h`), plus confirm MTP layers (`il >= hparams.n_layer()`) stay unsteered.

### 4.3 Ongoing Guardrail

Add `./scripts/vendor/audit_llama_patches.py --fail-on-duplicates` to vendor rebase workflows (e.g. `rebase_vendor_unified.sh` and CI) and enforce a review rule: **new model architectures never add per-model `neuron-steer` patches** unless they bypass `build_ffn()`/`build_moe_ffn()` (in which case update slot `0024` in place rather than appending a new numbered patch).

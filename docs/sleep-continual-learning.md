# SLEEP continual learning implementation plan

**Status:** Initial manual lab implementation, 2026-11-03. See [sleep-lab.md](./sleep-lab.md) for the implemented subset and verification limits. The ladder below remains the target design; manual local promotion/rollback is implemented; live GPU sign-off, automatic operation, and research objectives remain pending.

Build SLEEP as an opt-in continual-learning workflow on zerollama's existing Go control plane, embedded Python trainer, and train-to-GGUF export path. First establish whether offline consolidation improves retained knowledge over ordinary fine-tuning at an acceptable cost. Then add the research objectives and memory architecture behind separate experimental gates.

The first deliverable is a versioned model that learns an approved knowledge batch, still answers earlier batches, and survives export and restart. It is an adapter-based approximation. Full SLEEP requires additional model architecture and training work; a nightly LoRA job alone does not reproduce it.

## Research basis and implementation boundary

Google's [October 27 introduction](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/) describes alternating wake and offline sleep phases, with memory consolidation followed by dreaming. Its long-context results concern learned retention, not a larger serving context window.

The linked [paper, version 2](https://arxiv.org/pdf/2606.03979v2), describes adding low-rank memory experts, transferring knowledge using on-policy distillation plus reinforcement-learning imitation, and resetting faster memory after consolidation. Dreaming uses randomized expert selection, gradient-based sample selection, and improvement feedback. See sections 3.2–3.4 for the mechanisms and Appendix B for experimental settings.

**Proposed zerollama adaptation:** use approved text as temporary memory, a frozen contextual teacher, and a versioned PEFT student. Keep ordinary GGUF serving for the initial implementation. Reserve hierarchical memory, expert routing, and fast-memory parameter resets for a later research track. Do not claim the paper's retention, reasoning, or 10M-token results for this adaptation.

## Existing foundations and concrete gaps

| Area | Existing implementation | Work needed |
|---|---|---|
| Job API | [`server/training_api.go`](../server/training_api.go), [`x/trainingworker/client.go`](../x/trainingworker/client.go) | Explicit `sleep` dispatch and validation. Initial lab dispatch now distinguishes `sleep` and rejects unknown kinds. The broader coordinator contract below remains a target. |
| Admission and GPU ownership | [`server/training_submit.go`](../server/training_submit.go), [`server/training_policy.go`](../server/training_policy.go), [T6](./t6-unified-queue.md) | Reuse idle/window/defer policy and broker handoff; add durable cycle recovery and bounded execution. Low priority alone does not enable idle-wait. |
| Training | [`training.py`](../training.py), `training_format.py`, `training_labels.py`, `training_pack.py` | Immutable teacher/student identities, adapter loading, replay sampling, distillation, and checkpoint resume. Current cancellation is pending-only. |
| Model reuse | `WorkerState.load_model` in [`training.py`](../training.py) | Current reuse checks model name and attention implementation. Include revision, adapter digest, quantization, and training configuration, or force unload between cycle stages. Never inherit a preceding job's mutable weights accidentally. |
| Packaging | [`training_export.py`](../training_export.py), [T7 guide](./gpu-training.md) | Candidate-only registration, artifact verification, post-export evaluation, activation and rollback. A successful train result can contain an export error; gate on both. |
| Progress | `training_progress.py`, `/api/train/jobs/:id/events` | Add cycle stage, lineage, consumed tokens, checkpoint, evaluation results, and activation status. |
| RL | [Training roadmap T10](./ROADMAP.md#gpu-training-fine-tuning) | Still directional. SLEEP imitation and dreaming require real objective/rollout implementation; they cannot be enabled by naming a job `grpo`. |

Keep Go responsible for APIs, persistence, scheduling, and activation. The current manual lab prototype publishes activation state through a local Python CLI, with Go resolving the resulting versioned aliases; move that transition into the Go control plane before exposing public activation endpoints or automatic operation. Keep numerical training in the existing embedded Python stack. No new public Python daemon, second training backend, or initial llama.cpp kernel fork.

## Proposed learning lifecycle

1. **Collect:** accept explicitly approved documents, corrections, or successful task examples into a bounded, namespace-scoped memory journal. Initial ingestion is explicit; automatic chat capture comes later and remains opt-in.
2. **Freeze:** snapshot the batch, previous promoted model, replay set, tokenizer/template, and recipe. Create an immutable cycle ID and manifest before submitting work.
3. **Prepare:** generate source-grounded teaching examples; reject unsupported answers and duplicates. Keep evaluation questions out of generation and training.
4. **Consolidate:** train a candidate using the new examples plus bounded rehearsal of earlier knowledge. Later stages add on-policy distillation and imitation.
5. **Evaluate and export:** evaluate the HF candidate, export to a unique tag, then evaluate the actual serving artifact with no source passages in its prompt.
6. **Activate:** move the namespace's model reference only after all gates pass. Preserve the previous version and record the transition atomically.
7. **Retire:** mark the batch consolidated only after activation succeeds. Apply journal retention separately; clearing a KV cache is not memory consolidation or model unlearning.

Proposed durable states: `collecting → queued → preparing → consolidating → evaluating → exporting → validating_export → ready → promoted`. Terminal alternatives are `rejected`, `failed`, and `cancelled`; `paused` becomes available only after checkpoint support exists. The old model remains the active reference throughout candidate preparation.

### Durable artifacts and data boundaries

Use a server-owned directory beneath `$OLLAMA_MODELS/sleep/<namespace>/<cycle-id>/`, with restrictive permissions and bounded disk usage. Persist a transactional cycle index plus immutable manifest, input/replay hashes, checkpoints, teacher samples, evaluation report, and export metadata. Writes must be crash-safe; filesystem paths come from server-generated IDs rather than client-supplied output paths.

Each manifest records the base HF revision and corresponding serving digest, parent candidate, tokenizer and template hashes, adapter configuration/digest, data provenance and approval, source timestamps, split assignment, random seeds, package versions, objective settings, token/step/time limits, and the previous active tag. A cycle references its underlying `defer-*` and Python job IDs, but neither in-memory queue is the durable source of truth.

One cycle may advance a namespace at a time. Use an idempotency key and compare the expected parent digest at activation; a stale candidate cannot overwrite a newer promotion. On restart, reconcile persisted stage/artifact hashes and worker state before resubmitting. Unknown in-flight work becomes interrupted, never silently successful.

Keep private namespaces separate in data, replay, models, and authorization. Do not train shared weights from arbitrary chat traffic or tool output. Support explicit corrections and superseded facts. Deleting a journal entry cannot erase trained knowledge: invalidate affected descendants and rebuild from a clean ancestor when removal is required. These are part of the learning data contract, not properties supplied by LoRA.

## Implementation ladder

### SL0 — Establish a measurable baseline

**Implemented tooling:** the manual lab can summarize five-cycle executed reports
across at least three paired training seeds, recompute answer scores, check model
history continuity, and report seed-level bootstrap intervals. Version 2 summaries
also verify local training metadata, fixture batches, budgets, and artifact digests. See
[experiment summaries](./sleep-lab.md#compare-five-cycle-runs-across-training-seeds).
Cycle outcomes also record stage wall times and sampled worker host/device memory
usage (not guaranteed peaks or subprocess totals). Actual multi-seed GPU
measurements and hardware budgets remain open.

Create `scripts/training/sleep_lab.py`, deterministic fixtures, and a results schema before adding public APIs. Start with a small, pinned, locally trainable instruct model whose HF and GGUF paths already work. Use approximately 0.5–3B parameters for feasibility; choose the exact checkpoint after a memory/export smoke.

Construct at least five sequential batches with disjoint held-out questions: new facts, earlier facts, explicit corrections, and unrelated instruction/tool-format tasks. Split by source/entity before synthesis so paraphrases cannot leak across training and evaluation. Compare frozen base, retrieval/ICL, sequential SFT, SFT with rehearsal, and the proposed consolidation recipe under recorded compute budgets.

**Exit:** a repeatable report of acquisition, retention, correction accuracy, and resource cost. Include cold-start serving after context/KV caches are cleared. Retrieval remains a useful baseline for exact or frequently changing facts even if parametric learning succeeds.

### SL1 — Add the journal and durable coordinator

Proposed new modules: `server/sleep_api.go`, `server/sleep_store.go`, and `server/sleep_coordinator.go`. Reuse existing server middleware and training submission rather than adding a new scheduler.

Expose a minimal experimental contract:

- `POST /api/sleep/memories`: approved records plus namespace, source identity, and idempotency key.
- `POST /api/train/jobs` with `kind: "sleep"`: namespace, memory snapshot ID, parent digest, recipe, and limits; return the existing job response shape with a durable cycle reference.
- `GET /api/sleep/cycles/:id`: complete stage/lineage/artifact/gate status; link existing job SSE for progress.
- `POST /api/sleep/cycles/:id/promote` and a namespace rollback operation: explicit, validated activation of a ready artifact or previous known-good version.

All names above are proposed, not supported commands. Update HTTP and embedded-worker dispatch together, reject unknown kinds explicitly, and document the contract in `server/openapi/openapi.yaml`. Default sleep feature and automatic activation off; no timers until SL5.

**Exit:** deduplicated submissions, namespace isolation, restart reconciliation, and no activation on partial/failed work, tested without a GPU.

### SL2 — Ship the adapter consolidation experiment

**CPU integration evidence (2026-11-04):** an offline tiny-model test now runs the
real worker through rehearsal, cumulative distillation, adapter/tokenizer reload,
duplicate delivery, and overlength failure cleanup. Parent weights remain unchanged.
The same smoke now also passes on the WSL RX 7900 XTX through ROCm, after fixing
Trainer's checkpointing override for frozen-base LoRA. Training outcomes distinguish
ROCm from NVIDIA CUDA. This validates the worker path; real-model retention and
GGUF serving gates below remain open.

Add `training_sleep.py` and `training_replay.py`, called by `training.py`. Use source-grounded teacher completions and completion-only SFT with rehearsal. Begin with a documented new/old sampling mix, such as 50/50, then tune on development data. Cap both tokens and steps so the replay corpus cannot make every cycle unbounded.

Use a fixed original base with a cumulative candidate adapter: clone the previous promoted adapter into a fresh trainable candidate and freeze a separate teacher snapshot. The first cycle starts from a new adapter. This requires explicit adapter loading; relying on the worker's cached model is not sufficient. Retain the immutable base and adapter lineage; export merges into a fresh copy rather than repeatedly training from quantized GGUF exports.

This fixed-capacity design can still forget and does not implement expanding memory experts. Its value must be established against SFT with rehearsal before adding architectural complexity.

Generate teacher examples before training and unload between stages on a single GPU. CUDA can use the existing QLoRA path; Apple Silicon uses the existing MPS LoRA path, with QLoRA rejected. Record actual peak host/device memory rather than assuming a two-model teacher/student setup fits.

**Exit:** five cycles pass the acquisition/retention gates, export to GGUF, reload, and answer held-out questions without source context. No automatic production promotion.

### SL3 — Add on-policy distillation and imitation

**Implemented subset:** `on_policy_distill_v1` now provides fresh student rollouts,
a frozen contextual CPU teacher, full-vocabulary forward KL mixed with SFT,
and real CPU Trainer/LoRA gradient tests. See [lab recipe limits](./sleep-lab.md#bounded-on-policy-distillation-experimental).
The first ROCm single-cycle pilot failed retention, and a subsequent privileged
training-example diagnostic found incorrect greedy teacher answers on all eight
examples. See [findings](./sleep-lab-findings.md). Multi-cycle GPU evidence,
teacher-conditioning validation, alternating offload, imitation rewards and
policy optimization remain open; this does not complete SL3.

An opt-in `user_reference_v1` teacher-context variant subsequently passed the
training-example teacher check. Its first ROCm pilot acquired all eight held-out
fact probes and passed F16 aggregate export parity, but failed general capability
and protocol retention. This remains a rejected experimental candidate; the
small single-cycle result does not establish a retention benefit.

The optional [parent KL objective](./sleep-lab.md#optional-parent-kl-retention-objective)
adds one plain-prompt rollout per microbatch from the full approved retention
pool. The frozen base or parent scores the same tokens without a reference.
Tiny CPU tests cover cumulative training. Real-model ablation remains open.

Add `training_distill.py` with a custom Trainer loss and a bounded rollout loop. For each new-memory query, sample continuations from the current student without privileged passages; score those same continuation tokens with a frozen teacher that receives the approved source context. Compare aligned continuation distributions, masking source/prompt/padding tokens. Require identical tokenizers initially.

Choose and record the divergence, temperature, token normalization, and mixing coefficients explicitly. Verify gradients on a tiny fixture before GPU runs. Offline teacher completions from SL2 remain a baseline; they are not on-policy distillation. Regenerate student rollouts each round and persist the behavior-policy version.

For a memory-constrained GPU, alternate student rollout, teacher scoring, and student update stages, checkpointing the candidate between loads. Full-distribution scoring is the reference; any top-k approximation needs normalization, tail-mass treatment, a distinct recipe name, and a measured accuracy/memory tradeoff. Existing chat logprobs are not assumed to provide the required distribution.

Implement imitation rewards and policy optimization on the same stock training path as T10, with frozen references, deterministic reward tests, and a recorded rollout budget. Keep token distillation, imitation reward, and rehearsal losses separately observable and ablatable. No self-rating-only acceptance gate.

**Exit:** an ablation demonstrates an acquisition/retention or cost benefit over SL2. If it does not, retain SL2 as the product experiment and document the negative result.

### SL4 — Evaluate and activate versioned artifacts

Add `training_sleep_eval.py` and Go activation logic. Evaluate base, previous version, candidate, and exported candidate on identical held-out inputs. Preserve separate development and final test sets; never use the final test set to choose synthetic samples or tune rewards.

Register candidates under unique tags, never overwrite the active tag during export. Start with a merged standalone GGUF for compatibility; qualify direct adapter serving separately for each inference backend. Check template, tokenizer, stop tokens, structured output/tool behavior, and quantization effects.

Activation must change an immutable model identity as well as the namespace reference. Drain or pin existing requests to their original version, invalidate incompatible model/KV/prefix caches, and verify the new digest is actually loaded. Rollback reverses the reference and reloads the known-good artifact; a candidate file on disk is not an activated model.

**Exit:** injected failures during export, registration, activation, and restart preserve the previous usable model and leave the journal batch retryable.

### SL5 — Add bounded idle execution

Reuse T6 allowed windows, backlog checks, defer queue, and VRAM broker. Require idle-wait for scheduled cycles, regardless of other training defaults; do not let automated sleep jobs bypass it with high priority. Recheck admission when work starts and between expensive stages.

The present trainer does not support safe running-job cancellation or resume. First allow manual bounded maintenance windows. Before promising inference-first automatic sleep, add cooperative checkpoint/yield callbacks at optimizer-step boundaries, saving adapter, optimizer, scheduler, RNG, sampler position, and rollout version. Handle cancellation distinctly from pause; unload weights and release GPU ownership on every terminal path.

Budget export and evaluation too. They must not call public inference while holding a training lease that rejects those same requests. Finish/unload a stage and transfer ownership before running serving validation. Bound non-preemptible operations or restrict them to maintenance windows. A failed health probe must not admit conflicting GPU work.

**Exit:** arriving inference causes a measured, bounded handoff or a documented maintenance-window response; restart resumes a valid checkpoint without duplicating training or promotion.

### SL6 — Research memory expansion and dreaming

Keep this track experimental and dependent on SL3 evidence. Prototype memory blocks with explicit update frequencies, bounded low-rank expert slots, routing, and freeze/reset masks in PyTorch. Define how old experts remain available while new capacity trains, and stop or compact at a fixed capacity budget. Freezing old parameters alone does not guarantee old behavior when routing changes.

Prototype expert-route perturbation, gradient-based dream selection, and adaptation feedback using separate development tasks. Include random-selection and ordinary synthetic-rehearsal ablations. Ordinary sampling-temperature diversity can be an earlier approximation, but should not be labeled random-expert dreaming.

Prove the training/forward behavior before planning native serving. Input-dependent expert routing generally cannot be collapsed into one static LoRA merge. Full deployment may require converter metadata, GGUF architecture support, CPU/CUDA/Metal operators, routing state, and cache identity changes in llama.cpp. Keep any eventual patches in `llama/patches/` and follow the existing pin/sync workflow into `llama/llama.cpp/`.

**Exit:** reproducible retention benefit at a bounded parameter/compute budget, followed by native forward parity and serving regression checks. Full SLEEP support remains unshipped until this architecture and its lifecycle are validated.

## Acceptance criteria and verification

These are proposed engineering gates, not thresholds from Google. Freeze them after SL0 and before evaluating candidates:

- At least five sequential learning cycles and three seeds for recipe selection. Report confidence intervals and per-batch results, not only an aggregate score.
- A provisional minimum five-percentage-point improvement on new-fact accuracy over the previous version; no more than two points lost on aggregate earlier-fact accuracy, and no earlier batch losing more than five. Revisit thresholds if fixture uncertainty exceeds them.
- No more than two points lost on the general capability suite, with strict pass requirements for protocol/tool-format fixtures. Test corrected facts separately so retaining obsolete answers cannot count as success.
- Exported-model scores remain within two points of the HF candidate, and satisfy the same retention gates. Test after daemon/model restart with no source context or retrieval.
- Track forward acquisition and forgetting after every cycle, plus training/generation tokens, peak VRAM/RAM, disk growth, stage wall time, serving latency, and time to yield. Set hardware-specific budgets from SL0 measurements.
- Rejected cycles leave active weights and memory-consumption markers unchanged. Cross-namespace reads and artifact activation are denied; duplicate requests and crash recovery cannot promote twice.

CPU verification covers manifests, splitting/deduplication, state transitions, dispatch, objective masking, teacher freezing, adapter identity, checkpoints, and activation fault injection. GPU lab verification covers multi-cycle learning and real export/reload. Use existing Go/Python training tests alongside focused new tests; validate CUDA first, then MPS independently.

All experiments use lab listeners such as `11435` and `18081`. Do not bind or alter production `11434`/`8081`; on the PVE host, run inference only inside CT 1564. Remote model-storage serving keeps its separate `18090` lab role.

## Delivery order

Implement **SL0 → SL1 → SL2 → SL4** for the first usable, manually run experiment. Then add **SL3** if distillation demonstrates value, and **SL5** before automatic idle operation. Pursue **SL6** as a separate research milestone with explicit native-serving costs.

The first reviewable implementation should contain the evaluation fixture, durable cycle manifest, explicit sleep-job dispatch, cumulative-adapter rehearsal recipe, candidate export, and rejection/rollback tests. Keep capture automation, RL dreaming, and native memory-expert kernels out of that initial change.

Related guides: [GPU training](./gpu-training.md), [T6 queue policy](./t6-unified-queue.md), [scheduling and VRAM](./scheduling-vram-policy.md), and [training roadmap](./ROADMAP.md#gpu-training-fine-tuning).

# SLEEP manual consolidation lab

The experimental `sft_rehearsal_v1` recipe trains a cumulative LoRA adapter from approved prompt/response examples and bounded replay. Enable it with `ZEROLLAMA_SLEEP=1` on a lab daemon. It uses the existing embedded training stack and queue; it does not start another service.

This is the first implementation slice of the [SLEEP plan](./sleep-continual-learning.md). It provides durable snapshots, explicit dispatch, cumulative adapters, optional candidate GGUF export, an offline retention gate, and immutable artifact-bound assessments. An opt-in bounded on-policy distillation recipe is also available. Teacher example generation, RL imitation, memory experts, dreaming, automatic sleep scheduling, and automatic activation remain unimplemented. Explicit local promotion and rollback are available after a passing assessment.

## Submit an approved batch

Use a lab listener such as `http://127.0.0.1:11435`, with the [training environment](./gpu-training.md) installed. Set `ZEROLLAMA_TRAINING_WAIT_INFERENCE_IDLE=1` and `ZEROLLAMA_TRAINING_QUEUE_ON_BUSY=1` if inference must drain before submission. An allowed training window can also be configured through [T6](./t6-unified-queue.md). Low priority by itself does not enable idle-wait.

Prepare a JSON body using a real immutable HF commit in place of `PINNED_HF_COMMIT`:

```json
{
  "kind": "sleep",
  "priority": "low",
  "queue_on_busy": true,
  "payload": {
    "namespace": "beacon-lab",
    "idempotency_key": "batch-1-seed-42",
    "approved": true,
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "PINNED_HF_COMMIT",
    "examples": [
      {
        "source_id": "beacon-spec-1",
        "prompt": "State the assigned beacon code of Vela-1-0.",
        "response": "cobalt-31"
      }
    ],
    "max_steps": 50,
    "max_length": 512,
    "max_examples": 256,
    "seed": 42,
    "use_qlora": false,
    "export_gguf": false
  }
}
```

```sh
curl --fail-with-body http://127.0.0.1:11435/api/train/jobs \
  -H 'Content-Type: application/json' --data-binary @sleep-request.json
```

The response includes `job_id` and `cycle_id`. Job progress uses the existing `/api/train/jobs/<job_id>` and `/events` routes. Durable status is available at:

```text
GET /api/sleep/cycles/<cycle_id>?namespace=beacon-lab
```

Set `parent_cycle` to a completed candidate's cycle ID for the next batch. The base model and revision must match. The worker verifies the parent adapter digest and loads it into a fresh trainable model; it never writes to the parent adapter. This is manual experimental lineage, not a claim that the parent passed evaluation.

The server supplies output and parent paths. Payloads cannot select registration tags, arbitrary output paths, or trainer scripts. Unknown fields and job kinds are rejected. QLoRA requires CUDA; use LoRA on MPS. Sleep jobs reject high/interactive priority because those bypass training admission.

## Replay and bounds

Each batch is an immutable journal snapshot with source IDs. New records supersede replay records with the same source ID. Reuse a source ID only for the same logical fact/document; otherwise unrelated earlier knowledge will be excluded. The parent carries up to 512 earlier records, retaining the most recent when full. Current and replay pools are deduplicated and deterministically shuffled; roughly half the selected examples come from each pool when both are large enough.

Limits are 512 input records, a 2 MiB payload, 32 KiB prompt+response per record, 512 selected records, 2,048 tokens per formatted example, and 1,000 optimizer steps. Oversized formatted examples fail rather than silently truncating their answers. The recipe uses batch size 1, accumulation 4, completion-only loss, and no packing. These bounds control work per job; they are not a wall-clock preemption guarantee.

Candidate artifacts remain under `$OLLAMA_MODELS/sleep/<namespace>/<cycle_id>/`. `cycle.json` stores the normalized request hash, parent, replay, and job ID. `outcome.json` is written atomically after success/failure. Models are unloaded before and after the recipe. A successful result includes adapter digest and selected sources. New GGUF exports also record the content SHA256 and a cycle-relative artifact path. `export_gguf: true` uses the existing converter and quantizer, but never registers a tag. An export error fails the cycle even when training succeeded.

With `export_gguf: true`, optionally select `export_quant: "f16"`, `"q8_0"`, or
`"q4_k_m"` before submitting the cycle. Omission keeps Q4_K_M. F16 skips the
quantizer; Q8 and Q4 use the existing quantization path. The chosen format is
part of the durable request identity, and the assessment binds the resulting
artifact. Do not substitute a diagnostic F16 report into a Q4 cycle assessment.
Artifact-bound experiment summaries require the same export format across all
recipes, seeds, and cycles. The first ROCm pilot showed substantial Q4 fact-score
loss; see [findings](./sleep-lab-findings.md). F16 is useful for diagnosis but does
not bypass the retention gate.

The lifecycle is `submitting → queued → candidate`, with `failed`, `cancelled`, and `interrupted` terminal alternatives. `candidate` explicitly means **not evaluated or activated**. Current running jobs cannot be cancelled safely; queue cancellation is supported. Reuse the same idempotency key only to retrieve the same cycle; changed input conflicts. Retry interrupted/failed work with a new key. After restart, completed outcome files survive and unfinished in-memory jobs become interrupted; there is no automatic resume or resubmission.

Namespaces prevent accidental lineage/path mixing but are not an authentication boundary. Use this on a trusted operator-controlled lab daemon under the existing server access controls, not as multi-tenant private memory. There is no automatic disk reclamation or trained-data unlearning; retain parents needed by descendants and manage artifact storage explicitly. Training and assessment do not change any serving model or active tag, so rejected candidates require no serving rollback.

## Evaluate five sequential batches

The standard-library harness creates synthetic facts and held-out wording, with an explicit correction in batch 5 and simple general/protocol probes:

```sh
python3 scripts/training/sleep_lab.py fixture > /tmp/sleep-fixture.json
```

The fixture is a plumbing smoke, not a statistically powered benchmark. Training and probe wording differ; entities intentionally overlap so knowledge acquisition can be measured. Use larger independently authored holdouts and multiple seeds before drawing retention conclusions.

For each cycle, run the applicable probes independently against the previous model, the HF candidate, and the exported serving artifact. The harness now executes both HF and HTTP inference. It uses one user message per probe, without source passages, retrieval, or earlier answers.

Evaluate a pinned HF candidate with the training environment's Python:

```sh
.venv-training/bin/python scripts/training/sleep_lab.py evaluate-hf \
  --fixture /tmp/sleep-fixture.json --cycle 2 \
  --model Qwen/Qwen2.5-0.5B-Instruct --revision PINNED_HF_COMMIT \
  --adapter /path/to/cycle/lora_adapter --device cuda \
  > /tmp/candidate-score.json
```

Use `--device mps` on Apple Silicon or `cpu` for a small CPU smoke. Omit `--adapter` to evaluate the original base. HF execution requires an explicit chat template, disables remote model code, freezes weights, and rejects context/output truncation. The base revision, adapter digest, and template hash are recorded with the report.

After separately registering the exported artifact under a unique **lab** tag, evaluate it against an already running lab daemon:

```sh
python3 scripts/training/sleep_lab.py evaluate \
  --fixture /tmp/sleep-fixture.json --cycle 2 \
  --endpoint http://127.0.0.1:11435 --model sleep-lab:cycle-2 \
  > /tmp/exported-score.json
```

The HTTP runner requires an exact `/api/tags` name and digest, rejects advertised cloud/remote tags, and checks the tag digest before and after inference. It also snapshots `/api/show` serving configuration and the content-addressed `FROM` blob; a standalone GGUF digest is recorded only for one CAS model blob with no adapter overlay. It rejects redirected requests, production ports `11434`/`8081`, non-text/tool responses, model-name mismatches, and reported truncation. It does not create, register, unload, or replace any model. Keep the unique lab tag unchanged throughout the run: pre/post registry snapshots cannot attest the weights used by every request or detect a tag changed and restored between snapshots. Restart/cold-cache verification remains a separate operator step.

Both runners emit scores, generated answers, model identity, generation settings, per-probe timing, and total wall time. Defaults are greedy generation, 128 output tokens, a 2,048-token context budget, seed 0, and thinking disabled. Use the same `--max-tokens`, `--context-length`, and `--seed` for all three runs. Use a separate maintenance window/device for HF evaluation so it does not compete with the daemon's GPU; this CLI does not acquire the server's training lease.

Manual answer import remains available for external inference harnesses:

```sh
python3 scripts/training/sleep_lab.py score \
  --fixture /tmp/sleep-fixture.json --cycle 2 \
  --answers /tmp/candidate-answers.json --model-digest CANDIDATE_DIGEST \
  > /tmp/candidate-score.json
```

The answers file is a JSON object mapping probe IDs to answer strings. For cycle 5, the corrected answer replaces its earlier value in scoring. Run the gate with all three reports:

```sh
python3 scripts/training/sleep_lab.py gate \
  --previous /tmp/previous-score.json \
  --candidate /tmp/candidate-score.json \
  --exported /tmp/exported-score.json --new-group batch-2
```

Create previous/exported scores with the same fixture and cycle. The gate rejects missing/mismatched coverage, insufficient acquisition, earlier-batch/general regression, protocol/correction failures, and export drift. A failed gate exits 1; invalid input or a failed evaluation exits 2 without a score report. Executed reports must use matching generation settings; mixing executed and manually scored reports is rejected. The gate is an offline report and does not authorize or perform model activation. Manually imported reports rely on the supplied answers and model digests; they do not attest how inference was run.

Compare frozen base, retrieval/ICL, sequential SFT, and rehearsal using the same probes and recorded budgets. The default recipe **is** the rehearsal baseline; the optional distillation recipe is not the paper's full distillation method. Confidence intervals, checkpoint/yield, automatic activation, and the larger research objectives remain on the plan.

## Record an assessment against a cycle

After evaluating the baseline, candidate, and exported model, bind the reports to a local cycle directory:

```sh
python3 scripts/training/sleep_lab.py assess \
  --cycle-dir /path/to/models/sleep/beacon-lab/CYCLE_UUID \
  --fixture /tmp/sleep-fixture.json --cycle 2 --new-group batch-2 \
  --previous /tmp/previous-score.json \
  --candidate /tmp/candidate-score.json \
  --exported /tmp/exported-score.json
```

`--cycle` selects the fixture's learning-batch number; the UUID in `--cycle-dir` identifies the actual training job. The previous report must use HF inference on the pinned base for the first cycle, or on the recorded parent's adapter for a later cycle. The candidate report must use HF inference on the current adapter. The export report must use HTTP inference on a registered standalone GGUF whose `/api/show` blob digest matches the cycle's exported file. Adapter overlays and reports created before the runner recorded GGUF identity cannot satisfy this binding.

The command recomputes scores from the reported answers and fixture, verifies model/template lineage and generation settings, and rehashes the current adapter and GGUF. It checks the outcome and input hashes and verifies the parent adapter when present. It then writes `assessment.json` atomically with the full probes, reports, artifact bindings, and gate decision. Evidence is capped at 4 MiB. A gate failure is preserved with `status: rejected` and exit code 1; invalid or stale evidence exits 2 without publishing an assessment. Older cycles without a recorded GGUF digest need a new export-enabled cycle; the command never silently fills missing historical provenance.

The first assessment is immutable. An identical retry is accepted after revalidation; changed evidence cannot overwrite it. To rerun a rejected experiment with different evidence, create another cycle rather than replace its assessment. The command does not alter `cycle.json`, training weights, replay, or model tags.

`GET /api/sleep/cycles/<id>?namespace=<namespace>` exposes an optional `assessment` summary with `passed`, `rejected`, `stale`, or `invalid` status. This survives daemon restart. Stale means the recorded cycle/outcome/parent bindings no longer match. The cycle itself stays `candidate`; neither a passed assessment nor this status API activates a model. The status API deliberately does not hash multi-gigabyte weights on every poll and returns `artifact_recheck_required: true`. The explicit promotion/rollback commands revalidate the actual files and registry at activation time.

These are trusted operator-imported lab reports, not cryptographic attestation of inference or a multi-tenant approval boundary. The tool verifies internal consistency and artifact identity; it cannot establish that supplied answers were actually produced by a model or that the chosen holdouts were never used in training.

## Promote or roll back an assessed lab deployment

Promotion is an explicit local operator action. Use the same lab `OLLAMA_MODELS` store as the daemon. The assessed export must already be registered there; promotion searches for its exact manifest digest and verifies every referenced blob. It supports ordinary standalone text GGUF manifests and local inference configuration, not remote backends, linked safetensors, adapters, or multimodal manifests.

Inspect the namespace's deployment generation (0 before its first deployment):

```sh
python3 scripts/training/sleep_lab.py deployment \
  --namespace-dir /path/to/models/sleep/beacon-lab

python3 scripts/training/sleep_lab.py promote \
  --cycle-dir /path/to/models/sleep/beacon-lab/CYCLE_UUID \
  --expected-generation 0
```

Promotion re-runs assessment validation, rehashes the cycle artifacts and registered blobs, and requires the candidate's parent to equal the active cycle. It pins the evaluated manifest under `sleep-<cycle UUID>:latest`, retaining existing weights and manifests, then atomically updates `active.json`. A per-namespace file lock and generation comparison prevent concurrent/stale writers from replacing a newer decision. If publication fails before the reference update, the previous active reference remains in place; an unused pinned manifest may remain for a retry. After an uncertain result, inspect `deployment` rather than blindly increment the expected generation.

With `ZEROLLAMA_SLEEP=1`, requests using the exact alias `sleep/beacon-lab` resolve to that namespace's active pinned tag through the existing serving alias path:

```sh
curl --fail-with-body http://127.0.0.1:11435/api/chat \
  -H 'Content-Type: application/json' \
  --data '{"model":"sleep/beacon-lab","stream":false,"messages":[{"role":"user","content":"What is Vela-1-0’s beacon code?"}]}'
```

The resolver reads the atomic pointer for each request and checks the pinned manifest digest. Missing, corrupt, changed, or disabled deployments fail instead of falling back to another model. Already-resolved requests retain their cycle-specific target; subsequent requests use the new target, giving the existing scheduler distinct model identities. Promotion does not preload a model or prove a successful live forward pass. Normal admission still governs inference, and hardware/cache parity remains a lab sign-off requirement.

The `sleep/` alias prefix is reserved; generic alias writes cannot replace it. Keep `sleep-<UUID>:latest` tags and their CAS blobs unchanged while referenced. The resolver checks manifest identity, not multi-gigabyte blob content on every request; unsupported concurrent edits through generic registry/file operations are not a deployment mechanism. Preserve active and historical artifacts for rollback.

After a second deployment, restore the previous one using the generation shown by `deployment`:

```sh
python3 scripts/training/sleep_lab.py rollback \
  --namespace-dir /path/to/models/sleep/beacon-lab \
  --expected-generation 2
```

Rollback revalidates the prior assessment, artifacts, and pinned manifest before restoring the reference, then increments the generation. The rolled-back model remains on disk. A first deployment has no previous sleep deployment to restore; original base tags remain untouched. Neither command starts/stops a daemon, unloads an active runner, changes the configured ordinary aliases, nor automatically runs on a timer. Historical assessment summaries remain `not_activated` because they describe evaluation evidence; `deployment` is the authoritative active-reference view.

## Verification

```sh
python3 -m unittest discover -s tests -p 'test_training_sleep*.py' -v
go test -mod=readonly ./server ./x/trainingworker -run 'TestSleep|TestTrainHTTP|TestSubmitTraining'
```

CPU tests exercise dispatch, idempotency, cancellation, restart recovery, parent integrity, replay, export failure, and gates with mocked training. Runner tests cover request isolation, HF continuation decoding, model changes, truncation, redirects, remote tags, and report compatibility with mocked inference. Assessment tests cover score recomputation, artifact mutation, parent/baseline matching, immutable publication, and restart-visible status. Real CUDA/MPS training, retained-knowledge gains, and GGUF forward parity require the lab smoke; CPU tests do not establish those results.

## Bounded on-policy distillation (experimental)

Set `recipe: "on_policy_distill_v1"` in the same sleep payload, optionally with
`distill_max_tokens` (1–64, default 32) and `distill_weight` ((0,1], default 0.5).
Omission of `recipe` keeps `sft_rehearsal_v1`. Distillation parameters require
that recipe; zero values select defaults. Existing assessment and promotion
gates apply unchanged.

The optional `teacher_context` selects a versioned conditioning template for
this recipe. Omission or `"system_reference_v1"` preserves the original system
message containing the approved answer. `"user_reference_v1"` instead places
the approved answer beside the question in the teacher's user message, with an
explicit system instruction to return only that reference answer. Student
rollouts still see only the question. This setting is part of the immutable
request, training metrics and rollout audit; experiment summaries reject a
teacher-context change within a recipe across seeds or cycles. Use separate
experiment manifests to compare these variants. Other recipes reject this field.

Each microbatch samples a fresh continuation from the current student using
only the question. A frozen teacher sees the approved answer in its selected context
and scores those exact continuation token IDs. The objective is full-vocabulary
forward KL (teacher || student), temperature 1, averaged over continuation tokens,
plus completion-only SFT with weight `1 - distill_weight`. Both scoring passes
and rollout disable dropout; only the student receives gradients. The teacher
uses the pinned base and, on later cycles, the frozen parent adapter. Both use
the student's chat template, with thinking disabled. Prompt and answer budgets
are strict: overlength examples fail rather than truncate.
Sampling explicitly excludes model-authored repetition penalties, forced tokens,
and suppression lists, including Transformers versions that otherwise merge
model defaults into a fresh generation configuration.

Version 1 requires non-QLoRA models up to 3B parameters, a single process,
batch size one, and an explicit HF chat template accepting system messages.
The teacher stays in float32 on CPU alongside the student on its training device;
this can be slow and requires substantial host RAM (roughly 12 GB of teacher
weights at 3B, plus working memory and student weights). Gradient checkpointing
and compilation are disabled. This is not alternating teacher/student offload.
The usual four microbatches per optimizer step remain in effect.
On the WSL ROCm pilot, limiting CPU math-library threads before Python startup
avoided severe teacher overhead: `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OPENBLAS_NUM_THREADS=4 BLIS_NUM_THREADS=4`. These are measured lab settings,
not universal defaults; size them for the host and concurrent workloads.

`distill_rollouts.jsonl` records source IDs, generated token IDs, optimizer-step
indices, prompt lengths, and component losses inside the private cycle directory.
Treat it as training data. Outcome metrics record the objective, weight, rollout
budget and actual sequence/token counts; the training-token bound counts both
student scoring passes and the teacher pass, with generation bounded separately.

CPU tests use a tiny randomly initialized GPT-2 and the real stock Trainer,
without downloading model weights. They verify forward-KL gradients, causal token
alignment, answer masking, fresh rollouts across optimizer steps, and frozen
teacher weights. Tested with PyTorch 2.15.0 CPU and Transformers 4.57.6.
This establishes implementation behavior, not retention benefit. Five-cycle,
three-seed GPU comparisons against rehearsal, export parity, and MPS validation
remain required before selecting this recipe for deployment.

## Compare five-cycle runs across training seeds

`summarize` reads saved `evaluate-hf` / `evaluate` reports without loading models,
training, or promoting anything. Run each recipe over all five fixture cycles
for at least three matching training seeds. Use identical **evaluation** settings,
including the evaluation seed, across every report. The training seed varies
between runs; the evaluation seed stays fixed. For every cycle, evaluate the
previous adapter, candidate adapter, and exported model against that cycle's
fixture. The previous adapter digest must match the preceding candidate digest;
all runs must start from the same base digest.

Create an experiment manifest with this structure (repeat the cycle entry for
cycles 1–5 and the run entry for each recipe/seed pair):

```json
{
  "version": 1,
  "runs": [{
    "recipe": "sft_rehearsal_v1",
    "seed": 10,
    "cycles": [{
      "cycle": 1,
      "previous": "rehearsal/seed-10/cycle-1/previous.json",
      "candidate": "rehearsal/seed-10/cycle-1/candidate.json",
      "exported": "rehearsal/seed-10/cycle-1/exported.json"
    }]
  }]
}
```

Paths are relative to the manifest's directory (absolute paths also work).
The abbreviated example above is deliberately incomplete: the command rejects
missing cycles, duplicate recipe/seed pairs, unequal seed sets, manually scored
reports, changed settings, disconnected model histories, and counts that disagree
with saved answers. Recipe and training-seed labels are supplied experiment
metadata, not attestations of the training that produced each model.

```bash
python scripts/training/sleep_lab.py summarize \
  --fixture /tmp/sleep-fixture.json \
  --manifest /path/to/experiment.json > /tmp/sleep-comparison.json
```

The JSON includes each cycle's per-group candidate/export accuracy, gate reasons,
report hashes, and per-seed metrics. Recipe summaries report means and 95% percentile
bootstrap intervals from 2,000 resamples of **whole training-seed runs** (fixed
bootstrap RNG seed 0). When both recipes are present, paired intervals summarize
`on_policy_distill_v1 - sft_rehearsal_v1` using matching seeds.

All scores are fractions, so `0.05` means five percentage points. Metrics are:

- Mean acquisition gain over five cycles: candidate minus previous on new facts.
- Mean earlier-fact loss over cycles 2–5: previous minus candidate on earlier
  batches, weighted by probe count within each cycle; lower is better. Corrected
  facts belong to the separate correction group and are excluded from this loss.
- Final candidate/exported fact accuracy: weighted over all batch and correction
  probes, excluding general/protocol probes.
- Gate pass fraction: fraction of the five cycles passing all retention gates.

Failures remain visible in the summary; they do not prevent summarization or
silently remove a seed. This command exits zero when a valid summary is produced,
even if individual gates fail. It never selects a recipe or authorizes deployment.
Three seeds provide coarse uncertainty estimates, and the tiny synthetic fixture
cannot establish general retention benefit. Artifact-bound assessments and real
GPU/export validation are still required.

## Cycle resource observations

New `outcome.json` records include a `resources` object on success and failure:

- `wall_seconds`: elapsed cycle-worker time through candidate release, excluding
  queue wait and the final outcome-file write.
- `stage_seconds`: isolation, preparation, combined training/export, and release
  durations for stages reached. Preparation includes parent verification and replay
  selection; total wall time also includes final artifact hashing/validation.
- `observed_max_bytes`: sampled process RSS and available CUDA allocated/reserved
  or MPS allocated/driver usage. Unavailable metrics are omitted, not reported as zero.
- `samples`, `sample_errors`, and `sample_interval_seconds`: observation coverage;
  the nominal interval is 100 ms, with additional samples at stage boundaries.

These are **sampled maxima, not guaranteed peaks**. Short-lived allocations can be
missed. Host RSS covers the worker process and existing allocations, not subprocesses
used for export. CUDA values sum allocator usage across devices; MPS values are
queried only while the worker has a loaded MPS model. Device counters do not measure
all driver allocations or other processes. The collector never initializes CUDA,
resets allocator statistics, or changes admission policy. On non-Linux hosts, host
RSS uses `psutil` when installed; missing support leaves that field absent.

The sampler stops before writing the durable outcome, including on training or
release errors. Duplicate deliveries return the original outcome and measurements.
Older outcomes remain valid without this field. These observations help size manual
lab runs; they do not enforce memory budgets or provide inference preemption.

### Bind experiment summaries to training artifacts

For stronger local evidence, set the experiment manifest's `version` to `2` and
add `cycle_dir` to **every** cycle entry, alongside the three report paths:

```json
{
  "cycle": 1,
  "cycle_dir": "models/sleep/rehearsal-seed-10/00000000-0000-4000-8000-000000000001",
  "previous": "reports/seed-10/cycle-1/previous.json",
  "candidate": "reports/seed-10/cycle-1/candidate.json",
  "exported": "reports/seed-10/cycle-1/exported.json"
}
```

Replace the example directory with the real completed cycle directory. Paths are
relative to the experiment manifest. Use the same `summarize` command. Version 2
reads local artifacts and may take time hashing large adapter/GGUF files. It does
not run inference or write assessments or activation references.

The summary checks each recipe/seed label against `cycle.json`, requires the
recorded outcome recipe to agree, and verifies the five parent-linked cycles stay
in one namespace per run. Cycle directories cannot be reused across entries.
Training examples must exactly match that fixture batch, including order and the
fifth-cycle correction. Step, context, example limits, and QLoRA settings must
match across the experiment; distillation parameters must remain constant within
a recipe. Matching step limits do not imply equal compute cost between recipes.

The existing assessment checks recompute scores and bind previous/candidate HF
identities and the exported standalone GGUF to the actual artifacts on disk.
Failed retention gates remain in the summary. Invalid or changed artifacts fail
the command instead. Each cycle includes request/manifest/outcome fingerprints,
adapter/GGUF digests, lineage, and any recorded resource observations. Missing
resource observations in older outcomes remain `null`.

Output identifies `evidence_mode: "local_artifacts_rechecked"` for version 2 and
`"report_only"` for version 1. Version 2 provides checked local provenance at the
time of summarization, not signed attestation of training or protection against
someone rewriting all local evidence. Deployment still requires its separate
artifact-bound assessment and explicit promotion.

## Full worker CPU smoke test

`tests/test_training_sleep_worker.py` exercises `run_sleep` through the actual
`process_training_request` implementation, stock Trainer, HF model/tokenizer loading,
and PEFT adapter loading/saving. It constructs a tiny random Llama model and chat
tokenizer in a temporary directory, with network access disabled through the HF
offline settings. It uses a local model path only inside this test; the public
sleep API continues to require a pinned HF repository and revision.

The test runs rehearsal followed by two cumulative on-policy distillation cycles,
the last with the optional parent KL objective. It checks nonzero trained adapter
updates, reloads each saved adapter and tokenizer, verifies the parent digest
remains unchanged, and checks duplicate delivery does not retrain.
An overlength fourth cycle exercises a real Trainer failure and verifies model/timer
cleanup, parent preservation, and a durable error outcome with resource observations.
It runs in a separate CPU-only subprocess to isolate worker globals and timers.

```bash
# Use the training Python environment (torch, transformers, datasets, PEFT).
python -m unittest discover -s tests -p test_training_sleep_worker.py
```

Validated on the Linux CPU host on 2026-11-04 with PyTorch 2.15.0 CPU,
Transformers 4.57.6, and PEFT 0.21.2. The test skips when the training dependencies
are absent. This confirms worker integration and failure cleanup; random tiny-model
updates do not establish fact acquisition or retention. GGUF conversion/serving,
CUDA and MPS validation, and the five-cycle/three-seed experiment remain open.

### Run the worker smoke test on ROCm

ROCm PyTorch uses the `cuda` device/API namespace and exposes the HIP build version
as `torch.version.hip`; see [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html).
A CPU-only torch environment returning `torch.cuda.is_available() == False` does
not establish whether the host has a usable ROCm runtime. Check `rocminfo`, then
check availability from the ROCm training environment itself.

The worker smoke test now accepts an explicit GPU mode:

```bash
HIP_VISIBLE_DEVICES=0 ACCELERATE_USE_CPU=false \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  /path/to/rocm-venv/bin/python tests/test_training_sleep_worker.py \
  --worker-smoke --device cuda
```

Select the intended GPU index for your host. The test refuses CPU fallback,
checks the student's actual parameter device, requires observed GPU allocations,
and reports the GPU name, torch/HIP versions, and backend. Training results now
include `device` and `accelerator_backend`; AMD runs report `cuda` and `rocm`
respectively. Resource keys named `cuda_allocated_bytes` / `cuda_reserved_bytes`
also apply to HIP because they use that shared PyTorch API.

Install a compatible AMD torch wheel into an isolated environment; the existing
training bootstrap's default NVIDIA wheel index is not a ROCm installer. AMD's
[PyTorch playbook](https://developer.amd.com/playbooks/pytorch-rocm-llms/) documents
the device-specific ROCm wheel installation. The smoke test uses ordinary LoRA,
not bitsandbytes/QLoRA, and starts no inference listener.

**ROCm validation, 2026-11-04:** the full worker smoke passed on the WSL RX 7900 XTX
(`gfx1100`) with Python 3.12.3, torch `2.13.0+rocm10.0.0` (HIP `7.15.26333`),
Transformers 4.57.6, PEFT 0.21.2, Accelerate 1.15.0, and Datasets 5.0.1.
Both rehearsal and cumulative distillation updated adapters on the GPU, preserved
the parent, reloaded successfully, and passed the intentional overlength failure
cleanup checks. The CPU regression suite passed 106 tests after the same fix.

The first GPU attempt exposed a checkpointing bug: the worker enabled non-reentrant
checkpointing directly, but Trainer enabled it again with its default reentrant
mode. Frozen embedding inputs then caused the loss to have no gradient. The worker
now also passes `gradient_checkpointing_kwargs={"use_reentrant": False}` through
`TrainingArguments`. The CPU smoke explicitly enables checkpointing for rehearsal
so this failure remains covered without GPU hardware.

The isolated validation environment is `/tmp/zerollama-sleep-rocm-venv`. Reproduction
for this specific gfx1100/WSL setup used:

```bash
uv venv --python 3.12 /tmp/zerollama-sleep-rocm-venv
uv pip install --python /tmp/zerollama-sleep-rocm-venv/bin/python \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  'torch[device-gfx1100]==2.13.0+rocm10.0.0'
uv pip install --python /tmp/zerollama-sleep-rocm-venv/bin/python \
  'transformers==4.57.6' 'peft==0.21.2' 'datasets==5.0.1' 'accelerate==1.15.0'
```

That wheel's packaged runtime lacked the WSL `librocdxg.so` bridge and failed GPU
initialization even though host `rocminfo` worked. Linking the existing host bridge
into **this venv only** resolved it:

```bash
ln -s /opt/rocm/lib/librocdxg.so \
  /tmp/zerollama-sleep-rocm-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocdxg.so
```

This is a recorded workaround for this package layout and host, not a general ROCm
installation step. No host drivers or production services were changed. The small
random-model smoke establishes ROCm training execution and lifecycle behavior;
real-model five-cycle retention experiments, GGUF serving, NVIDIA CUDA and MPS
qualification remain separate work.

See [real-model ROCm findings](./sleep-lab-findings.md) for the first Qwen2.5
0.5B train/export/serve run, the Qwen template detection fix, and the failed
qualification result. A successful export alone does not establish retention.

## Explicit evaluation decoding policy

New reports record `decoding_policy: "greedy_v1"`. HF evaluation uses a fresh
single-beam, non-sampling generation configuration, preserving the model's BOS/EOS
IDs but clearing model-specific repetition penalties, suppression, forced tokens,
and minimum-length settings. The HTTP runner explicitly requests top-k 1,
top-p 1, min-p 0, no mirostat, repetition penalty 1, and zero presence/frequency
penalties. End markers and chat templates remain part of the model identity.

Earlier reports could inherit `generation_config.json` or server defaults; they
remain historical evidence but must not be mixed with `greedy_v1` reports in a
gate or experiment. Exact settings comparison rejects that mixture. Rerun all
three reports together. Explicit greedy settings do not guarantee identical
answers across precision formats or inference backends.

`/api/show` now sorts parameter names in both its parameter display and generated
Modelfile, retaining the order of values such as stop sequences. This prevents
random map iteration from causing false serve-configuration identity changes.
The identity check itself remains strict.

The persistent ROCm validation environment is now
`/home/ewhal4/zerollama-lab/sleep-rocm-venv`, using the same pinned packages and
venv-local WSL bridge workaround recorded above. CPU smoke subprocesses hide both
CUDA and HIP/ROCR devices; hiding only CUDA is insufficient under ROCm.

## Record bounded generation failures

Evaluation still aborts on an output limit by default. For a baseline that loops
on unknown facts, pass `--record-truncations` to **all three** evaluation commands
(`evaluate-hf` for previous/candidate and `evaluate` for export). Their generation
budgets and execution settings must match as usual.

This opt-in mode completes the remaining probes when an output hits its token
limit. It stores an empty scored answer (wrong, including when the partial text
happens to match), plus `probe_failures[id]` containing `kind: "generation_limit"`
and the raw partial response. It requires nonempty reference answers. Reports
record `truncation_policy: "record_failure"`; default runs record `"reject"`.
Input truncation, transport errors, malformed responses and model-identity changes
still abort evaluation. No probe is removed from coverage.

A baseline's generation-limit failures can contribute wrong answers to a complete
assessment. Any such failure on the **candidate or export** forces gate rejection,
regardless of aggregate accuracy. Malformed failure records are rejected. Reports
with different truncation policies cannot be combined. Historical reports remain
readable, but rerun all three when adopting the new mode.

The first full real-model assessment using this mode was saved as rejected; see
[the findings](./sleep-lab-findings.md). It demonstrated new-fact acquisition but
failed the general-capability and export-parity gates, so it was not promoted.

## Diagnose the contextual teacher before a distillation study

`check-teacher` greedily generates from the frozen float32 CPU teacher using the
same selected privileged context as `on_policy_distill_v1`. It reads only the
selected batch's approved training examples, not the fixture's held-out probes:

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 BLIS_NUM_THREADS=4 \
python scripts/training/sleep_lab.py check-teacher \
  --fixture fixture.json --cycle 1 \
  --model Qwen/Qwen2.5-0.5B-Instruct --revision PINNED_HF_COMMIT \
  --max-tokens 32 --context-length 512 > teacher-diagnostic.json
```

For later cycles, use `--adapter /path/to/frozen-parent/lora_adapter`; do not
supply the newly trained candidate. Match the planned teacher identity and
context budget. Use `--teacher-context user_reference_v1` to check the new
conditioning variant; omission checks the original `system_reference_v1`.
This command does not train, export, register, or activate.
Its output includes raw references/responses and is private training data.

The report identifies privileged context and deliberately lacks the retention
report schema, so it cannot enter assessment or experiment gates. Exact matches
are diagnostic only: additional correct wording can fail exact match, and greedy
completions do not characterize all distributions scored on student rollouts.
Output-limit failures retain their raw text and never count as exact matches;
input truncation and identity changes abort the diagnostic. A completed report
returns success even when no answer matches; it is not a pass/fail training gate.

The first pinned Qwen pilot's teacher ignored all eight reference codes in these
greedy training-example checks. Investigate teacher conditioning on development
training data before committing to a full distillation study; this observation
does not justify tuning against final held-out retention probes.

## Runtime provenance

New successful and failed cycle outcomes include `environment`: Python and OS
architecture, installed training-package versions, loaded PyTorch version and
HIP/CUDA build, PyTorch thread counts, and an allowlist of CPU math-library thread
settings. If CUDA/HIP is already initialized, it also records the current device
name and memory capacity. Collection does not import PyTorch, initialize a GPU,
change thread settings, or copy the full environment. Missing observations are
recorded as unavailable rather than hiding the training result.

Version 2 experiment summaries carry this environment alongside each cycle's
resource evidence. Older outcomes remain readable with unavailable environment
metadata; they are not rewritten. This is local runtime provenance, not signed
attestation, a driver inventory, or a record of converter subprocess environments.

## Approved retention rehearsal

A first cycle has no earlier knowledge journal to replay. To rehearse unrelated
behaviors, optionally include `retention_examples` in the approved SLEEP payload.
Each record uses the same `source_id`, `prompt`, and `response` fields as knowledge
examples, for example:

```json
"retention_examples": [
  {"source_id": "development-copy-1", "prompt": "Repeat exactly: lime", "response": "lime"}
]
```

This is a training-data pool, not an evaluation suite. Supply independently
prepared development examples, with provenance and approval, before running the
final evaluation. Do not copy failed held-out questions, expected answers, or
paraphrases into this pool. `approved: true` covers both example lists. No pool
is synthesized automatically from chats, failed probes, or teacher diagnostics.
The example above illustrates the schema; it is not a validated retention corpus.

The pool supports up to 128 records and requires `max_examples >= 4`. Source IDs
and normalized prompt text must be unique and disjoint from current knowledge
and replay. API validation checks current knowledge; the worker also checks the
inherited replay before training. Parent and child requests must carry the same
pool in the same order. Start a new lineage to change or remove the pool.
Retention records remain separate from the knowledge/correction journal.

The Python worker also checks this boundary before training: the dispatched pool
must match the durable request, and cumulative training requires the parent
adapter's sibling `outcome.json` with a successful status, matching cycle ID and
adapter digest. The pool must match the parent's recorded pool hash. Older
successful outcomes without retention metadata represent an empty pool; they
cannot be used to introduce a pool into an existing lineage. A copied adapter
without its parent outcome is not sufficient for a cumulative SLEEP cycle.
Assessment independently rechecks both current and parent pool bindings.

`bounded_quarter_v1` first selects knowledge replay with the existing policy.
For F selected fact rows and an example limit L, it reserves
`min(pool_size, max(1, floor(F/3)), floor(L/4))` retention rows, reduces the fact
selection budget by that number, and shuffles deterministically using the training
seed. This targets roughly a quarter of the selected rows; with fewer than three
fact rows the minimum one retention row can exceed that fraction. No additional
optimizer steps or token allowance is added. Omission preserves the old replay
selection exactly. Both recipes train the selected rows using their existing
objectives. A separate KL loss requires the explicit option below.

Outcomes record the full pool hash, size, mix-policy version, and selected retention
source IDs. Assessments reject direct retention-source-ID or normalized-prompt
matches with held-out probes and verify the pool hash against the worker outcome.
These checks cannot detect semantic paraphrases or establish independent sourcing;
the operator still owns the development/final-test split. Artifact-bound experiment
summaries require the same pool across recipes, seeds, and cycles.

CPU and ROCm tiny-model worker tests cover this path. No real-model retention gain
has yet been established for the new pool; the earlier Qwen candidates remain
rejected and their evidence has not been changed.

## Optional parent KL retention objective

For an approved, nonempty `retention_examples` pool, add these fields to the
SLEEP payload to try a separate behavior-preservation loss.

```json
{
  "recipe": "on_policy_distill_v1",
  "retention_objective": "parent_kl_v1",
  "retention_weight": 1.0
}
```

Omitting `retention_objective` or setting it to `""` keeps the original request
identity, row selection, sampling and loss. Only `parent_kl_v1` accepts
`retention_weight`, a finite number in (0, 10]. An explicit 1.0 and omission
identify the same enabled request. The pool remains fixed across the lineage.
A manual child cycle may enable, disable or reweight the objective, since it
controls the current update. It must explicitly request any desired anchor.

Each microbatch still trains one row from the unchanged `bounded_quarter_v1`
mix. It also takes one prompt from the **full** pool, shuffled once with a
private RNG seeded by the training seed. The same order repeats after every
prompt has been used. A short run may cover only a prefix. All formatted anchor
prompts must fit `max_length` together with `distill_max_tokens` before training
starts. Longer prompts fail without truncation.

The student samples a fresh continuation. The student and the same frozen CPU
teacher score those tokens given identical plain user prompt tokens. The teacher
uses the pinned base in cycle one and the frozen parent adapter thereafter.
The anchor ignores `response` and `teacher_context` and has no SFT term. A pool
row selected separately for the ordinary mix still uses its approved response.
Both KL terms use full-vocabulary forward KL (teacher || student), temperature
one, averaged over their respective continuation tokens.

```text
loss = (1 - distill_weight) * SFT + distill_weight * contextual_KL
       + retention_weight * plain_prompt_KL
```

With the anchor, each microbatch has five scoring passes and two rollouts.
Multiply `max_steps * 4` by `5 * max_length` for the training-token upper bound
and by `2 * distill_max_tokens` for the generation-token upper bound. The mixed
dataset size and optimizer-step limit stay fixed. Extra sampling consumes RNG
draws, so matching seeds do not imply identical later continuations.

In `outcome.json`, `training.distillation` records `retention_objective`,
`retention_weight`, `retention_sequences`, `retention_rollout_tokens` and
`anchored_sources` in first-use order. The original sequence and token counts
cover the mixed rows alone. The unweighted `sft_loss_sum`, `distill_loss_sum`
and `retention_loss_sum` accompany `combined_loss_sum` before gradient accumulation.
Each mixed-row audit record in `distill_rollouts.jsonl` is followed by its
`kind: "retention_anchor"` record.

Assessment checks each cycle's recorded objective and resolved weight against
its own request, including the parent when present. Historical outcomes without
these fields remain compatible with disabled requests. Version 2 experiment
summaries require matching objective and weight across all recipes, seeds and
cycles. Use separate manifests for ablations. The CPU tests exercise the
implementation only. No real-model run has established a retention benefit.

## Development fixture for retention experiments

Generate a separate, public development fixture with:

```sh
python scripts/training/sleep_lab.py fixture --profile development_v1 > development-fixture.json
```

The default `fixture` command still emits the original Vela fixture unchanged.
The new profile uses disjoint Lyra development fact identities and includes five
batches of eight facts plus a fifth-cycle correction. Every evaluation cycle also
contains sixteen general probes (arithmetic and copying) and eight strict JSON
protocol probes. Its sixteen `retention_examples` are independent training rows
with different operands, JSON records, source IDs and prompt text from the probes.
Task families intentionally overlap; this checks transfer within simple synthetic
tasks rather than broad capability preservation.

For training, explicitly copy the selected batch's `examples` and the fixture's
whole `retention_examples` pool into the approved payload. Evaluation commands
continue to read only `probes`; they do not feed retention examples to the model.
Keep the pool, recipe settings, budgets and seeds fixed across compared runs.
The fixture declares `purpose: "development_only"`: it is suitable for diagnosing
and choosing configurations, not for an untouched final test claim. Freeze a
separately sourced final suite before reporting a retention benefit. Prior Vela
results remain historical diagnostics and are not rewritten or mixed into this
fixture's assessments.

Under the fixed quarter-quota rule, eight first-cycle facts select two retention
rows from the sixteen-row pool. The saved outcome identifies which rows were
selected. Do not confuse pool size with the number of rehearsed examples, or
change the seed after inspecting evaluation failures to pick favorable rows.

## Learning-rate development studies

SLEEP accepts optional `learning_rate` between `1e-7` and `1e-3`. Omission keeps
the existing `2e-4` trainer default; an explicit `2e-4` normalizes to the same Go
request identity. Zero, negative, nonnumeric and non-finite values are rejected.
This controls the configured initial rate of the existing scheduler, not a new
schedule or a constant per-step rate. The actual configured rate is recorded in
the training result and passed unchanged to Trainer.
Assessment requires matching trainer evidence for a nondefault rate and checks
any recorded rate against the request. Historical outcomes without this telemetry
are compatible only with the original default.

Use separate experiment manifests for rate sweeps: artifact-bound summaries
require matching rates across their recipes, seeds and cycles. Older requests
without the field resolve to `2e-4`. Keep the dataset, retention pool, random
seeds, teacher context, optimizer-step budget and export format fixed when
isolating rate effects. Choose configurations on development data, then freeze
them before final evaluation. A lower rate is not itself a retention guarantee.

## Evaluation precision and output-budget guidance

`evaluate-hf --precision auto|float32|bfloat16` controls base-model load precision.
`auto` preserves the previous behavior: BF16 for CUDA/HIP and float32 for CPU/MPS.
New HF identities record the resolved precision and include it in their digest.
Baseline and candidate must have matching declared precision; do not mix new
reports with older reports that omit it. Historical pairs remain readable.
The adapter may retain higher-precision PEFT parameters; this field describes the
requested base-model load policy, not a claim that every tensor has one dtype.

New evaluation reports use `prompt_policy: "budget_guidance_v1"`. Both HTTP and
HF evaluators append the exact short-output instruction used by zerollama chat:
“Keep the reply concise; the remaining output budget is tight.” This insertion
is idempotent in the server and matches all supported lab output budgets, which
are below the server's 12,288-token threshold. The message still contains no
reference answers or source passages. Privileged teacher diagnostics keep their
actual teacher context and record `teacher_context_v1` instead.

Earlier HF reports omitted this instruction while `/api/chat` added it. Thus some
prior parity comparisons were confounded by different prompts. Re-evaluate all
roles under the same policy; the gate rejects mixed settings. Keep immutable
historical assessments unchanged and save diagnostic reassessments separately.
The server's debug-render-only chat path now resolves sampling options so its
rendered prompt includes the same budget guidance as real inference.

## Per-probe export diagnostics

Aggregate parity scores can conceal an export regression offset by a different
correct answer. Inspect the individual outcomes using existing executed reports:

```bash
python scripts/training/sleep_lab.py compare-export \
  --fixture development-fixture.json --cycle 1 \
  --candidate candidate.json --exported exported.json > export-comparison.json
```

This command requires an HF candidate and an HTTP-served export, identical
execution settings (including prompt policy), source-free execution, and scores
that can be reproduced from the supplied fixture and answers. It reports each
changed answer as a regression, improvement, or different wrong answer, together
with group counts and generation-limit failures. Facts use the scorer's answer
normalization; protocol answers use strict stripped text. `same_answer` means
matching normalized scored answers and failure status, including matching wrong
answers; it does not establish token or logit parity. Partial generation-limit
responses are not treated as successful answers.

The output includes reference and model answers, report hashes, settings and
identities. It is a report-only diagnostic: it does not revalidate model files,
change acceptance thresholds, write an assessment, or authorize activation.
Continue to use `assess` for artifact-bound acceptance decisions.

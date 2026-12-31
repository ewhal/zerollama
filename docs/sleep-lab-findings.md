# SLEEP lab findings

## Qwen2.5 0.5B on ROCm, 2026-11-04

One real-model rehearsal cycle completed on the WSL Radeon RX 7900 XTX.
It trained a cumulative LoRA adapter, merged and exported F16 and Q4_K_M GGUF,
and ran held-out HF and native serving probes. This is pipeline validation,
not a passing retention experiment. No candidate was promoted.

The base was `Qwen/Qwen2.5-0.5B-Instruct`, pinned to
`7ae557604adf67be50417f59c2c2f167def9a775`. The run used fixture batch 1 (eight
approved examples), seed 0, 50 optimizer steps, context limit 512, four
microbatches per update, ordinary LoRA, and the `sft_rehearsal_v1` recipe.
Evaluation used greedy decoding, seed 0, a 1,024-token context and up to 512
new tokens. The default 128-token evaluation was also attempted.

The stack was torch `2.13.0+rocm10.0.0`, HIP `7.15.26333`, Transformers 4.57.6,
PEFT 0.21.2, and Accelerate 1.15.0. Export used the existing b11351 llama.cpp
converter and quantizer. The SLEEP worker was invoked directly in an isolated
Python process; this run did not test Go queue admission or restart recovery.

### Serving failure and fix

The first imported Q4_K_M tag returned empty responses for every probe. Its
manifest contained the model and parameter layers but no template layer.
Direct llama.cpp chat with the same GGUF returned `cobalt-31` for the first
probe, isolating the failure to zerollama's import/rendering path.

The GGUF correctly contained the original Qwen Jinja chat template. Zerollama's
named-template detector did not recognize that template and fell back to raw
prompt rendering. Added `qwen2.5-instruct` recognition plus its default system
message, ChatML turns, tool definitions, calls and grouped tool responses.
The reference is the pinned model's
[tokenizer configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json).
Golden text-conversation fixtures were rendered from that Jinja template.

Re-importing the same GGUF with the rebuilt binary produced nonempty answers.
The unchanged GGUF SHA256 was
`455d6e9b4ca9d313b9c3ba20d4483471aaddcac02e3d62106ee0ac6bd607fea5`.
Existing tags need re-importing to acquire the template layer; the fix does not
rewrite their manifests automatically.

### Qualification result

- Frozen HF base: evaluation aborted on `Vela-1-2` at the 512-token generation
  limit. No valid baseline score report exists; truncation was not counted as a
  successful answer or silently removed from coverage.
- HF adapter candidate: seven of eight new facts correct; arithmetic returned
  `5` instead of `7`; the strict JSON protocol probe passed.
- Q4_K_M after template repair: seven of eight facts correct, with a different
  wrong fact; arithmetic passed, but the protocol answer was `{"ok":false}`
  instead of `{"ok":true}`.

The export protocol failure and general/protocol disagreement prevent
qualification. The incomplete baseline also prevents acquisition/retention
assessment. Do not infer retention benefit from this one cycle or pool these
results into a complete five-cycle experiment. No assessment or active reference
was written.

### Resource observations and artifacts

The worker recorded approximately 51 seconds through release, including about
36 seconds in Trainer. Sampled worker maxima were about 1.32 GB of GPU allocated
memory, 1.44 GB of GPU reserved memory and 2.74 GB of host RSS. These are decimal
GB, sampled observations, and exclude export subprocesses; they are not guaranteed
peaks or production capacity estimates.

Local artifacts are under
`/home/ewhal4/zerollama-lab/sleep-qwen-20261104/`:

- `fixture.json`, `previous-error.json`, and `candidate.json`.
- `exported.json` records the initial empty-response failure; `exported-fixed.json`
  records the fresh import after template repair.
- `rehearsal-seed-0/e1e5fa23-dc0e-4e0b-b36d-a02242b1ec91/` contains the cycle,
  outcome, adapter and GGUF files.
- The isolated registry retains `sleep-qwen-candidate:v1` and `:v2` for inspection.

Serving used lab ports 11439 and 18082. The listeners were stopped after
validation. The temporary ROCm Python environment had disappeared when work
resumed; the model, cycle and registry artifacts persisted in the lab directory.

Next: obtain a complete baseline without changing the held-out fixture to fit
this candidate; investigate export precision/template parity with F16; then run
the five-cycle, three-seed rehearsal/distillation comparison. Keep failing
protocol and correction probes in the acceptance gate.

## Controlled decoding follow-up, 2026-11-04

The original HF evaluator inherited Qwen's repetition penalty of 1.1, while the
HTTP evaluator left penalties to serving defaults. The new `greedy_v1` evaluation
policy explicitly neutralizes those penalties on both paths and resets HF's
model-authored generation policy. New reports must not be mixed with earlier
reports that lack this policy in their execution settings.

Re-evaluated the existing adapter and both existing GGUFs without retraining:

- Frozen base: still truncated at 512 tokens, now on `Vela-1-0`. A complete
  baseline is still unavailable.
- HF adapter: seven of eight facts correct, arithmetic wrong, protocol correct.
- F16 GGUF: the same aggregate scores as HF, but a different incorrect fact.
- Q4_K_M GGUF: seven of eight facts correct, arithmetic and protocol correct.

The prior Q4 protocol failure is not reproduced under the controlled policy.
This does not establish token-level parity: the wrong facts differ across the
three candidate formats. F16 matches the HF aggregate export scores; Q4 differs
on the general probe. Neither result supplies the missing baseline, so no
passing assessment or promotion was produced.

A separate run initially aborted because the server's generated Modelfile listed
parameters in random Go map order. Two immediate `/api/show` requests on the same
manifest showed only the parameter ordering changing. Sorted parameter names in
both show fields, preserving list values, then reran both exports successfully
against the rebuilt lab server. The evaluator's identity check was not relaxed.

New artifacts in the same lab directory:

- `previous-greedy-v1-error.json`
- `candidate-greedy-v1.json`
- `exported-f16-greedy-v1-stable.json`
- `exported-q4-greedy-v1-stable.json`

The persistent Python environment is `../sleep-rocm-venv/` relative to that lab
directory. The F16 tag is diagnostic: the original cycle outcome binds its Q4
artifact, so the F16 report cannot be substituted into that cycle's assessment.
The lab listener on 11439 was stopped after the checks.

## Complete bounded assessment, 2026-11-04

Inspected the frozen base's raw generation: on `Vela-1-0` it repeated `0101...`,
while the arithmetic question ended normally with `7`. This was an actual
bounded generation failure, not a missing EOS definition or a transport error.
The diagnostic is saved as `baseline-diagnostic.json` and is not a score report.

Added explicit `--record-truncations` evaluation, retaining strict abort behavior
by default. Re-evaluated previous, candidate and Q4 export with identical
`greedy_v1` settings, a 1,024-token context, 128 generated tokens and seed 0.
The fixture and trained artifacts were unchanged. Baseline probes `Vela-1-0`
and `Vela-1-1` exhausted their output budgets; their partial responses are
recorded and their scored answers are empty/incorrect. All ten probes remain
in coverage. Candidate and export had no generation-limit failures.

The complete baseline got none of the eight new facts and passed arithmetic and
protocol. The HF candidate got seven facts, failed arithmetic, and passed protocol.
Q4 got seven facts and passed arithmetic and protocol. The artifact-bound assessment
therefore rejected the candidate for:

- `candidate: general capability regression`
- `export parity failed for general`

New evidence: `previous-bounded-v1.json`, `candidate-bounded-v1.json`,
`exported-q4-bounded-v1.json`, and `bounded-assessment-result.json` in the lab root.
The immutable rejected `assessment.json` is in cycle
`e1e5fa23-dc0e-4e0b-b36d-a02242b1ec91`. This supersedes the earlier "no complete
baseline" limitation for this opt-in evaluation policy, without rewriting the
earlier aborted runs. No active reference or promotion was created. The lab
listener was stopped after assessment.

## First ROCm on-policy distillation pilot, 2026-11-04

Completed `on_policy_distill_v1` on the same pinned Qwen2.5-0.5B, first fixture
batch, seed 0, 50 optimizer updates, 512-token training context and eight approved
examples as the rehearsal pilot. Used weight 0.5, 32-token rollout cap, four
microbatches per update, a frozen float32 CPU teacher and the RX 7900 XTX student.
This is a single-cycle diagnostic, not the required five-cycle, three-seed study.

The initial attempt (`5e9c4192-3d60-4b4b-8dc4-b71cb7c5289f`) sustained roughly
37 seconds per update and was interrupted before completion. Its manifest and
log retain that status. Restarted with `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, and `BLIS_NUM_THREADS` all set to 4 before Python startup
(and PyTorch threads set to 4). The completed cycle is
`distillation-seed-0/c126d242-5cb7-4ec6-b9e1-cf7ab4dfcf4e` under the existing lab
root. Training took 183.4 seconds; training plus export took 203.6 seconds.
The audit records 200 fresh continuations and 2,543 generated tokens. Sampled
worker maxima were 1,616,080,384 bytes GPU allocated, 1,765,801,984 bytes GPU
reserved and 4,126,306,304 bytes host RSS. These exclude export subprocesses and
are not guaranteed peaks.

Reused the identical pinned-base bounded baseline and evaluated the adapter and
Q4 export with `greedy_v1`, 128 output tokens, 1,024-token context, seed 0, and
`record_failure` policy. The HF adapter answered six of eight facts correctly;
Q4 answered one. Both failed arithmetic and passed protocol; neither exhausted
its generation budget. The artifact-bound assessment rejected the cycle for
candidate and exported general-capability regressions plus batch-1 export parity.
No promotion or active reference was created. The isolated import is
`sleep-qwen-distill:v1`; the lab listener on 11439 was stopped after evaluation.

Evidence in the lab root: `distillation-run.log`,
`distillation-candidate-bounded-v1.json`, `distillation-exported-bounded-v1.json`,
and `distillation-assessment-result.json`; immutable `assessment.json`, outcome,
adapter, GGUF and rollout audit remain in the completed cycle directory. Q4 SHA256:
`50bd8e31bf6b490ba0eaa62de8fafd0805dddd9abc8fe6572f9b266bbdace1e8`.
The observed parity failure does not isolate quantization from other HF/llama.cpp
execution differences. No held-out-probe tuning was performed.

Also fixed rollout generation for newer Transformers model configurations:
explicitly disable model-default merging when the API supports it, so repetition
penalties, forced tokens and suppression lists cannot silently alter sampling.
The pinned Qwen generation configuration predates that default-merging behavior,
so the running pilot was unaffected. A tiny-model regression test covers this
case; all 112 training Python tests pass in the persistent ROCm environment.

## Distillation F16 diagnostic and export selection, 2026-11-04

Imported the completed distillation cycle's existing `model.f16.gguf` as the
isolated tag `sleep-qwen-distill:f16`, without retraining or changing the cycle.
Evaluated the same ten probes using the identical bounded greedy settings.
F16 answered six of eight facts correctly, failed arithmetic with `12`, and
passed protocol; no generation-limit failures occurred. Its aggregate scores
match the HF adapter, but `Vela-1-1` became incorrect and `Vela-1-7` became correct.
The Q4 export had answered only one fact correctly. This narrows the large
aggregate fact loss to the quantized export path; it does not establish exact
HF/F16 equivalence or fix the general-capability regression.

The diagnostic report is `distillation-exported-f16-bounded-v1.json` in the lab
root. The immutable cycle assessment still binds the original Q4 artifact and
remains rejected. No promotion occurred; the lab listener on 11439 was stopped.

Added explicit `export_quant` selection to SLEEP submission and worker dispatch:
`f16`, `q8_0`, or `q4_k_m`, requiring `export_gguf`. Omission and explicit Q4
normalize to the existing default request identity; F16 and Q8 become distinct
immutable requests. Artifact-bound experiment comparisons require matching
export formats, including treating older omitted values as Q4. This permits
future controlled studies without swapping artifacts after assessment.

Validation: all 114 training Python tests passed; focused Go SLEEP/training
submission tests passed with `-mod=readonly`. Tests cover format validation,
queue propagation, default request identity, worker dispatch/artifact binding,
and mixed-format experiment rejection. The default Go command initially hit
the checkout's incomplete Go vendor metadata; module-readonly mode passed.

## Contextual teacher diagnostic, 2026-11-04

Checked the pinned base teacher on the first batch's eight approved training
questions, with their reference answers in the exact system message used by
`on_policy_distill_v1`. Used the frozen float32 CPU model, greedy decoding,
32 generated tokens and a 512-token context. All eight responses gave incorrect
codes despite the privileged answer. For example, the reference for `Vela-1-0`
was `cobalt-31`, but the teacher generated “Vela-1-0 is assigned the beacon code
10.” None hit the output limit. This is a training-example diagnostic, not a
held-out retention result. Greedy completions do not fully characterize the
teacher's distributions along student-generated trajectories, so this does not
prove a sole cause of the earlier distillation failure.

Added reusable `sleep_lab.py check-teacher` with the same shared teacher-message
builder as training. Repeated the check through that CLI and saved
`teacher-diagnostic-v1.json` in the existing lab root. The earlier ad hoc evidence
is `teacher-training-diagnostic.json`. The CLI report records privileged context
and cannot substitute for retention evidence. Teacher conditioning remains
unchanged; no held-out-probe tuning or new training occurred this step.

Added best-effort runtime provenance to future cycle outcomes and carried it
into artifact-bound experiment summaries. The diagnostic records Python 3.12.3,
PyTorch 2.13.0+rocm10.0.0 (HIP 7.15.26333), Transformers 4.57.6, PEFT 0.21.2,
Accelerate 1.15.0, Datasets 5.0.1 and NumPy 2.2.6. PyTorch used four intra-op and
32 inter-op threads; all four recorded math-library thread limits were four.
No accelerator was initialized for this CPU diagnostic. Existing immutable
training outcomes and assessments were not modified. No model was promoted and
no listener was started.

Validation: all 120 training tests passed, followed by 63 SLEEP tests after adding
outcome/summary provenance assertions. Coverage includes non-initializing runtime
capture, omission of unrelated environment values, best-effort metadata failures,
shared teacher context, bounded-output handling, identity checks, and rejection
of teacher diagnostics by the retention gate.

## Versioned teacher conditioning, 2026-11-04

Tested one alternative conditioning template on the eight approved first-batch
training examples, without consulting held-out probes to choose the prompt. It
puts the reference beside the question in the teacher's user message and uses
the system instruction: “Answer the question using the approved reference
answer. Return only the reference answer, without explanation.” The pinned
float32 CPU teacher returned the correct reference code on every example.
Raw development results are `teacher-user-context-development.json` in the lab
root. This validates greedy reference use on those training examples only.

Added opt-in `teacher_context: "user_reference_v1"` to `on_policy_distill_v1`.
The original default, `system_reference_v1`, remains unchanged. Both the training
loss and teacher-check CLI use the same versioned builder. Student generation
still receives only the unprivileged question; teacher scoring receives the same
student continuation tokens. Request identity, training metrics and rollout
records include the context variant. Artifact-bound experiment summaries reject
mixed variants within a recipe, so comparisons of variants use separate manifests.

Ran the opt-in variant on ROCm in cycle
`distillation-user-seed-0/2c26d422-7e44-4e1a-a160-be0dd203054b`: pinned model,
seed 0, first training batch, 50 updates, four microbatches per update, 512-token
training context, weight 0.5 and 32-token rollout cap. Selected F16 before training
so the new cycle binds its actual F16 export. The original default/Q4 cycle was
not changed. This is another single-cycle diagnostic, not a multi-seed ablation.

Training took 160.6 seconds; training plus export took 172.2 seconds. The audit
contains 200 fresh continuations and 1,772 generated tokens. Sampled worker maxima
were 1,616,080,384 bytes GPU allocated, 1,765,801,984 bytes GPU reserved and
3,762,388,992 bytes host RSS, excluding converter subprocesses. The new runtime
provenance identified the RX 7900 XTX and expected ROCm/Python package versions.

Using the unchanged bounded greedy evaluation settings and pinned-base baseline,
both the HF adapter and F16 export answered all eight fact probes correctly,
failed arithmetic, and failed JSON protocol. Neither exhausted the output budget.
The served model answered arithmetic with `cobalt-59` and the JSON request with
`cobalt-45`. The immutable assessment rejected both general-capability and
protocol regressions. Aggregate export parity passed, which does not imply full
HF/llama.cpp token-level equivalence. The result demonstrates acquisition on this
small fixture but also severe loss of behavior outside the learned facts.
No further prompt or training tuning was performed against those held-out probes.

Evidence in the lab root: `distillation-user-run.log`,
`distillation-user-candidate-bounded-v1.json`,
`distillation-user-exported-bounded-v1.json`, and
`distillation-user-assessment-result.json`. The cycle contains its immutable
assessment, environment, adapter, rollout audit and F16 GGUF; GGUF SHA256 is
`0d560674b4d219d21a1cd96c520717f0411193279c84a0d98799806eaa042046`.
The isolated tag is `sleep-qwen-distill-user:f16`. Nothing was promoted, and the
lab listener on 11439 was stopped after assessment.

Validation: 123 training tests passed plus eight experiment-summary tests after
adding mixed-context rejection coverage; focused Go SLEEP tests passed. Tests
cover reference isolation from student prompts, teacher gradients, context
selection/dispatch, preservation of default request identity, and rejection of
unknown or inappropriate settings.

## Explicit development retention pool, 2026-11-04

The first-cycle recipe previously had only new knowledge examples: no previous
journal existed to rehearse. Added optional approved `retention_examples` as a
separate development pool, without adding any held-out fixture prompts to training.
The pool is bounded and hashed, shares the existing step/example budget, and must
remain unchanged within a parent lineage. The worker rejects source/prompt
collisions with knowledge and replay. Assessments reject direct overlap with
held-out probe IDs or normalized prompt text; this is not a semantic leakage
detector. Experiment summaries require the same pool across all compared runs.

The selection policy and limitations are documented in the lab guide. Retention
rows use the existing recipe objective, so this is rehearsal support, not a new
regularization loss or a claim that general behavior is preserved. The final
held-out fixture and all prior real-model outcomes/assessments were unchanged.
No new full-model retention study was run in this step.

Validation: 127 training Python tests passed, including a real offline CPU worker
smoke with retention rows in both rehearsal and cumulative distillation. The same
smoke passed on the RX 7900 XTX through ROCm, including adapter updates/reload,
parent immutability, duplicate delivery, and intentional overlength failure
cleanup. The expected overlength traceback in `retention-worker-rocm-smoke.log`
is an injected failure, followed by a successful `failure_cleanup: true` result.
Focused Go SLEEP tests passed for pool validation, dispatch, and parent invariance.
No listener was started and nothing was promoted.

## Worker-side retention lineage checks, 2026-11-05

Review found that pool invariance was enforced by the Go submission path but not
by direct Python worker calls. Added pre-training checks against the durable
request and the parent adapter's saved outcome. Cumulative updates now require
a successful parent outcome with matching cycle identity and adapter digest;
adding, changing, or dropping a retention pool fails before the trainer is called.
Older successful outcomes without pool metadata remain usable for empty-pool
lineages. Assessment uses the same pool verifier for both current and parent
outcomes, including detecting parent metadata omitted from the request.

Validation: all 130 training Python tests passed, followed by 10 focused assessment
tests after adding a parent-outcome omission case. The real cumulative worker
smoke passed on the RX 7900 XTX through ROCm, with save/reload, duplicate delivery,
parent immutability and deliberate overlength failure cleanup. Evidence is
`retention-parent-rocm-smoke.log` in the existing lab root. This closes a workflow
consistency gap; it adds no evidence of real-model retention benefit. Existing
real-model cycles and assessments were unchanged. No listener was started and
nothing was promoted.

## Separate public development fixture, 2026-11-05

Added `fixture --profile development_v1` to establish a development boundary
before choosing retention configurations. The original fixture output is unchanged.
The new profile has disjoint Lyra fact identities, five sequential batches and a
correction, sixteen general probes, eight JSON protocol probes, and a separate
sixteen-example approved retention pool. Training/probe prompt text and retention
source IDs are disjoint. Task families intentionally overlap; the fixture is
explicitly public development data, not a final benchmark or a semantic leakage
proof. Tests check these boundaries and preserve the legacy CLI output.

Prepared one seed-0 pilot using the existing pinned Qwen2.5-0.5B base, 50 updates,
512-token training context, four microbatches per update, 32-token rollouts,
weight 0.5, `user_reference_v1`, and F16 export. The complete pool and request were
saved before baseline evaluation/training. No seed or mixture changes were made
in response to results. This single pilot is not a controlled retention-pool
ablation or a five-cycle/multi-seed study.

Completed cycle `development-retention-seed-0/b4c1bada-2b54-4a6a-9ca9-e0c3ba241585`.
The fixed quota/seed selected `dev-retention-add-5` and `dev-retention-add-7`;
no JSON rehearsal row was selected. The ten-row dataset produced 168 fresh
continuations over 50 optimizer updates, with 1,635 generated tokens. The count
is below the 200-microbatch upper bound because Trainer closes partial gradient
accumulation groups at epoch boundaries. Training took 137.8 seconds and training
plus export took 147.5 seconds. Sampled worker maxima were 1,593,519,104 bytes
GPU allocated, 1,809,842,176 bytes GPU reserved, and 3,960,897,536 bytes host RSS;
converter subprocesses are excluded and these are not guaranteed peaks.

Evaluated baseline, HF candidate and F16 export on identical development probes
with the existing 128-output-token, 1,024-context, seed-0 bounded greedy policy.
Baseline scored 0/8 new facts, 13/16 general and 8/8 protocol. The HF candidate
scored 8/8, 0/16 and 0/8 respectively; F16 scored 8/8, 0/16 and 4/8. None hit the
generation limit. The immutable assessment rejected general/protocol regressions
and protocol export parity. This fixed-budget pilot provides no evidence that
the small selected rehearsal subset prevents behavior collapse. It does not
isolate pool size, selection, learning rate, objective, or capacity effects.

Artifacts in the existing lab root: `development-fixture-v1.json`,
`development-retention-run.log`, `development-retention-previous-v1.json`,
`development-retention-candidate-v1.json`, `development-retention-exported-v1.json`,
and `development-retention-assessment-v1.json`. The outcome binds retention pool
hash `72e5a9e260003b694fbf01950fe89b3739507e0e5e3ce210c905374071bfa503`
and F16 SHA256 `1b5b3772e081ef16104f23bb66ff7258ad06f1789bb3a00d5d91a39d1415952f`.
The isolated tag is `sleep-development-retention:f16`. No promotion occurred;
the lab listener on 11439 was stopped after assessment.

All 133 training Python tests passed. The default legacy fixture also matched the
saved original pilot fixture byte-equivalent as parsed JSON. Real-model training,
export, registry import, inference and artifact-bound rejection completed on ROCm.

## Explicit learning-rate control, 2026-11-05

Added a bounded `learning_rate` field to SLEEP API validation and worker dispatch.
The existing `2e-4` default and request identity are preserved. New training
results record the configured rate; experiment summaries normalize older omitted
values to `2e-4` and reject mixed rates. This enables controlled development rate
studies without silently changing every SLEEP request.

Prepared one development pilot at `2e-5`, keeping the pinned model, seed 0,
50-update budget, ten selected examples, retention pool/selection, 512-token
training context, `user_reference_v1`, weight 0.5, 32-token rollouts and F16 export
unchanged from the preceding development pilot. Reused the identical frozen-base
evaluation report. This is a single development trial, not a multi-seed estimate
or final-test result.

Completed cycle `development-lr20-seed-0/9a9a6cd3-0a43-4c2f-a52f-83c4a7b5af49`.
Trainer recorded `learning_rate: 0.00002`; assessment now checks that the recorded
rate matches the requested rate. Nondefault requests cannot rely on absent rate
telemetry, while historical default-rate outcomes remain compatible.

Training took 164.5 seconds, with 177.6 seconds for training plus export. The
rollout audit contains 168 continuations and 2,008 generated tokens. Sampled
worker maxima were 1,626,945,024 bytes GPU allocated, 1,780,482,048 bytes GPU
reserved and 3,767,095,296 bytes host RSS, excluding converter subprocesses and
without a guaranteed-peak claim.

Under the unchanged bounded greedy evaluation policy, HF scored 3/8 facts,
6/16 general and 0/8 protocol; F16 scored 3/8, 10/16 and 6/8. Neither exhausted
the generation budget. The immutable assessment rejected general/protocol
regressions and general/protocol export parity. This rate is not a passing
configuration. The HF/F16 discrepancies also remain unresolved; this experiment
does not isolate merge precision from backend execution differences.

Evidence: `development-lr20-run.log`, `development-lr20-candidate-v1.json`,
`development-lr20-exported-v1.json`, and `development-lr20-assessment-v1.json` in
the existing lab root. F16 SHA256 is
`3ec9c61155571523e08a26aae4d91c7e7176cd8673bfbd2f06556a517c312fac`.
The isolated tag is `sleep-development-lr20:f16`. No promotion occurred; the
lab listener on 11439 was stopped after assessment.

Validation: 134 training Python tests and focused Go SLEEP tests passed, followed
by 11 assessment tests after adding recorded-rate binding. Coverage includes
invalid/non-finite rates, preserving default request identity, dispatch, Trainer
metadata, mixed-rate summary rejection, and missing/mismatched training evidence.

## Prompt parity and evaluation precision, 2026-11-05

Investigated the saved low-rate candidate without retraining or replacing its
artifacts. Direct HF diagnostics scored the merged BF16 checkpoint at 4/8 facts,
5/16 general and 0/8 protocol; merged float32 and unmerged-adapter float32 both
scored 3/8, 6/16 and 0/8. These aggregate matches do not prove token-level merge
parity. The diagnostic is `merge-precision-diagnostic.json`; it is deliberately
not an artifact-bound evaluation report. Added explicit HF evaluation precision
selection and digest binding, with matching baseline/candidate precision checks.
A real CLI float32 report is `development-lr20-candidate-fp32-v1.json`.

Raw-prompt serving exposed another cause: the JSON probe used 43 prompt tokens
through raw generation but 55 through chat; an arithmetic probe used 47 versus
59. Chat appended the server's short-output budget instruction, while HF did not.
Debug-render-only chat incorrectly omitted it because it passed no resolved
options to `chatPrompt`. The original and freshly built lab binaries reproduced
the discrepancy. `raw-prompt-diagnostic.json`, `raw-prompt-current.json` and
`chat-render-precision-diagnostic.json` preserve that evidence.

Added explicit, identical `budget_guidance_v1` evaluation prompts on both HTTP
and HF paths, preserving the server's idempotent insertion behavior. Fixed debug
chat rendering to resolve options without loading a runner. Verified on a rebuilt
lab binary that its rendered prompt exactly equals the corresponding HF prompt;
`chat-render-budget-policy.json` records the check. No training or teacher prompt
was changed by this evaluation-policy fix.

Re-evaluated all three roles with the new prompt policy and explicit default
BF16 HF identity. Baseline scored 0/8 facts, 12/16 general and 8/8 protocol; HF
candidate scored 2/8, 8/16 and 6/8; F16 export scored 3/8, 10/16 and 6/8.
The diagnostic artifact-bound reassessment still rejected general/protocol
regressions and fact/general parity. The protocol parity discrepancy no longer
appeared in this run. Remaining differences are not explained by this prompt fix.

New reports are `development-lr20-budget-{previous,candidate,exported}-v1.json`;
the separately saved full reassessment is
`development-lr20-budget-assessment-diagnostic.json`. The cycle's original
immutable `assessment.json` was not replaced. No promotion occurred; the lab
listener was stopped after evaluation.

Validation: 137 training Python tests passed, then the focused teacher tests
passed after recording the teacher-specific prompt policy. Focused Go SLEEP and
new output-budget debug-render cases passed; the current binary built successfully.
The broader `TestChatDebugRenderOnly` run also failed its two image subcases with
“does not support vision.” Reproduced those failures with unchanged HEAD routes;
they are existing image-preflight/test-fixture failures, outside this prompt fix.

## Per-probe export comparison, 2026-11-05

Added `compare-export` to expose individual answer changes concealed by aggregate
scores. It rescored the existing matching-policy low-rate reports without running
inference or retraining. Saved output:
`development-lr20-budget-export-comparison-v1.json` in the same lab directory.

Of eight fact probes, five normalized answers matched, one improved, and two
changed between wrong answers. Of sixteen general probes, twelve matched, three
improved, and one regressed (`dev-general-add-4`). Thus the aggregate general
improvement concealed an individual arithmetic regression. Seven protocol answers
matched; the remaining probe (`dev-protocol-7`) changed between wrong answers.
Neither report had recorded generation-limit failures. These are answer-level
diagnostics, not evidence of token/logit parity or a passing retention result.

A real CLI comparison mixing the earlier HF prompt policy with the new HTTP
policy was rejected with exit status 2. All 142 training Python tests passed,
including offsetting regressions/improvements, strict protocol scoring, malformed
failure records, mismatched settings/scores/backends, and CLI output isolation.
No assessment, gate threshold, artifact or activation state was changed.

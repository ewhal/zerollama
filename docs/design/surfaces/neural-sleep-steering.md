# Neural Sleep Steering

**Related:** [neuron-steer.md](neuron-steer.md) · [living-atlas.md](living-atlas.md) · [gpu-training.md](../training/gpu-training.md)

## Why this exists

Neural Sleep Steering is **fast-memory behavioral consolidation**: it turns live activation observations into KB-sized runtime steering profiles (`[]NeuronPush`) that take effect in `<1 ms` with zero weight mutation and zero Q4/GGUF re-quantization loss.

Weight-level SLEEP consolidation (LoRA fine-tuning, DPO/GRPO, checkpoint distillation, re-quantization) is the **slow-memory** path. It moves model weights durably, but every cycle costs minutes to hours of GPU time, incurs re-quantization drift on Q4/Q5 GGUFs, and requires swapping blobs or reloading runners to roll back. Many operational shifts — tone/format guardrails, domain policy adjustments, refusal/compliance tuning, agent persona habits — need a fast, reversible control plane first.

| Property | Fast-memory: Neural Sleep Steering | Slow-memory: LoRA / Distillation SLEEP |
|----------|------------------------------------|----------------------------------------|
| Artifact | KB-sized JSON steering profile (`≤8` pushes) | MB–GB adapter or merged GGUF weights |
| Weight mutation | **None** (runtime residual/pre-down hook) | Writes adapter or merged tensors |
| Q4/GGUF re-quant loss | **Zero** | Re-quantization drift on merge/export |
| Promote / rollback latency | **`<1 ms`** (atomic pointer swap, no reload) | Seconds–minutes (reload / blob swap) |
| Fast-memory reset | Instant (`POST /api/sleep/steer/reset`) | Revert to prior base checkpoint |
| Best fit | Rapid behavioral consolidation, per-namespace policies, reversible guardrails | Permanent knowledge/skill acquisition |

Fast-memory and slow-memory complement each other: observe and consolidate behavior immediately via Neural Sleep Steering, keep it gated and reversible in production, and only graduate long-lived behaviors into slow-memory LoRA/distillation runs when weight-level permanence is warranted.

## Closed-loop lifecycle

```text
  [1. Wake]                        [2. Sleep]                       [3. Retention Gate]               [4. Serve Control]
  ZEROLLAMA_NEURON_OBSERVE=1       zerollama sleep steer            POST /api/sleep/steer/            POST /api/sleep/steer/cycles/:id/activate
  GET /api/atlas/:model/observe    consolidate                      cycles/:id/assess                 POST /api/sleep/steer/rollback
  GET /api/atlas/:model/discover   POST /api/sleep/steer/cycles     (behavior + holdout probes)       POST /api/sleep/steer/reset
               │                                │                                │                    GET  /api/sleep/steer/active
               └────────── candidate ──────────►└─────── candidate cycle ───────►└──── passed ───────►│
                           channels                      (KB profile)                  gate           │
               ◄──────────────────────── live traffic observed under active profile ──────────────────┘
```

### 1. Wake — observe and discover

Run the server with the default-off post-gate observer enabled (`ZEROLLAMA_NEURON_OBSERVE=1` or a targeted layer list such as `ZEROLLAMA_NEURON_OBSERVE=9,10`; see [living-atlas.md](living-atlas.md)). During normal inference traffic:

- `GET /api/atlas/:model/observe` exposes per-layer Welford statistics and signed log histograms without retaining prompts or token IDs.
- `GET /api/atlas/:model/discover` ranks warm layers' widest spike-like channels (`std > 0`, `|mean| < 0.5·std`, `std ≥ 4×` layer median).
- Static weight facts and causal catalog switches come from `GET /api/atlas/:model` and `GET /api/neurons` ([neuron-steer.md](neuron-steer.md)).

Wake observation never mutates serving behavior on its own.

### 2. Sleep — consolidate into a candidate cycle

During a quiet window (or on operator command), consolidation builds a bounded steering profile (`≤8` `NeuronPush` entries) from Wake observations and/or calibrated catalog rows:

- CLI: `zerollama sleep steer consolidate <model> ...`
- HTTP: `POST /api/sleep/steer/cycles`

A consolidation cycle records:
- Target `model`, resolved GGUF `blob_digest`, and `namespace`.
- Proposed `neurons` list (channel addresses, `mode` `add`/`mul`, `dose`/`dose_unit` or `raw`).
- Provenance (source observer snapshot / discover outliers / catalog IDs / calibration notes).
- Status `pending` — creating a cycle **does not** steer live traffic.

### 3. Retention gate — assess before promotion

Before a cycle can become active, run retention probes via `POST /api/sleep/steer/cycles/:id/assess`:

- Evaluates the candidate profile against both **target behavior probes** (confirming the intended behavioral shift holds) and **retention probes** (held-out general capability, instruction following, and fluency checks to catch mode collapse or regressions).
- Records per-probe metrics, pass/fail verdict, and timestamp on the cycle record.
- Only cycles with a passing retention assessment are eligible for activation.

### 4. Serve control — instant activate, rollback, and fast-memory reset

Once a cycle passes the retention gate:

- **Activate (`POST /api/sleep/steer/cycles/:id/activate`)**: Atomically binds the cycle's profile as active for the namespace and pushes the previous active profile onto the rollback stack. Subsequent requests on `/api/chat`, `/api/generate`, and `/v1/chat/completions` pick up the new profile in `<1 ms` with no runner restart (unless bypassed with `options.sleep_steer_disable: true` or `options.zerollama.sleep_steer_disable: true`; select a non-default namespace via `options.sleep_namespace` or `options.zerollama.sleep_namespace`).
- **Rollback (`POST /api/sleep/steer/rollback`)**: Atomically restores the immediately preceding active profile for `(model, namespace)` in `<1 ms`.
- **Fast-memory reset (`POST /api/sleep/steer/reset`)**: Immediately clears the active steering profile for `(model, namespace)` back to unsteered baseline weights while keeping historical cycle and assessment records intact for audit.
- **Inspect (`GET /api/sleep/steer/active`)**: Returns the currently active profile, bound `blob_digest`, `cycle_id`, `namespace`, and effective `neurons` list.

## Safety invariants

| Invariant | Rule | Failure behavior |
|-----------|------|------------------|
| **GGUF `blob_digest` binding** | Every cycle and active pointer binds to the exact model `blob_digest` (single-shard digest or SHA-256 of ordered shards, matching Living Atlas). | Never steers a swapped, re-pulled, or re-quantized model tag. Mismatched digest is rejected on activate (`409`) and bypassed/fail-closed at inference time. |
| **`MaxNeuronPushes` (8) merge** | Effective pushes on any request are capped at `api.MaxNeuronPushes` (`8`) after dropping no-ops (`add` `0`, `mul` `1`). | Active sleep-steer pushes merge with explicit per-request `options.neurons` (explicit entries take priority on conflicting channels; same-channel adds sum, muls multiply, mul runs before add). Merged list exceeding 8 returns `400` rather than silently truncating pushes. |
| **Retention-probe gate** | Promotion requires a passing assessment from `POST /api/sleep/steer/cycles/:id/assess`. | Activating an unassessed or failed cycle is refused (`409`/`412`). |
| **Namespace isolation** | Cycles, active pointers, and rollback stacks are strictly partitioned by `namespace` (default: `default`). | Consolidating, activating, rolling back, or resetting namespace `A` cannot read, steer, or disturb namespace `B`. |
| **Atomic filesystem persistence** | State lives under `$OLLAMA_MODELS/sleep-steer/` as small JSON files (no weight writes). | Every mutation writes to a temp file in the same directory, `fsync`s, and atomically `rename`s into place so crashes never leave torn profiles or corrupt pointers. |

### On-disk layout (`$OLLAMA_MODELS/sleep-steer/`)

```text
$OLLAMA_MODELS/sleep-steer/
└── <namespace>/
    ├── active.json                     # active profile + blob_digest + previous_cycle_ids (atomic rename)
    └── cycles/
        └── <cycle-id>.json             # candidate/assessed/active profile + provenance + assessment result
```

All files are KB-sized JSON. Removing or resetting `<namespace>/active.json` immediately returns inference to unsteered weights without touching `$OLLAMA_MODELS/blobs/`. Promoting or rolling back a slow-memory SLEEP cycle in `training_sleep_activation.py` automatically resets `<namespace>/active.json` for the matching namespace while preserving `previous_cycle_ids` and `cycles/*.json` for audit.

### Merge precedence with per-request `options.neurons`

1. Load active sleep-steer profile for `(model, namespace)` **only if** its stored `blob_digest` equals the loaded GGUF `blob_digest`.
2. Merge active profile pushes with explicit per-request `options.neurons`:
   - Explicit request pushes take precedence when targeting the same channel/mode override, or combine under standard `neuron-steer.md` rules (adds sum, muls multiply; mul executes before add).
   - Drop no-ops (`mode: add` with `0`, `mode: mul` with `1`).
3. Enforce `len(merged) <= api.MaxNeuronPushes` (`8`). Reject overflow with `400`.
4. Echo the resolved effective `neurons` list in the `done` chunk so callers can audit exactly what steered the response.

## API quick reference

| Method | Path | Behavior |
|--------|------|----------|
| `GET` | `/api/atlas/:model/observe` | Wake: live post-gate Welford stats (`ZEROLLAMA_NEURON_OBSERVE=1`) |
| `GET` | `/api/atlas/:model/discover` | Wake: top spike-like candidate channels from observer summaries |
| `POST` | `/api/sleep/steer/cycles` | Sleep: create a candidate steering consolidation cycle (`pending`) |
| `GET` | `/api/sleep/steer/cycles` | List consolidation cycles (filterable by `model`, `namespace`, `status`) |
| `GET` | `/api/sleep/steer/cycles/:id` | Fetch cycle profile, provenance, and retention assessment |
| `POST` | `/api/sleep/steer/cycles/:id/assess` | Retention gate: run target + holdout probes and record pass/fail verdict |
| `POST` | `/api/sleep/steer/cycles/:id/activate` | Promote a passing cycle to active for the namespace (`<1 ms`) |
| `POST` | `/api/sleep/steer/rollback` | Restore the prior active profile for `(model, namespace)` (`<1 ms`) |
| `POST` | `/api/sleep/steer/reset` | Fast-memory reset: clear active steering for `(model, namespace)` |
| `GET` | `/api/sleep/steer/active` | Inspect active profile(s), bound `blob_digest`, and effective pushes |

### `curl` workflow

```bash
# 1. Wake — inspect live observer and spike-like channels (server started with ZEROLLAMA_NEURON_OBSERVE=1)
curl -sS "$OLLAMA_HOST/api/atlas/qwen3:8b/observe"
curl -sS "$OLLAMA_HOST/api/atlas/qwen3:8b/discover?layer=9"

# 2. Sleep — consolidate a candidate steering profile (stays candidate; does not affect live traffic)
CYCLE_ID=$(curl -sS -X POST "$OLLAMA_HOST/api/sleep/steer/cycles" \
  -H 'Content-Type: application/json' \
  -d '{
    "model_name": "qwen3:8b",
    "namespace": "ops-concise",
    "notes": "Consolidate concise operator tone from Wake layer-9 observations",
    "neurons": [
      {"layer": 9, "n": 7601, "dose": 0.35, "dose_unit": "length", "mode": "add"}
    ]
  }' | jq -r '.cycle_id')

# 3. Retention gate — assess target behavior + base retention probes before promotion
curl -sS -X POST "$OLLAMA_HOST/api/sleep/steer/cycles/$CYCLE_ID/assess" \
  -H 'Content-Type: application/json' \
  -d '{
    "namespace": "ops-concise",
    "target_probes": [
      {"name": "concise-format", "baseline": 0.40, "candidate": 0.85, "held_out": true}
    ],
    "retention_probes": [
      {"name": "math-retention", "baseline": 0.92, "candidate": 0.91}
    ]
  }'

# 4. Activate — <1ms atomic promotion (refused if assessment did not pass or blob_digest drifted)
curl -sS -X POST "$OLLAMA_HOST/api/sleep/steer/cycles/$CYCLE_ID/activate" \
  -H 'Content-Type: application/json' \
  -d '{"namespace": "ops-concise"}'

# 5. Inspect active profile
curl -sS "$OLLAMA_HOST/api/sleep/steer/active?namespace=ops-concise"

# 6. Rollback to prior active profile (<1ms)
curl -sS -X POST "$OLLAMA_HOST/api/sleep/steer/rollback" \
  -H 'Content-Type: application/json' \
  -d '{"namespace": "ops-concise"}'

# 7. Fast-memory reset — clear active steering back to unsteered baseline weights
curl -sS -X POST "$OLLAMA_HOST/api/sleep/steer/reset" \
  -H 'Content-Type: application/json' \
  -d '{"namespace": "ops-concise", "reason": "graduated to slow-memory LoRA"}'
```

## CLI quick reference

```bash
# Consolidate a candidate steering cycle from Wake observations / explicit pushes
zerollama sleep steer consolidate qwen3:8b \
  --namespace ops-concise \
  --neuron L9.N7601:0.35

# Run the retention-probe gate on a cycle
zerollama sleep steer assess "$CYCLE_ID" --probes probes.json

# Promote a passing cycle (<1ms)
zerollama sleep steer activate "$CYCLE_ID" --namespace ops-concise

# Inspect currently active steering profile(s)
zerollama sleep steer active qwen3:8b --namespace ops-concise

# Instant rollback to previous active profile
zerollama sleep steer rollback qwen3:8b --namespace ops-concise

# Fast-memory reset (clear active steering without touching model weights)
zerollama sleep steer reset qwen3:8b --namespace ops-concise
```

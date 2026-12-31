---
title: V4.1 Attention execution with shared Engram
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/execution_plan.py"
  - "afd_plugin/distributed/cam_v2_pd.py"
  - "afd_plugin/model_executor/models/npu/v41_*.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/cam_v2_a5_pd_session.py"
depends_on:
  - "../module/attention_runtime.md"
  - "../module/model_integration.md"
  - "../module/connector_contracts.md"
validation_paths:
  - "tests/unit/test_execution_plan.py"
  - "tests/unit/test_phase2_integration.py"
  - "tests/unit/model_executor/models/npu/test_v41_*.py"
  - "tests/e2e/models/deepseek_v41_flash/cam_v2_pa.py"
upstream_refs:
  - "vLLM 62d4bc3c and vLLM-Ascend 7dcdb690"
verified_platform_refs:
  - "Ascend 950: mixed eager PA/DA runs r03-r07; no crash recovery qualification"
last_reviewed: 2026-12-29
---

# RFC for V4.1 Attention execution with shared Engram

**Status: draft for architecture review.** The target is eager V4.1 Flash on
Ascend 950. Raw copy requests still terminate early. This document describes
the execution contracts and the limits of the current evidence.

## Why change the boundary?

Prefill Attention (PA) and decode Attention (DA) describe where a request runs.
Attention and FFN disaggregation (AFD) determines where routed experts run.
A PA worker and a DA worker can both prepare two microbatches while using
different transport windows. A single PA window must remain safe when both
stages want to publish. An idle data-parallel replica must never be required
to join a per-step Engram collective.

The starting point on `rfc/FULL_AFD` already supports a mixed CAM V2
Persistent service. Its PA-specific runner selection, DA-specific window
test and DBO-dependent reader teardown make the three decisions overlap.

### Before

```mermaid
flowchart TD
    Config[Deployment and model config] --> PA[PA-specific replay and DBO checks]
    Config --> DA[DA and private Engram checks]
    PA --> Factory[MRV2 factory selects PA runner]
    DA --> Generic[Generic ubatch runner]
    Config --> DBO[DBO eligibility]
    DBO --> Reader[Async output reader teardown]
    DA --> Slots[DA window policy from stage count]
    Slots --> CAM[CAM V2 session]
    Factory --> CAM
    Generic --> CAM
    CAM --> F[Shared FFN service]
```

### Proposed

```mermaid
flowchart TD
    Placement[PD placement] --> Ranks[Local to global source mapping]
    Ranks --> Session[CAM V2 session and startup negotiation]
    Config[Model and execution settings] --> Check[Validate model, Engram and transport]
    Check --> State[ModelState selects runner]
    State --> Parent[Parent replay and Engram lookup]
    Parent --> S0[Stage 0 views and private state]
    Parent --> S1[Stage 1 views and private state]
    S0 --> Dispatch[Dispatch and return to original stream]
    S1 --> Dispatch
    Session --> Limits[DispatchLimits]
    Limits --> Dispatch
    Dispatch --> Shared[One window with ordered reuse]
    Dispatch --> Separate[Independent windows]
    Shared --> FFN[Shared Persistent MegaFFN or native FFN]
    Separate --> FFN
    PA[PA KV producer] -. Mooncake Hybrid KV transfer .-> DA[DA KV consumer]
```

The two edges into the FFN describe alternative source behaviors. KV transfer
has its own request IDs and lifetime. A completed CAM exchange establishes
neither KV handoff nor the correctness of the generated tokens.

## Ownership and execution

| Owner | Decision and invariant |
| --- | --- |
| `cam_v2_pd.py`, `topology.py` | Translate the deployment role once, map local DP positions to global sources and preserve the known PA-only DP4/PCP1 guard. |
| `v41_dbo.py`, `validation.py` | Admit two-stage execution against the configured table access method and transport capabilities. |
| `config.py`, `runtime_config.py` | Classify explicit table placement independently of DBO and select local replay. Actual attachment is verified during initialization. |
| `deepseek_v41.py`, `v41_state.py`, `v41_numeric_policy.py` | Select reductions from one model policy and the parent extent. Retain that extent across microbatches and replay compaction; keep valid dispatch rows separate. |
| `v41_shutdown.py` | Retire the AsyncLLM reader and identify workers that must drain peers before native shutdown. |
| `mrv2_ubatching.py`, `v41_state.py` | Ask an eligible model state for its runner. Preserve the generic runner when the state has no hook. |
| `v41_ubatch.py`, `v41_microbatch.py`, `v41_threads.py` | Prepare the parent once, verify contiguous row coverage and retain lookup events. Each child owns its writable attention and replay state. |
| `async_cam.py`, `async_cam_startup.py`, CAM V2 sessions | Negotiate physical windows and publish dispatch limits. Track the original consumer stream, stage and generation until return. |
| `ffn_compute_backend.py` | Keep the explicit FFN backend. When the raw and pooled MXFP4 banks cannot fit together, pack layers into host storage before uploading the bank. |
| `engram_uva.py`, `attention_model_runner_v2.py` | Roll back partial registrations, drain active users and release mappings in dependency order. |

### A request split across two stages

1. The parent prepares positions, lookup results and completion events. The
   two child token slices cover the padded extent exactly once. Overlapping
   requests may span both slices. Writable sparse-attention state stays local.
2. The runner supplies `afd_parent_rows` to both forward contexts. The
   shared-Engram V4.1 runner uses the unsplit (and, under PCP, global) padded
   batch extent. The generic private-Engram runner validates contiguous token
   slices and recovers the same extent from their coverage. On the eligible
   Flash BF16 path the gate and mHC use 128-row tiles for parent batches of
   9 through 2048 rows. A short or padded tail follows its parent. Small
   decode and larger batches retain the existing projection path.
3. The connector binds `DispatchLimits` after startup. A stage index is a
   logical identifier. A physical window is a registered buffer. The number
   of outstanding calls is bounded by `max_inflight <= window_count`.
4. PA retains one window. Its peer may collect and cache a return before
   reusing that window. Reserve the full generation span for the configured
   round size. DA can share one retired window or use independent slots.
   Restore each return on its original consumer stream. Reject a stale
   context, an occupied slot or a conflicting offer.
5. Both DP replicas in one service map the same read-only Engram tables.
   PA and DA own separate sets. The leader unlinks the shared name after
   attachment. Local registrations survive until their last consumer drains.

The optional CAM V2 `connector_extra_config.window_count` belongs to a
source. PA accepts one. DA defaults to one for whole-batch and serial
execution, or two for DBO. A shared FFN cannot supply the option. The
session reports the negotiated limits. The wire ABI is unchanged.
Logical microbatch count, physical window count and in-flight transaction
limit are separate admission quantities: generic non-V4.1 PA does not inherit
CAM V2 DA's configured window range; V4.1 mixed PA/DA uses two logical
microbatches while its PA source still owns one physical window.

### Row extents and numeric policy

Four row quantities describe different execution boundaries:

| Quantity | Meaning | Consumer |
| --- | --- | --- |
| `afd_parent_rows` | The unsplit, padded parent width. Under PCP it is the global batch width. | Gate and mHC reduction policy. It is inherited unchanged through nested Replay. |
| `afd_valid_rows` | The current stage's real token rows, excluding padding. Compact Replay replaces it with the rows retained after compaction. | Dispatch and CAM payload length. |
| Padding rows | The padded execution width minus the actual rows of that stage. They are excluded from `afd_valid_rows`. | They remain part of the parent width used by the model policy. |
| Replay rows | The retained rows after the Replay suffix selection and gather. | The nested execution and dispatch after compaction. |

The shared-Engram V4.1 runner publishes the parent width to both children.
The generic private-Engram runner recovers the same width from the complete,
contiguous coverage of native token slices and rejects an empty stage list,
gaps, overlaps or a non-unit step. It publishes only the parent extent: its
model-specific metadata owns the actual dispatch rows, so the generic layer
does not manufacture an `afd_valid_rows` value. Nested Replay inherits the
outer parent extent before applying compaction. Forking a child context never
changes its sibling or the outer context.

`supports_stable_v41_routing` describes model capability: eager execution,
no speculative decoding, TP1 and a BF16 gate. It does not inspect transport
or attention topology. `uses_stable_v41_routing` preserves the deployment
scope with existing device evidence: V4.1 attention, asynchronous DP,
attention-side gating, CAM V2, BF16 dispatch and the mixed topology (or its
default). Moving parent extents does not widen that enablement scope.

One frozen `V41NumericPolicy` is derived from each gate and shared by Gate
projection, mHC preprocessing and fused TopK. The fused router produces
both IDs and weights; the slow path stays paired for both outputs. Fixed
128-row tiling applies when child rows are in `1..2048` and the parent
extent is in `9..2048`; parent batches up to 8 or above 2048 keep the native
projection. PCP greater than one retains fused routing eligibility where the
rollout scope allows it, but disables fixed tiling.

The CPU contracts cover the 8/9, 127/128/129 and 2048/2049 boundaries,
unequal child widths, an empty tail, padded parents, nested Compact Replay,
DBO on and off across Shared Replay, and runner selection for both Shared
and Private Engram. The NPU Gate/mHC/router checks use the same policy object;
they qualify device numerics independently from these propagation contracts.

### Shared and routed expert arithmetic

The Attention rank owns the shared MLP. Its remote routed expert descriptor
carries no local weight storage, so it cannot supply the native quantization
decision by itself. At construction time, resolve the routed method from the
model quantization config using a copy of the descriptor. This keeps the
remote weight loader intact when ModelSlim installs its own loader.

For BF16 activations with W4A8MXFP routed experts, both projection scales
and no LoRA, the shared MLP uses the native fused MXFP activation path.
Other configurations retain the linear path. Shared and routed results
are added only after the routed response is ready. The selection adds no
communication round or host synchronization to a forward pass.

A 128-token replay with frozen native inputs and real projection weights
matched the native shared result elementwise in all 40 layers on 950PR.
The layer-zero shared mismatch count fell from 549,328 to zero. Combining
the corrected shared result with the previously captured routed tensor
still left 156,729 unequal elements at layer zero. Independent layer replay
does not establish agreement of live routed execution, final logits or EOS.

### Startup and shutdown failure handling

The output reader stays alive while a request drains. A failed EngineCore
shutdown still retires the reader, preserving the first exception. The
adapter retains its runtime helpers during installation because Python may
disable imports before calling the client finalizer. A stopped loop accepts
direct cancellation and a closed loop cannot schedule new callbacks.

Host staging trades peak device memory for host capacity and blocking copies.
A local file lock serializes workers that share a temporary directory. It
does not coordinate separate hosts. A pack failure before ownership transfer
leaves model parameters intact. An upload failure after transfer aborts
startup. There is no backend fallback.

```mermaid
sequenceDiagram
    participant Client as Async client
    participant A as Attention runner
    participant F as CAM peers
    participant KV as Hybrid KV worker
    participant E as Native runner and Engram
    Client->>Client: Drain responses and retire the output reader
    A->>A: Stop profiler and abort pending stages
    A->>F: Close CAM and complete peer quiet handshake
    F-->>A: Release transport owners
    A->>KV: Join receive queue and executor where present
    KV->>KV: Drop receiver reference and unregister buffers
    A->>E: Delegate native shutdown
    E->>E: Fence local reads, unregister and detach
```

This order applies to eligible eager V2 sources with CPU-offloaded Engram.
The Hybrid-specific step runs only for MooncakeHybridConnector. Ascend owns
the process-wide transfer engine. A failed drain blocks dependent cleanup.
The exception propagates. No shutdown collective assumes a
failed peer can rejoin. Remove the receiver-specific workaround when Ascend
provides the corresponding worker shutdown contract.

### Failure boundaries in Phase 2

The runner proceeds only after each prerequisite succeeds. A failed stage
abort or CAM close blocks KV and model teardown. Hybrid queue completion
and executor completion share a 60-second deadline because a final peer
notification can run after the queue counter reaches zero. A timeout in a
recognized supervised worker terminates that worker with status 70. Other
hosts receive a timeout exception. The bound applies to the Hybrid drain,
not device stream synchronization or the entire server shutdown.
Never replay partial teardown. Successful shutdown is idempotent.

Shared table rollback removes the module buffer only if it still references
the registration being retired. Initialization can fail on a peer after
local publication. A later cleanup retry must preserve a replacement table.

Even when Replay compacts 4096 rows to 128 or 256 to 4, the parent row count
still controls reduction tiling and dispatch uses the compact valid count.
A single fresh 128-token request at a window of 128 does not meet the strict
greater-than condition for this compaction.

## Related changes and overlap

- [#697](https://github.com/vllm-project/afd-plugin/pull/697) merged into
  `main`. This RFC follows its ModelState runner hook and stage isolation.
  The RFC branch still has its own V4.1 wrapper and bounded replay path.
  Consolidate the factory and state interfaces before porting across branches.
- [#748](https://github.com/vllm-project/afd-plugin/pull/748) supplied eager
  1A1F Engram microbatching and scoped client shutdown. This extends the
  parent lookup contract to shared tables and separates reader ownership
  from the DBO switch.
- [#760](https://github.com/vllm-project/afd-plugin/pull/760) supplied
  per-microbatch decode replay and graph binding checks. The eager path
  reuses the state boundaries. Existing graph guards remain in place.
- [#767](https://github.com/vllm-project/afd-plugin/pull/767) is the base
  mixed CAM V2 Persistent service. This changes source limits and return
  ownership while retaining the service, wire layout and rank protocol.
- [#775](https://github.com/vllm-project/afd-plugin/pull/775) closed without
  merging at `a9b04707`. Its changes overlap in
  mixed PA admission, shared lookup, numerical stabilization and teardown.
  The routing and tiling changes adapt `72e68792`. The cleanup order adapts
  `7838bcea`. This RFC uses a common execution path for both groups and
  keeps Persistent MegaFFN. It does not import the native-only recipe or
  Layer 0 support. Do not stack both sets of hooks if that work resumes.

## Support and evidence

| Capability | Evidence and limits |
| --- | --- |
| Eager V4.1 Flash, 2 PA + 2 DA + 4 FFN | Full 40-layer runs with TP, PP, PCP and DCP set to one. Both groups ran two stages. Raw output correctness remains open. |
| Shared CPU Engram | One set per Attention service. Combined proportional set size was about 377.67 GiB. |
| CAM V2 and Persistent MegaFFN | PA peak one outstanding window, DA peak two. Native FFN was a separate control. |
| KV handoff | All 30 primary requests per run linked to a successful DA transfer. This checks transfer completion, not byte equality. |
| Single-sided DBO, V1, private Engram and graph replay | Existing paths and admission tests only in this review. No new device qualification claimed. |
| DSpark, prefix caching, graph capture and performance | Disabled or outside these runs. No expanded support claimed. |

### Device observations before publication cleanup

Each run used the same 30 primary inputs and requested lengths. One short
request has no copy target. The other 29 compare the first 16 generated
token IDs with the frozen record. Extra retries and probes are excluded.

| Run | Change | Target length | Exact prefix | First-token EOS | DA heap diagnostics |
| --- | --- | ---: | ---: | ---: | ---: |
| r03 | Refactored Persistent, both groups DBO | 23/30 | 22/29 | 7 | 2 |
| r04 | DBO off, single DA window | 28/30 | 27/29 | 2 | 2 |
| r05 | Both groups DBO, routing and tiling change | 24/30 | 24/29 | 5 | 2 |
| r06 | r05 plus ordered shutdown | 25/30 | 24/29 | 5 | 0 |
| r07 | r06 with native FFN | 22/30 | 21/29 | 8 | 0 |

r03 and r04 both include the refactor. The request order and diagnostic
settings also differed. This is not a pre-refactor regression comparison.
r05 had one further EOS at token 20 after a correct prefix. In r06 the five
first-token failures were the same 128-token prompt in different groups.
For that prompt EOS outranked the expected token by 0.25 log-probability
units with both backends. A second prompt changed winner across backends.
Only API log probabilities were available. No absolute logits were captured.

In r07 the two failing prompts produced EOS across all four DP routes and
on direct DA requests. A separate chat-template probe changed the input
length to 132 and returned the record label followed by 14 matching tokens
in four cases. It cannot replace the raw tests. The per-request cap of 4096
in the other recipe exceeds the PA step budget of 2048 used here. No EOS
override was used for the measured completions.

In r06 the host trace paired 3,440 PA and 29,080 DA dispatches with returns,
including startup and probes. No recorded generation gap or outstanding
entry remained. Host thread overlap does not establish device overlap.
Each of r06 and r07 had one controlled shutdown with eight CAM owners
released, two receiver drains, four KV unregistrations and 16 mapping
detaches. Neither showed heap corruption or leftover workers. Crash
recovery and repeated shutdown stress remain unverified.

## Review questions

- Should the generic runner hook and the local replay state move to a common
  implementation with #697 before either branch takes further changes?
- Which shared Engram and shutdown hooks should be owned by #775?
- Should host staging ship separately given its host memory requirement?
- What same-input reference should gate release while raw EOS remains open?

## Native Execution Configuration Precedence

AFD exposes no separate `execution_plan` config field and removes the legacy
`AFD_V41_DBO_GRAPH`, `AFD_V41_DECODE_GRAPH`, and `P2_V41_DBO` environment
variables. The internal `ExecutionPlan` is resolved solely from native vLLM
flags:

| Native flags | `BatchPartition` | `SchedulingPolicy` | `num_ubatches` |
| --- | --- | --- | --- |
| Default (`--no-enable-dbo`, `ubatch_size=0/1`) | `WHOLE_BATCH` | `SERIAL` | `1` |
| `--no-enable-dbo --ubatch-size 2` | `MICROBATCH` | `SERIAL` | `2` |
| `--enable-dbo` | `MICROBATCH` | `DBO` | `2` |

- `enforce_eager=True` always selects the `EAGER` backend.
- Supported V4.1 roles on this PR are eager `PA` and `DA` with `TP=1, PP=1,
  DCP=1, PCP=1`; serial microbatch currently requires shared Engram (private
  Engram + serial microbatch is rejected).
- DA window count defaults from `connector_extra_config.window_count` (`1` for
  whole-batch/serial single-window reuse, `2` for dual-window DBO).
- Non-V4.1 generic `ubatch_size > 1` mappings (such as CAM V2 DA 3-window)
  remain allowed outside `v41_ubatch_error()`.

---
title: Attention runtime
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths:
  - "afd_plugin/v1/worker/attention_metadata.py"
  - "afd_plugin/v1/worker/attention_model_runner_v2.py"
  - "afd_plugin/v1/worker/attention_worker.py"
  - "afd_plugin/v1/worker/npu/attention_model_runner_v2.py"
  - "afd_plugin/v1/worker/npu/ordered_submit.py"
  - "afd_plugin/v1/worker/npu/attention_worker.py"
  - "afd_plugin/v1/worker/npu/dspark_speculator.py"
  - "afd_plugin/v1/worker/npu/attention_metadata.py"
related_code_paths:
  - "afd_plugin/connectors/**"
  - "afd_plugin/model_executor/**"
  - "afd_plugin/v1/worker/npu/{ubatch_runner,mla_graph}.py"
depends_on:
  - "plugin_boundary.md"
  - "connector_contracts.md"
  - "model_integration.md"
  - "execution_platforms.md"
  - "compatibility_and_patches.md"
validation_paths:
  - "tests/unit/v1/worker/npu/test_dspark_speculator.py"
  - "tests/unit/v1/worker/test_attention_model_runner.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
  - "tests/unit/v1/worker/test_npu_model_runner_v2.py"
  - "tests/unit/v1/worker/npu/test_ordered_submit.py"
  - "tests/unit/v1/worker/npu/test_ubatch_runner.py"
  - "tests/unit/v1/worker/npu/test_attention_model_runner_v2.py"
  - "tests/unit/v1/worker/npu/test_attention_metadata.py"
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py"
  - "tests/npu/test_mrv2_dbo.py"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/deepseek_v4_flash/test_gpu.py"
  - "tests/e2e/accuracy/**"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
upstream_refs:
  - "GPU: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM vllm.v1.worker.gpu_worker.Worker"
  - "vLLM vllm.v1.worker.gpu.model_runner.GPUModelRunner"
  - "vLLM-Ascend vllm_ascend.worker.worker.NPUWorker (tested environment evidence only)"
  - "vLLM-Ascend vllm_ascend.worker.v2.model_runner.NPUModelRunner at 7dcdb690"
verified_platform_refs:
  - "CUDA paths marked gpu in tests/e2e"
  - "CUDA ModelRunnerV2 DP2/TP2 eager and graph scenarios in tests/e2e"
  - "Ascend E2E environment recorded in the installation and NPU guides"
related_issues:
  - "#86"
  - "#88"
  - "#105"
  - "#129"
last_reviewed: 2026-11-09
---

# Attention runtime

## Purpose and boundary

This document is the primary design for Attention-side request and lifecycle
orchestration. Attention owns the external API request, vLLM scheduler
execution, KV cache, sampling/output path, AFD metadata installation, and the
handoff to FFN. Backend graph, stream, profiler, native-op, and build
mechanisms belong to [execution platforms](execution_platforms.md). Connector
wire semantics and process-group ownership belong to
[connector contracts](connector_contracts.md).

## Ownership and dependency direction

Attention consumes plugin configuration, connector transport, model-side AFD
execution, platform mechanisms, and upstream compatibility. Connector and
model modules must not depend on the Attention worker implementation.

## Runtime selection

AFD does not add an AFD-specific CLI flag. Configuration is read from vLLM
`additional_config["afd"]`, and config normalization selects the role-specific
worker for the active platform when `worker_cls="auto"`.

| Platform | Worker | Model runner | Current connectors |
| --- | --- | --- | --- |
| CUDA | `afd_plugin.v1.worker.AFDAttentionWorker` | `AFDAttentionModelRunnerV2` (native V2 only) | `P2pNcclAFDConnector`, `DeepEPM2NAFDConnector` |
| NPU | `afd_plugin.v1.worker.npu.AFDNPUAttentionWorker` | `AFDNPUAttentionModelRunnerV2` (native V2 only) | `CAMP2pAFDConnector`, `CAMAsyncAFDConnector`, `CAMAsyncMegaAFDConnector` |

Common `--additional-config` fields, launch examples, and connector options
live in the [configuration reference](../../configuration.md) and the
[NCCL P2P](../../gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md),
[DeepEP M2N](../../gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md),
[CAM P2P](../../npu/CAM_P2P_CONNECTOR_USER_GUIDE.md),
[CAM async](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md), and
[CAM async Mega (A5)](../../npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md) guides.
Requests are sent only to the Attention API process.

## Initialization and ownership

The common Attention initialization sequence is:

```text
vLLM worker construction
  -> validate AFD config, role, connector, and selected worker class
  -> require and validate native ModelRunnerV2 on CUDA or Ascend
  -> initialize the matching upstream device worker
  -> construct the AFD Attention model runner
  -> derive the role-local AFD rank from DP/TP ranks when needed
  -> create the configured connector (no communication resources yet)
  -> load the role-aware model
  -> initialize the connector (collective rendezvous with FFN ranks)
```

The connector rendezvous is deferred to the end of Attention `load_model()`,
after backend-specific model setup, so Attention and FFN weight loading
overlap across roles. FFN initializes its connector later from
`initialize_from_config()`; the cross-role rendezvous completes before
Attention memory profiling or the first model forward.

The worker retains upstream ownership of device/distributed initialization,
model loading entry points, KV-cache allocation, memory profiling, request
execution, sleep/wake, and normal output handling. The model runner owns its
connector, AFD profiler, pending request metadata, and graph/ubatch
coordination state. It closes the connector and profiler during shutdown.

CUDA overrides the native `Worker._make_model_runner()` factory to construct
`AFDAttentionModelRunnerV2` and requires the upstream `use_v2_model_runner`
setting; there is no GPU V1 fallback. NPU applies the
AFD-scoped vLLM-Ascend patches. Its Worker normalizes DBO/backend, admits
common and additional feature constraints, and selects target/draft model
configuration before device allocation. It checks device capabilities before
workspace and Runner construction. The Runner consumes that admission instead
of repeating it. Exact inheritance and device mechanisms are specified in
[execution platforms](execution_platforms.md).

## ModelRunnerV2 boundary

ModelRunnerV2 is an upstream runtime selection, not an AFD configuration key.
On Attention, the V2 runners are thin subclasses of the native CUDA or Ascend
runner: native V2 retains request state, input preparation, Attention/KV
execution, sampling, and output ownership. `AFDMetadataProviderMixin` adds the
connector-facing sidecar, DP control payload, transaction IDs, and capture
metadata without porting V1 execution methods.

On Ascend, native V2 KV maintenance may create a context with neither
Attention metadata nor a batch descriptor. With KV transfer configured, the
AFD metadata installer leaves this control-only context unchanged and publishes
no A/F transaction. Real compute, dummy and ubatch contexts retain their native
descriptor and metadata requirements. The CPU regression lives in
[`test_npu_model_runner_v2.py`](../../../tests/unit/v1/worker/test_npu_model_runner_v2.py).

Both platforms require V2 on Attention while FFN remains connector-driven.
Deployment admission rules (parallelism, gate placement, DBO, graph modes, and
excluded features) are owned by
[plugin boundary](plugin_boundary.md#validation-and-worker-selection); tested
configurations and known limitations live in the
[runtime matrix](../../support.md#tested-runtime-matrix). For Ascend V2 Async
CAM deployment settings, see the
[CAM async guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#modelrunnerv2-deployment).

## Request and forward flow

```text
OpenAI request
  -> vLLM scheduler and Attention worker
  -> AFD Attention model runner builds native attention inputs/metadata
  -> install plugin-owned AFD metadata in ForwardContext
  -> optionally send an AFD control payload to FFN
  -> role-aware model executes one Attention layer
  -> model sends Attention output through the connector
  -> FFN computes and returns its output
  -> model continues with the returned hidden states
  -> native vLLM sampling and output path
```

```mermaid
sequenceDiagram
    participant Client
    participant Scheduler as vLLM scheduler
    participant Attention as Attention worker/runner
    participant Model as Role-aware model
    participant ControlPlane as Optional AFDControlPlane
    participant Connector
    participant FFN as FFN daemon/runner

    Client->>Scheduler: API request
    Scheduler->>Attention: Scheduled batch
    Attention->>Attention: Build native and AFD metadata
    opt connector.control_plane is not None
        Attention->>ControlPlane: AFDControlPayload
        ControlPlane->>FFN: Stage shapes and graph flags
    end
    Attention->>Model: Forward with afd_metadata
    loop Each split layer and stage
        Model->>Connector: Attention output and transfer metadata
        Connector->>FFN: FFN work
        FFN->>FFN: Role-aware FFN compute
        FFN->>Connector: FFN result
        Connector-->>Model: Matching hidden states
    end
    Model-->>Attention: Final hidden states
    Attention-->>Scheduler: Sampling/output data
    Scheduler-->>Client: Response
```

Attention remains request-driven even when the selected connector makes FFN
connector-driven. Idle DP ranks use the upstream dummy-batch path; the CUDA
runner installs AFD metadata lazily for that path because native dummy
execution bypasses `_model_forward()`.

## Forward-context metadata

The canonical metadata location on both CUDA and Ascend is:

```python
forward_context.additional_kwargs["afd_metadata"]
```

The installed object is `AFDForwardContextMetadata`. For the current model
path it carries stage token/request starts, padded and unpadded token lengths,
stage count/index, a transaction id, and the connector reference consumed by
plugin-owned model code. These fields describe the current implementation;
the open metadata issues prevent the object shape and live connector reference
from becoming a long-term API.

The runner temporarily installs a provider at the native `ForwardContext`
creation seam and attaches the sidecar to the upstream context. The shared
metadata mixin supplies the single-stage and graph-control behavior. Its
`install_mrv2_ubatch_metadata()` method attaches isolated AFD sidecars directly
to the prepared native microbatch contexts.

Ascend V2 Async CAM uses `NPUUBatchRunner` to adapt native DBO child inputs to
Ascend attention builders. Native slicing, execution threads and output merge
are reused at DP1 and DP > 1. Each child context carries its real token count
separately from TP/SP padding and starts with `dp_metadata=None`.

When vLLM does not produce `DPMetadata` for DP size 1, the shared provider
creates `AFDDPMetadata` from the pending stage token count. DP greater than 1
requires native DP metadata for synchronous control-plane connectors. Async
CAM children skip model-side DP coordination; FFN consumes connector work items.

### V4.1 disaggregated decode on Ascend A5

Set `AFD_V41_PD_GRAPH=1` on DA to enable stage-local prefix graphs with
CAM v2, shared Engram and persistent MegaFFN. This path requires MRV2 DBO,
PCP size one and inline attention. Keep LoRA, sequence parallel MoE
and bounded SWA replay disabled. PA keeps its normal execution path.
DSpark target replay requires the CAM V2 shared CPU Engram support in
[#792](https://github.com/vllm-project/afd-plugin/pull/792). Without that
runtime admission, speculative batches keep their existing path.
With eager DSpark, only the shared CPU Engram DA target uses these graphs.
The draft runs eagerly after the target returns all verification rows,
including auxiliary hidden states. Serial microbatching and other speculative
layouts keep their existing execution paths. Base connector and model
admission checks still apply.
Set `AFD_V41_GRAPH_CAPTURE_SHARED_EXPERTS=1` to include shared expert work
in a separate graph. The CAM send and receive remain outside capture.

For ordered submission, install the `ordered-submit` extra and set
`AFD_V41_P27_ORDERED_SUBMIT=1` on DA. Both child stages must have live
decode metadata and independent CAM windows. Otherwise the runner uses
its existing stage threads. The optional `AFD_V41_P27_PAIR_DISPATCH=1`
submits both sends before either shared expert computation. An exception
after submission aborts the pair without retrying any CAM operation.

For an experimental alternative on the same DA configuration, set
`AFD_V41_PD_SINGLE_SUBMIT=1` alongside ordered submission. An eligible
unpadded decode step with 2–8 one-token requests creates one complete
stage before metadata construction. It uses window zero and a single
forward context. Paired dispatch is inactive on those steps. Ineligible
steps retain the existing partition. Keep this feature disabled by
default pending output reproducibility checks on the target model.

Full-width DSpark verification can also use one stage for 1–8 requests.
With four draft tokens, a three-request step reads three block tables and
15 slots, positions and Engram rows. With single submission disabled,
two or more complete queries can use paired graphs split at a request
boundary. Cache keys include the request count, query offsets, row count,
view offsets and source bindings. Mixed widths, shortened queries, padding
and prefill stay on the original runner. Set `AFD_V41_DBO_GRAPH_TRACE=1`
to log cumulative metadata cache hits and prefix layer replays every
128 eligible stage calls. Initial captures are excluded from hit counts.

For a separate experiment, set `AFD_V41_SINGLE_EARLY_CR=1` together with
single submission. Only an unpadded stage-zero DA target with one live
window and a separate CAM stream can enqueue CombineRecv immediately after
DispatchSend. The caller still consumes the result after shared expert
work, at the original stream fence. A failed receive poisons the step.
Leave this option disabled until output parity and overlap are verified.

With `AFD_V41_PD_REUSE_MIX=1`, a stage can use the preceding layer's
captured HC mix output as its next read-only input. The handoff is valid
for one adjacent layer in the same step. If the source tensor or storage
changes, the consumer falls back before issuing any work for that layer.

Reserve headroom for the private graph allocations across decode shapes.
KV cache profiling occurs before those graphs are captured. If Ascend
reports `rtReserveMemAddress` from `ExpandableSegment` during capture,
check the DA allocator setting separately from physical memory usage.
Set `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` in the DA launcher
before starting the workers to avoid expandable segment reservations.

## Control-plane coordination

When `connector.control_plane` is not `None`, the runner sends an
`AFDControlPayload` through that `AFDControlPlane` before model/data-plane
transfer. The payload contains a stage-indexed DP metadata map plus
`is_warmup`, `is_graph_capturing`, `is_graph_replaying`, and `is_profile` flags.

- A non-ubatched request sends stage `0` and uses native or fallback DP
  metadata.
- Native ubatching sends one DP metadata item per stage.
- A padded full-graph request sends metadata for the padded capture token
  count.
- An NPU V2 profile forward marks `is_profile` so FFN recreates the matching
  Ascend profile context and balanced dummy-MoE state.
- The control plane updates its owning connector's local state before sending
  the payload.

`P2pNcclAFDConnector`, `DeepEPM2NAFDConnector`, and `CAMP2pAFDConnector`
install `P2pNcclAFDControlPlane`, `DeepEPM2NAFDControlPlane`, and
`CAMP2pAFDControlPlane`, respectively.
`CAMAsyncAFDConnector.control_plane` and
`CAMAsyncMegaAFDConnector.control_plane` remain `None`, so the Attention runner
skips DP metadata coordination; CAM dispatch payloads carry the routing and
token metadata required to drive FFN work.

## Model handoff paths

### Control-plane-driven path

The standard model path iterates layers and stages. After Attention compute,
the plugin-owned model creates transfer metadata, sends hidden states, and
receives FFN output before continuing. Role-aware construction loads the
Attention modules and the shared components required by the vLLM lifecycle,
without loading FFN expert/MLP components on this role.

### CAM asynchronous path

The documented `CAMAsyncAFDConnector` configuration uses
`compute_gate_on_attention=true`. Attention computes MoE routing data and sends
hidden states together with `topk_weights`, `topk_ids`, and optional
`router_logits`. Native DBO receive hooks reclaim CAM's single window before a
peer dispatch and let the resumed owner consume its result. Dense layers remain local to the
Attention model path.

Enable vLLM native DBO with `--enable-dbo` on Attention. It:

- requires `compute_gate_on_attention=true`;
- uses exactly two native microbatches, including Attention DP1;
- keeps real token ranges separate from child-local TP/SP padding;
- runs ordinary model forwards, including dense layers, on native children;
- coordinates CAM send/receive through native peer receive hooks;
- merges child outputs through the existing DBO runner;
- does not synchronize stage eligibility across asynchronous DP replicas;
- does not support prefill or decode context parallel metadata.

Native DBO owns request/token boundaries. Enable DBO on Attention only; Async FFN rejects native DBO flags and
continues its receive loop.
`connectors/npu/async_cam_runtime/async_cam_layout.py` owns CAM layout conversion;
`async_cam_dbo.py` owns the single-window receive hook, shared by the model adapters. FlashComm1/SP is Attention-local and
FFN topology validation is independent. See the CAM async user guide for the
supported topology and environment matrix.

CAM async runs eager Attention (required for DBO) or the DeepSeek-V4 target
native decode graph without DBO; FFN can use eager or FULL execution.
Feature limits are recorded in the
[platform matrix](../../support.md#tested-runtime-matrix).

## Ubatching and graph orchestration

CUDA V2 accepts exactly two native microbatches with Attention DP1 or DP > 1.
The CUDA-only [V4 compatibility patch](../../../afd_plugin/compat/patches/gpu_deepseek_v4_dbo.py)
owns aligned, persistent stage inputs, Indexer SM planning and pre-profile
FlashMLA workspace reservation. The runner retains input buffers until native
shutdown; Ascend and other models keep native preparation and profiling.

Ascend V2 supports exactly two native microbatches: synchronous CAMP2P
requires Attention DP > 1 and supports graph DBO, while Async CAM uses eager
Attention for DBO and also supports Attention DP1. Its separate target
DSV4 decode graph profile excludes DBO. Plain MLA graph DBO requires
`FULL_DECODE_ONLY`.

For full-graph capture, the V2 runner wraps native input preparation and
stages descriptor-matched AFD metadata. Connectors with a control plane also
publish one warmup and one capture payload per descriptor; Async CAM does not.
CUDA two-stage preparation installs separate AFD
metadata on both native stage contexts and sends their complete layout before
eager execution or FULL replay. Single-stage FULL replay publishes its padded
control shape through an execute-scoped manager hook; two-stage replay reuses
the control already sent during preparation. All temporary hooks and pending
metadata state are restored in `finally`.

## Failure and cleanup behavior

Initialization fails early for a missing or role-mismatched AFD config, an
unsupported connector/feature combination, an implicit or incorrect worker
class, invalid V2 topology, invalid native ubatch count, or unsupported graph
mode.
Missing DP metadata for DP greater than 1 and missing pending metadata for a
fallback are runtime errors rather than silently guessed shapes.

Connector initialization failures remain visible from the end of model
loading, before memory profiling. Shutdown stops the platform profiler and
closes connector-owned resources; closing an uninitialized connector is safe
and leaves it closeable after partial startup failures. The Ascend runner also
delegates to upstream shutdown.

## Candidate invariants

The following RFC candidate remains non-normative while this document is
draft:

- `ROLE-INV-001` (Attention part): Attention owns external requests,
  scheduler execution, and KV cache.

The canonical metadata location is tracked by `MODEL-INV-001` in
[model integration](model_integration.md); the long-term metadata payload shape
is not fixed here.

## Upstream relationship and validation requirements

Changes must be compared with the pinned vLLM worker and model-runner symbols.
Ascend claims must cite the tested environment and existing NPU
evidence. Run the role-specific unit tests plus the affected serving, model,
and accuracy E2E paths. Control-plane, graph, DBO, or async-CAM changes require
the matching platform and connector tests as well.

## Limitations and open issues

Platform/connector limits and hardware evidence are centralized in
[support matrix](../../support.md#tested-runtime-matrix).

This document does not decide the runtime refactor, connector metadata
ownership, or transfer metadata/state shape. See
[#86](https://github.com/vllm-project/afd-plugin/issues/86),
[#88](https://github.com/vllm-project/afd-plugin/issues/88), and
[#105](https://github.com/vllm-project/afd-plugin/issues/105).

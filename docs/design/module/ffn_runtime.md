---
title: FFN runtime
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths:
  - "afd_plugin/ffn_faas/**"
  - "afd_plugin/v1/worker/ffn_metadata.py"
  - "afd_plugin/v1/worker/ffn_model_runner.py"
  - "afd_plugin/v1/worker/ffn_routed_experts_model_runner.py"
  - "afd_plugin/v1/worker/ffn_worker.py"
  - "afd_plugin/v1/worker/npu/ffn_model_runner.py"
  - "afd_plugin/v1/worker/npu/async_ffn_model_runner.py"
  - "afd_plugin/v1/worker/npu/ffn_worker.py"
related_code_paths:
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_layered.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_mega.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py"
  - "afd_plugin/connectors/**"
  - "afd_plugin/model_executor/**"
  - "afd_plugin/compat/patches/engine_core.py"
depends_on:
  - "plugin_boundary.md"
  - "connector_contracts.md"
  - "model_integration.md"
  - "execution_platforms.md"
  - "compatibility_and_patches.md"
validation_paths:
  - "tests/unit/ffn_faas/test_*.py"
  - "tests/gpu/test_ffn_faas_gpu.py"
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py"
  - "tests/unit/v1/worker/test_async_ffn_runtime.py"
  - "tests/unit/v1/worker/test_async_ffn_graph.py"
  - "tests/npu/test_afd_async_layered_w8a8.py"
  - "tests/unit/v1/worker/test_ffn_metadata.py"
  - "tests/unit/v1/worker/test_ffn_model_runner.py"
  - "tests/unit/v1/worker/test_ffn_routed_experts_model_runner.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
  - "tests/unit/v1/worker/test_async_ffn_runtime.py"
  - "tests/unit/connectors/npu/test_async_cam_startup_wiring.py"
  - "tests/unit/connectors/npu/test_async_cam_startup.py"
  - "tests/unit/connectors/test_base.py"
  - "tests/unit/connectors/npu/test_async_cam_session.py"
  - "tests/unit/connectors/npu/test_async_cam.py"
  - "tests/npu/async_cam_runtime.py"
  - "tests/npu/standalone_cam_attention.py"
  - "tests/e2e/models/deepseek_v4_flash/ffn_graph.py"
  - "tests/unit/compat/patches/test_engine_core.py"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
upstream_refs:
  - "GPU: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM vllm.v1.worker.gpu_worker.Worker"
  - "vLLM vllm.v1.worker.gpu.model_runner.GPUModelRunner construction seam"
  - "vLLM vllm.v1.engine.core.EngineCore"
  - "vLLM-Ascend vllm_ascend.worker.worker.NPUWorker (tested environment evidence only)"
  - "vLLM-Ascend vllm_ascend.worker.model_runner_v1.NPUModelRunner (tested environment evidence only)"
verified_platform_refs:
  - "CUDA paths marked gpu in tests/e2e"
  - "Ascend E2E environment recorded in the installation and NPU guides"
related_issues:
  - "#86"
  - "#88"
  - "#105"
  - "#107"
  - "#129"
last_reviewed: 2026-11-09
---

# FFN runtime

## Purpose and boundary

This document is the primary design for connector-driven FFN lifecycle
orchestration: daemon startup, empty KV-cache behavior, scheduler rejection,
compute handoff, error propagation, and shutdown. Transport semantics belong
to [connector contracts](connector_contracts.md); CUDA/Ascend graph, stream,
profiler, native-op, and build mechanisms belong to
[execution platforms](execution_platforms.md).

## Ownership and dependency direction

FFN consumes plugin configuration, connector transport, model-side compute,
platform mechanisms, and EngineCore compatibility. No shared module may depend
on the FFN worker or runner implementation.

Async CAM's connector owns HCCL, payload validation and initialization/cleanup
coordination. It selects a Push or Pull session at construction. Both inherit
the concrete `FFNExecutionSession` lifecycle defaults from `connectors/base.py`. Push owns
per-stage routing queues; Pull owns its single window, publish/combine, device
status and quiet/drain/stopped lifecycle. Pull takes Startup, topology and the
dimensions/capacity used for initialization and bounded drain; it does not
retain the connector. The FFN runner continues to own eager/FULL execution,
graph references and completion; the worker still owns the receiver thread.
The current Mega executor reads the same live window through the connector's
read-only `comm_args` property.

Async CAM-specific layered and Mega executors live alongside startup and
Push/Pull sessions in `connectors/npu/async_cam_runtime/`. Model adapters
provide layer weights; the runner drives these executors and owns graph state.

## Runtime selection

The traditional FFN is launched as a `vllm serve` process, and AFD config normalization selects
its role-specific worker when `worker_cls="auto"`. It does not serve requests.
Attention and FFN may be started in either order. Send API traffic only to
Attention.

DeepSeek-V4 Flash per-channel W4A8 also has a standalone F entry point,
`python -m afd_plugin.ffn_faas serve`, implementing independent-service
ownership under [RFC #391](https://github.com/vllm-project/afd-plugin/issues/391).
It composes `CAMAsyncAFDConnector` and `AsyncNPUFFNModelRunner` without creating
a vLLM Worker, upstream ModelRunner, EngineCore, scheduler or KV cache.
Attention retains its existing model, connector and DBO path. Configuration,
parameter loading and quantization remain vLLM/vLLM-Ascend dependencies.

The standalone Ascend CLI reuses vLLM engine argument definitions, parsing and
configuration construction. Existing AFD options remain in `additional_config`;
only host management and shutdown options are standalone-specific. The host
entry delegates parser creation to its selected platform, so CPU-only service
and host-loop imports remain independent of vLLM.

The CPU-only host `FFNModelRunner` accepts an `FFNBackend` factory, retains
the backend before preparation, and owns the receiving thread and failure
boundary. `FFNService` manages host status and stop requests. Platform options
and CAM runtime composition live under `ffn_faas/platforms/npu/`.

- `AscendFFNEnvironment` owns device initialization, F-only compute/EP groups
  and native post-warmup CPU affinity. These groups coexist with the separate
  A/F CAM group throughout execution.
- `CAMRoutedModel` manages parameter loading, local placement checks, storage
  accounting and cached-view lifetime. Startup selects a `RoutedModelAdapter`
  to provide checkpoint metadata and native owner construction. The backend
  uses the common resource without model-specific branching.
- Model-specific code follows `ffn_faas/platforms/ffn_model/<model>/<backend>/`.
  Under `deepseek_v4/npu/`, `v4_model.py` contains V4 checkpoint metadata and
  `V4ModelAdapter`. `v4_weights.py` contains the lazily imported native parameter
  owner. Native routed modules, expert-map managers and quantizers remain
  resident. The loader adapter delegates to the native V4 loader. Dependency
  upgrades must preserve its documented receiver and factory contracts.
- Platform settings enforce static CAM placement and reject EPLB, elastic EP
  and redundant experts. Retaining native expert state does not enable these
  algorithms.

`FFNBackend` is a runtime lifecycle interface. Its `execute_step()` delegates
communication, computation and Graph execution to the Async CAM
runtime. A shared cross-platform, cross-connector Step Loop and a pure
`compute(item)` backend are not implemented. The runtime consumes the existing
`QuantizedExpertWeights` contract with W4A8 weights, without per-step model selection;
there is no
separate V4 execution runtime.

`attach_model` lends independently loaded parameters to the runtime. After
receiver exit and device completion, shutdown releases CAM/Graph resources,
then native compute groups, and finally the routed owner. Failed or pending
native work retains all owners until whole-pair process isolation. A host
`/stop` request cannot cancel an outstanding CAM DR.
See the [standalone service guide](../../npu/STANDALONE_FFN_SERVICE.md) for
supported configuration, launch and shutdown behavior.

CUDA routed-experts models over `DeepEPM2NAFDConnector` have a GPU standalone
F, `--backend gpu-deepep-m2n`, under `ffn_faas/platforms/gpu/`:

- `GPUDeepEPM2NAdapter` reuses the shared native engine CLI and F-only
  launcher checks of `ffn_faas/platforms/launch.py`; with `GPUFFNConfig` it
  checks on the CPU, before any device work, the M2N connector, TP 1 with EP,
  the FULL_DECODE_ONLY or eager mode, the BF16 payload and lane parity with
  `--enable-dbo`. The adapter resolves the model path but does not parse or
  name a model family.
- `GPUFFNEnvironment` selects the GPU, preflights afdEP and DeepGEMM, builds
  the F-only `VllmConfig` with `EngineArgs.from_cli_args` (`external_launcher`,
  DP = F ranks, TP 1, EP), selects
  the FFN-only routed-experts architecture, pins vLLM's MoE backend to Triton
  before any FusedMoE is built, and creates the F-only world through vLLM's
  `init_worker_distributed_environment`.
- The AFD model registry selects the FFN model, as on the Worker path: the
  FFN-only shell when the architecture has one, otherwise its role-aware AFD
  model. `AFDQwen3MoeRoutedExperts` keeps only `model.layers.<i>.mlp`
  (native `Qwen3MoeSparseMoeBlock`) and loads through vLLM's
  `DefaultModelLoader`, so the EP weight filter, FusedMoE expert loading and
  strict loaded-weights check run unchanged; the embedding, final norm and LM
  head are not allocated. Qwen3.5/3.6 has no shell, so F loads
  `AFDQwen3_5MoeForConditionalGeneration`, whose FFN role builds each layer's
  native MoE block and no embedding, norms or LM head.
- `DeepEPM2NFFNBackend` constructs `GPUFFNRoutedExpertsModelRunner`, loads the
  model through that runner, starts the connector, and delegates each step to
  `execute_connector_driven_step()`, the method the Worker loop also calls.
  CUDA graphs are captured lazily from Attention's payloads, as on the Worker
  path, so `/ready` means paired and receiving.

`FFNBackend.execute_step()` returns `False` only when `cancel_receive()` ended
an idle receive; the host calls `cancel_receive()` after a stop request and
before joining the receiver. The GPU backend closes the M2N control plane
(aborting its own NCCL group); the NPU backend's `cancel_receive()` is a no-op.
Releasing DeepEP lanes is a barrier over every M2N rank, so a stopped GPU F
completes its release when Attention shuts down too. See the
[GPU standalone service guide](../../gpu/STANDALONE_FFN_SERVICE.md).

| Platform | Worker | Model runner | Current connectors |
| --- | --- | --- | --- |
| CUDA | `afd_plugin.v1.worker.AFDFFNWorker` | `GPUFFNModelRunner` | `P2pNcclAFDConnector` |
| CUDA | `afd_plugin.v1.worker.AFDFFNWorker` | `GPUFFNRoutedExpertsModelRunner` | `DeepEPM2NAFDConnector` (any `AFDRoutedExpertsConnector`) |
| CUDA standalone (`ffn_faas`, no Worker) | `DeepEPM2NFFNBackend` | `GPUFFNRoutedExpertsModelRunner` | `DeepEPM2NAFDConnector` |
| NPU standalone (`ffn_faas`, no Worker) | `CAMFFNBackend` | `AsyncNPUFFNModelRunner` | `CAMAsyncAFDConnector` |
| NPU | `afd_plugin.v1.worker.npu.AFDNPUFFNWorker` | `AFDNPUFFNModelRunner` (sync) or `AsyncNPUFFNModelRunner` | `CAMP2pAFDConnector`, `CAMAsyncAFDConnector` |

GPU and NPU FFN runners are independent, connector-driven owners. The CUDA
FFN worker selects `GPUFFNRoutedExpertsModelRunner` when the connector class
is an `AFDRoutedExpertsConnector`, and pins vLLM's MoE backend (`auto` becomes
`triton`; other backends are rejected) before the model is built. Ascend
selects the synchronous or Async runner in the FFN worker from the connector, with no MRV1
inheritance or fallback. Native model loading owns weight materialization and
quantization postprocessing. The runner explicitly initializes Ascend MC2
capacity/masks before construction, accounts for loaded memory, executes FFN
work, and owns its graphs, profiler and cleanup. Request/KV/sampling state
remains on Attention. Shared semantics live in configuration, metadata,
validation and small helpers.

CUDA launch shape:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/model \
  --additional-config '{"afd":{"role":"ffn","connector":"P2pNcclAFDConnector","host":"127.0.0.1","port":1239,"num_attention_ranks":1,"num_ffn_ranks":1}}'
```

Ascend launch shape:

```bash
VLLM_PLUGINS=ascend,afd VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /path/to/model \
  --additional-config '{"afd":{"role":"ffn","connector":"CAMP2pAFDConnector","host":"127.0.0.1","port":1239,"num_attention_ranks":1,"num_ffn_ranks":1}}'
```

## Initialization and empty KV cache

The common FFN initialization sequence is:

```text
vLLM worker construction
  -> validate AFD config, role, connector, and selected worker class
  -> validate the paired native V2 deployment contract
  -> initialize the matching upstream device worker
  -> construct the AFD FFN model runner
  -> derive the role-local AFD rank from DP/TP ranks when needed
  -> load the role-aware FFN model
  -> initialize an empty KV-cache surface
  -> initialize the connector
  -> start the background FFN loop
```

FFN does not own request KV blocks. Both workers return an empty KV-cache spec,
and both runners no-op KV-cache initialization. `compile_or_warm_up_model()`
returns `0.0`; warmup and graph capture, when supported, are driven later by
connector metadata. Because the FFN EngineCore skips that upstream warmup path,
the NPU worker performs vLLM-Ascend's CPU-binding step once immediately before
starting its connector daemon when `enable_cpu_binding` is enabled. The
EngineCore compatibility patch keeps FFN daemon mode out of upstream
scheduler/KV-cache startup assumptions and selects the daemon busy loop. See
[compatibility and patches](compatibility_and_patches.md).

The worker owns the daemon thread, shutdown event, and captured loop error.
The model runner owns the model, connector, profiler, and graph cache. The
connector owns transport/process-group resources.

## ModelRunnerV2 pairing

CUDA and Ascend require ModelRunnerV2 on both roles. FFN remains connector-driven and
does not adopt native V2 request state or scheduler-driven execution:

- CUDA overrides `Worker._make_model_runner()` to construct
  `GPUFFNRoutedExpertsModelRunner` for routed-experts connectors, otherwise
  `GPUFFNModelRunner`.
- Ascend constructs `AFDNPUFFNModelRunner` for CAMP2P or
  `AsyncNPUFFNModelRunner` for Async CAM. Both use the native MRV2
  forward-context shape and install Ascend state in `additional_kwargs`.
- Both roles admit V2 topology and features in their Workers before device
  initialization. Runner constructors consume that admission without repeating it;
  communication resources are initialized after model loading.

The V2 pair requires PP/PCP/DCP size 1, configured role ranks equal to DP x TP,
static EP, and a registered AFD model. CUDA uses `P2pNcclAFDConnector` with
model-specific gate placement and supports two native microbatches with
Attention DP1 or DP > 1. See the
[runtime matrix](../../support.md#tested-runtime-matrix) for tested
configurations and known DeepSeek-V2-Lite DBO shutdown failures.
CUDA `DeepEPM2NAFDConnector` requires Attention-side gating, FFN TP 1, and
the same DBO setting on both roles; see the
[DeepEP M2N guide](../../gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md).
Ascend supports synchronous CAMP2P with FFN-side gating, or eager Async CAM
with Attention-side gating. CAMP2P supports eager and graph DBO with
Attention DP > 1 and matching two-stage FFN control metadata. Async CAM
supports eager Attention DBO at DP1 or DP > 1, and rejects native DBO flags on
FFN. Async FFN FULL accepts eager Attention DBO and continues to receive work
items independently of Attention's threads. These limits
describe the pair even though only Attention inherits a native V2 runner.

## Daemon step selection

The worker selects one of two FFN step paths from the optional
`connector.control_plane` interface:

| Selection state | Connectors | Worker behavior |
| --- | --- | --- |
| `control_plane is not None` | `P2pNcclAFDConnector`, `CAMP2pAFDConnector` | Call `control_plane.recv_dp_metadata_list()`, then profile, warm, capture, replay, or execute its stage map. |
| `control_plane is None` | `CAMAsyncAFDConnector` (NPU only) | Block directly on a connector work item; no separate DP-metadata control plane. |

The connector-driven path exists only on Ascend. GPU FFN supports
control-plane-driven connectors exclusively: `GPUFFNModelRunner` asserts
`connector.control_plane is not None` at construction, and the GPU daemon loop
raises `NotImplementedError` if a connector without a control plane is ever
installed.

```mermaid
flowchart TD
    START["FFN daemon loop"] --> CONTROL_PLANE{"connector.control_plane"}
    CONTROL_PLANE -->|is not None| CONTROL["Receive AFDControlPayload"]
    CONTROL --> FLAGS{"Profile, warmup, capture, replay, or eager?"}
    FLAGS --> GRAPH["Prepare graph state or eager context"]
    GRAPH --> RECEIVE["Receive Attention payload"]
    CONTROL_PLANE -->|is None| WORK["Receive CAM payload"]
    RECEIVE --> COMPUTE["Role-aware FFN compute"]
    WORK --> LAYERED["Layered FFN compute on device"]
    LAYERED --> SEND
    COMPUTE --> SEND["Send result to Attention"]
    SEND --> START
```

### Control-plane-driven loop

```text
FFN initialize_from_config(...)
  -> initialize empty KV-cache surface
  -> initialize connector
  -> start daemon thread

daemon thread:
  -> connector.control_plane.recv_dp_metadata_list()
  -> inspect stage metadata plus profile/warmup/capture flags
  -> capture/warm matching graph, or execute FFN forward
  -> synchronize the current accelerator
  -> repeat
```

On CUDA, one iteration is `GPUFFNModelRunner.execute_connector_driven_step()`,
shared by `AFDFFNWorker` and the standalone GPU FFN backend. It returns
`False` only for a receive cancelled by a requested stop; a closed control
plane without a stop request, and every other failure, raises.

### Connector-driven loop

The Ascend worker checks `connector.control_plane`. When it is `None`, as for
CAM async, the worker calls `execute_connector_driven_step(shutdown_requested)`
instead of a control-plane receive. The runner asks the execution session once
per step whether to keep serving, so Pull adds no extra Store round trip to the
loop. For each layer, the runner:

1. receives a capacity-sized payload and its original CAM metadata through
   `connector.recv_attn_output()`;
2. passes activations, dynamic scales, expert counts and the device layer ID
   to `AsyncCAMLayeredExecutor`;
3. returns the routed output and original context with
   `connector.send_ffn_output()`.

Async eager does not use the synchronous DP-metadata graph cache. Its FULL
mode captures a complete original DR/FFN/CS transaction with device-side layer
selection. The independent Async runner owns one graph and stable resources;
see [Async FFN runtime](../npu/async_ffn_runtime.md) for startup, supported
W4A8/W8A8 configurations and the original receiver's process-cleanup boundary.

DeepSeek-V4 W4A8 and W8A8 use layered GMM for both eager and FULL. Incompatible
weights fail startup rather than selecting another FFN path. Worker-level
synchronization remains after a work-item group. The `swiglu_limit` behavior
and validation scope are documented in the
[CAM async guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#w4a8-and-w8a8-layered-gmm).

## Async compute ownership

Eager execution and FULL capture share `_run_ffn_transaction()` inside
`AsyncNPUFFNModelRunner`: Layered receives, computes and sends; Mega runs its
fused transaction. Capture retains inputs and outputs before subsequent work
can fail. Session completion stays outside this body: eager calls `after_step()`
before the worker fence; FULL fences before `after_step()` and clearing pending.

After drain and `finish_receiver()` succeed, the worker calls
`mark_receiver_exited()`. The runner rejects the notification while graph
work is pending or failed; `receiver_exited` exposes the existing state for
diagnostics. A failed finish never authorizes graph/model/connector release.
The exit notification rejects pending work and later submissions reject an
exited receiver, so graph close only needs the established exit condition,
not another pending check. FULL validates the Session before graph reset;
eager delegates that check to connector close. Connector close keeps its own
resource-release validation for independent shutdown callers.

The Async runner loads target/draft `QuantizedExpertWeights` through the model
export contract, verifies layer coverage and selects Layered or Mega directly.
`model_executor/ffn/npu/expert_weights.py` owns shared shape validation, logical
geometry and graph signatures. Selected compute construction validates the
actual tensor table once; signature serialization does not validate it again.
Declared target/draft layer coverage remains a separate Runner check.
`connectors/npu/async_cam_runtime/async_cam_layered.py` and `async_cam_mega.py`
own native operator handles,
workspace, zero bias and layer maps. There is no execution layer beneath the
ModelRunner and no access to private model parameters from compute.

The native Mega executor (`AsyncCAMMegaExecutor`, the `native_mc2:`
negotiation path inside `NativeCAMComputeBackend`) consumes the exported
`QuantizedExpertWeights` independently of Layered. It prepares its
workspace before startup negotiation and binds live `comm_args` and the group
name after connector initialization, before warmup/capture
(`bind_communication()`); this is the native MC2 communication surface, not
the MegaFFN service binding described in
[Optional MegaFFN Service Graph binding](#optional-megaffn-service-graph-binding).
Binding failures
are published through Startup and retain resources. Negotiation preserves the
existing signature format, including `native_mc2:` and the W8A8 zero-bias layout;
W8A8 Mega does not allocate Layered's unused zero bias. Eager/FULL transaction,
graph and shutdown orchestration remain runner-owned.

## Control-plane-driven forward

The current runner contract for one control payload is:

1. Update connector state from the stage-indexed DP metadata.
2. Build the minimal vLLM forward context required by model-side MoE compute.
3. Iterate model layers and sorted stage ids.
4. Receive an `AFDA2FTransferPayload` for the current layer/stage, which
   carries the hidden states plus an `AFDTransferContext` (transfer metadata
   and the backend `AFDTransferState`).
5. Install stage DP metadata and transfer metadata at
   `ForwardContext.additional_kwargs["afd_metadata"]`.
6. Set vLLM's current MoE layer index when the upstream context exposes the
   layer list.
7. Compute FFN output and send it to Attention with the same layer/stage
   identity, passing the same `AFDTransferContext` back into
   `send_ffn_output()` so the connector can reuse its receive-time state.

On Ascend, `is_profile` is also forwarded into the minimal forward context so
vLLM-Ascend preserves its balanced dummy-MoE and communication state during
the split memory-profile run. CUDA carries the field in the common envelope
but does not need a separate FFN profile-context branch.

On CUDA, `GPUFFNModelRunner` is a plugin-owned minimal runner. It invokes
`model.compute_ffn_output(hidden_states, layer_idx)` when provided and
otherwise passes hidden states through; production AFD model paths are
expected to provide the compute method. On Ascend, `AFDNPUFFNModelRunner`
directly calls the role-aware model. The control-plane-driven path (CAMP2P)
does not thread per-transfer payload fields through `compute_ffn_output`:
CAMP2P's `CAMP2PTransferState` (operator sizes, the A2E-returned
`atten_batch_size`, `x_active_mask`, and HCCL endpoint name) rides on
`AFDTransferContext.states` and the forward context between the receive and
send phases.

Ascend translates AFD-level token counts to the DP-level token-count vector
expected by the upstream forward context. When TP expands Attention rank
counts beyond DP metadata width, token counts are replicated per TP rank and
then aggregated for each FFN rank.

### Routed-experts forward

`GPUFFNRoutedExpertsModelRunner` serves connectors that deliver routed
(token, local expert) rows (DeepEP M2N). Routing runs on Attention, so the
runner skips the forward-context and DP metadata setup above. After the native
loader runs, it reads each MoE layer's local experts from vLLM's
`RoutedExperts` (`FFNLocalExperts`, `FusedMoE` layout) and passes them, with the
MoE layer indices, to the connector's collective `init_afd_connector()`. For
each MoE layer and stage, in Attention's order, it receives the routed rows,
runs `connector.run_experts()`, and sends the weighted rows back; at the end
of the step it calls `connector.synchronize_lanes()`. vLLM's MoE forward never
runs on this runner. Dense (non-MoE) layers and shared experts have no owner
on this path, so the model adapters reject them.

## Role-aware model loading

The FFN process uses vLLM's model loader, while plugin-owned model integration
constructs FFN MLP/expert components plus shared components needed by the
upstream lifecycle, without Attention modules. FFN runners do not sample
tokens. GPU LoRA mutation methods return unsupported/no-op results; the NPU
runner rejects sampling explicitly.

Detailed model construction and weight ownership remain in
[model integration](model_integration.md).

## Graph dispatch contract

For connectors with a control plane, the graph cache key is derived from each
stage's token counts. Ascend also includes A/F topology when it must aggregate
Attention counts to FFN counts. The shared dispatch states are eager, warmup,
capture, and replay:

- warmup runs FFN compute after applying control state;
- capture applies connector control state before entering the formal device
  graph so control-plane work is not replayed;
- replay requires `is_graph_replaying=true` and an existing matching key;
- a missing graph or an eager Attention payload runs eagerly.

The Attention control payload is the source of warmup/capture flags. Device
graph objects, pools, supported modes, and exact cache behavior are specified
by [execution platforms](execution_platforms.md).

## Failure propagation and shutdown

`execute_model()` on either worker raises immediately if the native scheduler
tries to drive FFN work. The runner also rejects a normal execution call that
lacks its connector metadata/work item.

The daemon catches failures, stores the original exception, logs it, and makes
the error visible through `raise_ffn_loop_error_if_any()`. Re-entering startup
or completing shutdown therefore surfaces an earlier background failure.

CUDA shutdown ordering is:

```text
signal daemon event and close the control plane
  -> join daemon thread with a bounded timeout
  -> surface stored loop error
  -> after the thread has exited, delegate worker/runner shutdown upstream
  -> runner stops profiler, releases its GPU state and closes the connector
```

Connector receive calls may be blocking. The GPU control plane aborts its
owned metadata process group to unblock the receiver before joining it. If the
thread does not exit, native resources are not released underneath it. The
connector then releases its remaining communication resources during runner
shutdown. An earlier daemon failure is still surfaced after the join. Ascend
uses its own connector close or asynchronous drain path before joining the
daemon; see the [Async FFN runtime](../npu/async_ffn_runtime.md).

## Candidate invariants

The following RFC candidate remains non-normative while this document is
draft:

- `ROLE-INV-001` (FFN part): FFN remains connector-driven and rejects
  scheduler execution.

The optional control-plane and connector work-item surfaces, and the current
`AFDTransferContext`/`AFDTransferState` transfer payload shape, are not stable
contracts.

## Upstream relationship and validation requirements

Changes must be compared with the pinned vLLM worker and EngineCore behavior
and, for Ascend, with the tested runtime evidence. Run the FFN runner,
EngineCore patch, NPU runtime, and serving tests listed in the metadata.
Control-plane selection or work-item changes also require connector and CAM
async model E2E coverage.

## Limitations and open issues

Platform-specific execution limits and validation evidence are centralized in
[support matrix](../../support.md#tested-runtime-matrix).

Issue [#107](https://github.com/JiusiServe/afd-plugin/issues/107) completed the
optional control-plane split. Connector metadata ownership, transfer state
separation, and the public shape of the connector work-item interface remain
open in [#88](https://github.com/JiusiServe/afd-plugin/issues/88) and
[#105](https://github.com/JiusiServe/afd-plugin/issues/105).


## Optional MegaFFN Service Graph binding

The MegaFFN compute backend lives behind the `FFNComputeBackend` factory
(`afd_plugin/v1/worker/npu/ffn_compute_backend.py`), selected with
`ffn_compute_backend=mega_ffn` next to the unchanged `native` backend. Both
backends implement the same `FFNComputeBackend` interface — build, signed
admission, transaction execution and lifecycle — but their weight inputs
are deliberately not unified: `NativeCAMComputeBackend` consumes
`QuantizedExpertWeights` (dynamic-quant W4A8/W8A8, exported through
`FFNModel.get_quantized_expert_weights()`), while `MegaFFNServiceBackend`
consumes `ExpertWeightBundle` exports (BF16 or MXFP4_E8M0, exported through
`FFNModel.get_expert_weight_bundles()`). Each backend converts its own
weight format with its own kernels; the runner holds no per-backend
branches.

The MegaFFN call chain is `Connector.prepare_megaffn_service()` →
`MegaFFNServiceBinding` → `MegaFFNServiceBackend` → `MegaFfnRunner`. The
backend builds inside the graph-startup negotiation try of
`initialize_afd_connector()`, before formal connector initialization: the
connector supplies a `MegaFFNServiceBinding` (communication windows, layer
directory, group name, TopK and receive rank) through its
`prepare_megaffn_service()` seam. A build failure becomes the negotiated
`FFNGraphPlan.executor_error`, so every rank — including Attention — fails
fast instead of waiting out the rendezvous timeout, and the failed backend
retains its resources for shutdown diagnostics. A programmatic harness or the
FaaS attach path may instead pre-build explicitly via
`AsyncNPUFFNModelRunner._initialize_compute_backend()` before CAM startup;
re-entry then only revalidates the layer directory.

This service binding is a different mechanism from the native Mega
executor's `comm_args`, and the two must not be conflated. The native
`AsyncCAMMegaExecutor` (the `native_mc2:` negotiation path inside
`NativeCAMComputeBackend`) binds the connector's live `comm_args` tensor
and group name after connector initialization, before warmup/capture
(`bind_communication()`), and runs MC2 communication operators inside the
runner's transaction. The MegaFFN `MegaFFNServiceBinding` is instead
prepared before formal connector initialization and stays opaque to AFD:
its service graph owns DispatchRecv/CombineSend internally, so the F-side
transaction only calls `submit_service()`.

The build passes loaded BF16 W13/W2 matrices (or MXFP4 matrices with E8M0
scales) to MegaKernel's `build_service_weights`, which constructs its
layer-major WeightBank. It requires Eager execution, static routed-only SwiGLU
experts and one shared limit across Target/Draft layers. Shared experts,
dynamic EPLB and unbound CAM Pull retirement are rejected.

Each F-side transaction calls `submit_service()` once. The service graph owns
Poll, DispatchRecv, planning, quantization, expert compute and CombineSend;
AFD does not repeat receive/send outside the graph. This is a finite service
epoch submitted by Host, not an autonomous Device loop. Persistent startup is
performed once after connector initialization. The worker joins its receive loop
before stopping the persistent runtime and closing communication resources.
Device-wide synchronization is omitted because the daemon remains resident;
`submit_service()` must wait for and validate its own finite epoch completion.

MegaKernel must provide `CamServiceConfig`, `MegaFfnRunner` service methods and
`build_service_weights`; it is loaded lazily and is not bundled with AFD.
`tests/e2e/operators/megaffn_service_local.py` uses the MR837 local transport
fixtures with real Device computation and deterministic per-layer expert weights.
It requires the external fixture library, its verified build manifest and the
Ascend950 BF16 connector support from PR #628. With that environment activated:

```bash
python tests/e2e/operators/megaffn_service_local.py \
  --home "$MR837_TEST_OUTPUT" --layers 3 --output service-result.json
```

This harness is not a cross-card communication test or a `vllm serve` launcher.
Production DR/CS bindings remain the communication operator team's responsibility.

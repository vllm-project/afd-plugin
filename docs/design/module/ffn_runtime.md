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
  - "afd_plugin/v1/worker/async_ffn_model_runner.py"
  - "afd_plugin/v1/worker/ffn_routed_experts_model_runner.py"
  - "afd_plugin/v1/worker/ffn_worker.py"
  - "afd_plugin/v1/worker/npu/ffn_model_runner.py"
  - "afd_plugin/v1/worker/npu/async_ffn_model_runner.py"
  - "afd_plugin/v1/worker/npu/async_mega_ffn_model_runner.py"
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
  - "tests/unit/ffn_faas/**"
  - "tests/gpu/test_ffn_faas_gpu.py"
  - "tests/unit/recipe/test_gpu_colocation_launcher.py"
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py"
  - "tests/unit/v1/worker/test_async_ffn_runtime.py"
  - "tests/unit/v1/worker/test_async_ffn_graph.py"
  - "tests/npu/test_afd_async_layered_w8a8.py"
  - "tests/unit/v1/worker/test_ffn_metadata.py"
  - "tests/unit/v1/worker/test_ffn_model_runner.py"
  - "tests/unit/v1/worker/test_async_ffn_model_runner.py"
  - "tests/unit/v1/worker/test_ffn_routed_experts_model_runner.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
  - "tests/unit/v1/worker/npu/test_async_mega_ffn_model_runner.py"
  - "tests/unit/v1/worker/npu/test_mega_ffn_worker.py"
  - "tests/unit/connectors/npu/async_mega/test_startup_wiring.py"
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
verified_platform_refs:
  - "CUDA paths marked gpu in tests/e2e"
  - "Ascend E2E environment recorded in the installation and NPU guides"
related_issues:
  - "#86"
  - "#88"
  - "#105"
  - "#107"
  - "#129"
last_reviewed: 2026-11-10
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
  the FULL_DECODE_ONLY or eager mode and lane parity with `--enable-dbo`. The
  adapter resolves the model path but does not parse or name a model family.
  Like the `vllm serve` FFN, it leaves `payload_format` to the connector:
  `DeepEPM2NConfig` rejects an unknown format, and the M2N handshake rejects
  one that does not match the checkpoint's expert weights.
- `GPUFFNEnvironment` parses the connector options as the connector does
  (before any weight is read), selects the GPU, preflights afdEP and
  DeepGEMM, builds the F-only `VllmConfig` with `EngineArgs.from_cli_args` (`external_launcher`,
  DP = F ranks, TP 1, EP), selects
  the FFN model (below), pins vLLM's MoE backend to Triton
  before any FusedMoE is built, and creates the F-only world through vLLM's
  `init_worker_distributed_environment`.
- The AFD model registry selects the FFN model, as on the Worker path. Qwen3-MoE
  and DeepSeek-V2 use the shared `AFDFFNExpertsModel` FFN-only shell
  (`AFDQwen3MoeRoutedExperts` and `AFDDeepseekV2RoutedExperts`) for both
  standalone `ffn_faas` and the DeepEP M2N `AFDFFNWorker` path. Each shell
  builds only the MoE layers' native sparse blocks at `model.layers.<i>.mlp`
  (leaving dense layers empty and omitting shared experts, embedding, final
  norm, and LM head) and loads through vLLM's `DefaultModelLoader`, so the EP
  weight filter, FusedMoE expert loading, and strict loaded-weights check run
  unchanged. Qwen3.5/3.6 has no shell, so F loads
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

CUDA async NVSHMEM models over `GpuAsyncAFDConnector` have a GPU standalone F
entry point, `--backend gpu-async`, sharing the GPU device/F-only compute-group
environment base under `ffn_faas/platforms/gpu/`:

- `GPUAsyncAdapter` and `GPUAsyncFFNConfig` validate on CPU the async connector
  (`async=true`, `compute_gate_on_attention=true`), F TP 1 with EP, linear
  expert placement, `FULL_DECODE_ONLY` or eager mode, no speculative decoding,
  and valid `GpuAsyncExtraInfo` / `ring_depth` settings. The receiver shutdown
  timeout defaults to the connector's stop budget, which covers an in-flight
  receive poll, producer drain and a 5 s grace period.
- `GPUAsyncFFNEnvironment` preflights the NVSHMEM host library before weight
  loading, keeps modular MoE backends (without DeepGEMM/Triton pinning), loads
  the role-aware AFD model (`routed_experts_connector=False`), and drops
  `TORCHELASTIC_USE_AGENT_STORE` before the cross-role rendezvous.
- `AsyncGPUFFNBackend` constructs `GPUAsyncFFNModelRunner`, loads weights, runs
  `prepare_for_serving()` in `WARMUP` before `initialize_afd_connector()`
  (since Attention can dispatch immediately after the rendezvous), polls
  arrivals via `execute_connector_driven_step()`, and runs `drain()` plus
  `session.finish_receiver()` in `receiver_exited()` before `shutdown()`.

| Platform | Worker | Model runner | Current connectors |
| --- | --- | --- | --- |
| CUDA | `afd_plugin.v1.worker.AFDFFNWorker` | `GPUFFNModelRunner` | `P2pNcclAFDConnector` |
| CUDA | `afd_plugin.v1.worker.AFDFFNWorker` | `GPUFFNRoutedExpertsModelRunner` | `DeepEPM2NAFDConnector` (any `AFDRoutedExpertsConnector`) |
| CUDA standalone (`ffn_faas`, no Worker) | `DeepEPM2NFFNBackend` | `GPUFFNRoutedExpertsModelRunner` | `DeepEPM2NAFDConnector` |
| CUDA standalone (`ffn_faas`, no Worker) | `AsyncGPUFFNBackend` | `GPUAsyncFFNModelRunner` | `GpuAsyncAFDConnector` |
| NPU standalone (`ffn_faas`, no Worker) | `CAMFFNBackend` | `AsyncNPUFFNModelRunner` | `CAMAsyncAFDConnector` |
| NPU | `afd_plugin.v1.worker.npu.AFDNPUFFNWorker` | `AFDNPUFFNModelRunner` (sync), `AsyncNPUFFNModelRunner` or `MegaNPUFFNModelRunner` | `CAMP2pAFDConnector`, `CAMAsyncAFDConnector`, `CAMAsyncMegaAFDConnector` |

GPU and NPU FFN runners are independent, connector-driven owners. The CUDA
FFN worker selects `GPUFFNRoutedExpertsModelRunner` when the connector class
is an `AFDRoutedExpertsConnector`, and pins vLLM's MoE backend (`auto` becomes
`triton`; other backends are rejected) before the model is built. Ascend
selects the synchronous, Async or Mega runner in the FFN worker from the connector, with no
MRV1 inheritance or fallback. Native model loading owns weight materialization and
quantization postprocessing. The runner explicitly initializes Ascend MC2
capacity/masks before construction, accounts for loaded memory, executes FFN
work, and owns its graphs, profiler and cleanup. Request/KV/sampling state
remains on Attention. Shared semantics live in configuration, metadata,
validation and small helpers. See the
[configuration reference](../../configuration.md) and connector guides for
launch examples.

## GPU support matrix

This matrix records the GPU deployments that `main` runs and which of them
already have a standalone FFN service case. It is the baseline for
[RFC #641](https://github.com/vllm-project/afd-plugin/issues/641). It covers
every recipe under `recipe/gpu/**` (not the shared launcher in `common/`) and
every GPU case in `tests/e2e/models/*/cases.py`: 25 recipes,
54 single-deployment cases and 16 multi-pod cases. Each recipe and case
appears in exactly one row.
A row is connector × model × layout, with one column per mode; graph means
`FULL_DECODE_ONLY` CUDA graphs. NPU is out of scope.

Sources are E2E case IDs and recipe file names, which live under
`recipe/gpu/<connector>/<model>/`. Braces abbreviate: `afd-{eager,graph}-2a1f`
is `afd-eager-2a1f` and `afd-graph-2a1f`. Multi-pod IDs are the pytest IDs,
`<scenario>-<pod layout>`.

### DeepEP M2N

On GPU, the standalone FFN service runs only over DeepEP M2N, so only this
table marks service cases.

- **S**: also has a `faas` twin, which runs the FFN role on the service.
- **F**: FP8, FFN Worker; no service case yet; see [gaps](#gaps).
- **–**: no recipe or case.

| Model | Layout | Eager | Graph | Graph + DBO | Sources |
| --- | --- | --- | --- | --- | --- |
| Qwen3-30B-A3B | 2A2F | S | S | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| Qwen3-30B-A3B | 2A2F, Attention TP2 | S | S | – | `afd-deepep-m2n-{eager,graph}-tp2-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-tp2-2a2f`, `2a2f_eager_dp1tp2.sh` |
| Qwen3-30B-A3B | 2 pods: 2A0F,0A2F and 1A1F,1A1F | S | S | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}` |
| Qwen3-235B-A22B-FP8 | 2A2F | F | F | F | `2a2f_{eager,graph,dbo}_dp2tp1.sh` |
| Qwen3-235B-A22B-FP8 | 2 pods: 4A1F,4A1F | – | – | F | `multipod_4a1f_4a1f_dbo.sh` |
| DeepSeek-V2-Lite | 2A2F | S | S | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| DeepSeek-V2-Lite | 2A2F, Attention TP2 | S | S | – | `afd-deepep-m2n-{eager,graph}-tp2-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-tp2-2a2f`, `2a2f_eager_dp1tp2.sh` |
| Qwen3.6-35B-A3B | 2A2F | S | S | – | `afd-deepep-m2n-{eager,graph}-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-2a2f` |
| Qwen3.6-35B-A3B | 2A2F, Attention TP2 | – | S | – | `afd-deepep-m2n-graph-tp2-2a2f`, `afd-deepep-m2n-faas-graph-tp2-2a2f` |

Qwen3.6 has no DBO rows because GDN DBO is unsupported.

### P2P

P2P rows run on the FFN Worker only. These layouts have no M2N row: 1A1F,
2A1F, TP2 on both roles, 4A4F, three pods and 2P1A1F.

| Model | Layout | Eager | Graph | Eager + DBO | Graph + DBO | Sources |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V2-Lite | 1A1F | ✓ | ✓ | – | – | `afd-v2-{eager,graph}-1a1f` |
| DeepSeek-V2-Lite | 2A1F | ✓ | ✓ | – | ✓ | `afd-{eager,graph,graph-dbo}-2a1f` |
| DeepSeek-V2-Lite | 2A2F | ✓ | ✓ | ✓ | ✓ | `afd-v2-{eager,graph,eager-dbo,graph-dbo}-dp2`, `2a2f_{eager,graph}_dbo_dp2tp1.sh` |
| DeepSeek-V2-Lite | 2A2F, TP2 on both roles | ✓ | ✓ | ✓ | ✓ | `afd-v2-{eager,graph,graph-dbo}-tp2`, `2a2f_{eager,graph}_dbo_dp1tp2.sh` |
| DeepSeek-V2-Lite | 4A4F, DP2 × TP2 | – | – | ✓ | ✓ | `4a4f_{eager,graph}_dbo_dp2tp2.sh` |
| DeepSeek-V2-Lite | 2 pods: 2A0F,0A2F and 1A1F,1A1F | – | ✓ | – | ✓ | `afd-{graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}` |
| DeepSeek-V2-Lite | 2 pods: 2A0F,0A2F, TP2 on both roles | – | – | – | ✓ | `multipod_2a_2f_graph_dbo_dp1tp2.sh` |
| DeepSeek-V2-Lite | 2P1A1F | – | – | ✓ | ✓ | `2p1a1f_{eager,graph}_dbo.sh` |
| Qwen3-30B-A3B | 2A1F | ✓ | ✓ | – | ✓ | `afd-{eager,graph,graph-dbo}-2a1f` |
| Qwen3-30B-A3B | 2A2F | – | ✓ | – | – | `2a2f_graph_dp2tp1.sh` |
| Qwen3-235B-A22B-FP8 | 2A2F | – | ✓ | – | – | `2a2f_graph_dp2tp1.sh` |
| Qwen3.5-122B-A10B-FP8 | 3 pods: 2A0F,2A0F,0A2F | – | ✓ | – | – | `multipod_2a_2a_2f_graph.sh` |
| Qwen3.6-35B-A3B | 2A1F | ✓ | ✓ | – | – | `afd-{eager,graph}-2a1f` |
| DeepSeek-V4-Flash | 2A2F | ✓ | ✓ | ✓ | ✓ | `afd-dsv4-flash-{eager,graph,eager-dbo,graph-dbo}-2a2f` |

### Native baselines

Runs without AFD, kept as references. `vanilla_tp4.sh` adds DBO with
`ENABLE_DBO=1`.

| Model | Layout | Modes | Sources |
| --- | --- | --- | --- |
| DeepSeek-V2-Lite | DP4 | graph | `baseline-graph` |
| Qwen3-30B-A3B | DP4 | graph | `baseline-graph` |
| Qwen3.6-35B-A3B | DP4 | graph | `baseline-graph` |
| DeepSeek-V4-Flash | DP2 | eager, graph, eager + DBO, graph + DBO | `baseline-dsv4-flash-{eager,graph,eager-dbo,graph-dbo}` |
| Qwen3-235B-A22B-FP8 | TP4 | graph | `vanilla_tp4.sh` |

### Gaps

- **FP8.** Qwen3-235B-A22B-FP8 runs over M2N with FP8 experts and the
  `fp8_block128_fp32` payload. The service accepts block-FP8 checkpoints with
  that payload too, but no recipe or E2E case runs FP8 on it yet.
- **`--ubatch-size 2`.** No recipe or case runs it.
- **DeepSeek-V3/V3.2 and GLM-MoE-DSA.** Both are registered, but neither has a
  GPU recipe or E2E case, and DeepEP M2N refuses them at startup (they are not
  in `ATTENTION_ROUTING_MODEL_ARCHITECTURES`).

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
  Mega obtains `MegaNPUFFNModelRunner`, which submits fused FFN calls through
  the connector. The device operator selects a ready DP and layer; the host
  checks completion of the preceding call before submitting another.
- Both roles admit V2 topology and features in their Workers before device
  initialization. Runner constructors consume that admission without repeating it;
  communication resources are initialized after model loading.

Paired deployment constraints (parallelism, gate placement, DBO, and graph
modes) are owned by
[plugin boundary](plugin_boundary.md#validation-and-worker-selection) and
summarized in the [runtime matrix](../../support.md#tested-runtime-matrix).
For Async CAM, native DBO flags are rejected on FFN, and Async FFN FULL
receives work items independently of Attention's DBO threads.

## Daemon step selection

The GPU worker uses the FFN runner registered by the connector, falling back
to the routed-experts or ordinary GPU runner. The execution paths are:

| Selection state | Connectors | Worker behavior |
| --- | --- | --- |
| Mega runner | `CAMAsyncMegaAFDConnector` | Poll the completion event and submit a fused receive/compute/send call when the previous call has completed. The device operator selects a ready DP/layer. All ubatches share one FFN lane, stream and completion event, with at most one fused call in flight. Shutdown bounds local device drain and peer acknowledgement before releasing resources. |
| `control_plane is not None` | `P2pNcclAFDConnector`, `DeepEPM2NAFDConnector`, `CAMP2pAFDConnector` | Call `control_plane.recv_dp_metadata_list()`, then profile, warm, capture, replay, or execute its stage map. |
| `control_plane is None` | `GpuAsyncAFDConnector`, `CAMAsyncAFDConnector` | Block directly on a connector work item; no separate DP-metadata control plane. |

The async GPU runner prepares local expert graphs before connector rendezvous.
Each arrival selects an eager forward or its layer's smallest fitting graph.
During shutdown the worker allows the session's receive and drain budget
before joining the receiver. The async runner validates producer completion
before releasing graph buffers or symmetric memory.

```mermaid
flowchart TD
    START["FFN daemon loop"] --> CONTROL_PLANE{"connector.control_plane"}
    CONTROL_PLANE -->|is not None| CONTROL["Receive AFDControlPayload"]
    CONTROL --> FLAGS{"Profile, warmup, capture, replay, or eager?"}
    FLAGS --> GRAPH["Prepare graph state or eager context"]
    GRAPH --> RECEIVE["Receive Attention payload"]
    CONTROL_PLANE -->|is None| WORK["Receive connector work item"]
    RECEIVE --> COMPUTE["Role-aware FFN compute"]
    WORK --> LAYERED["Execute local experts"]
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

The Mega connector uses neither path: the worker calls
`MegaNPUFFNModelRunner.execute_connector_driven_step()`, which calls
`connector.execute_next_experts()`. If the previous completion event is ready,
the connector submits one fused receive/compute/send call. Otherwise it briefly
backs off before the next poll. The device operator scans DP publication flags
and selects the layer; returning from the host step only records submission.
The next submission waits for the completion event.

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

Mega consumes the exported tensors independently of Layered. It prepares its
workspace before startup negotiation and binds live `comm_args` and the group
name after connector initialization, before warmup/capture. Binding failures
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
runs on this runner. FFN runs only routed experts: models that support dense
layers or shared experts over DeepEP M2N (DeepSeek-V2, Qwen3.5/3.6) execute them
on Attention, while Qwen3 MoE rejects models with dense layers or shared
experts.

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

Issue [#107](https://github.com/vllm-project/afd-plugin/issues/107) completed the
optional control-plane split. Connector metadata ownership, transfer state
separation, and the public shape of the connector work-item interface remain
open in [#88](https://github.com/vllm-project/afd-plugin/issues/88) and
[#105](https://github.com/vllm-project/afd-plugin/issues/105).

## Async GPU candidate lifecycle

`GPUAsyncFFNModelRunner` consumes the async GPU connector's arriving work items
and selects the layer from their validated headers. It does not construct a
scheduler or perform an FFN DP agreement. The model computes already-routed rows
through its local expert adapter and returns routed and shared outputs for the
connector to combine.

Optional bucketed expert graphs use fixed input/count buffers, reserve the
largest grouped-GEMM workspace before capture, and run oversized or uncaptured
items eagerly. Capture finishes before the cross-role rendezvous so Attention
profiling can immediately dispatch. The connector's `FFNExecutionSession` owns
the producer-drain handshake; worker shutdown retains model and transport
resources until that session finishes. Local expert graphs and both stages have
been exercised on single-node and two-node H20 with DeepSeek-V2-Lite-Chat. The
[validation record](../async_gpu_cross_node_research.md) describes the cases run.
For this connector, other models, quantization and larger topologies remain unqualified.

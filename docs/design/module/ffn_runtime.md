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
  - "tests/unit/recipe/test_gpu_pd_multipod_launcher.py"
  - "tests/unit/recipe/test_gpu_disaggregation_launcher.py"
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py"
  - "tests/unit/v1/worker/test_async_ffn_runtime.py"
  - "tests/unit/v1/worker/test_async_ffn_graph.py"
  - "tests/npu/test_afd_async_layered_w8a8.py"
  - "tests/unit/v1/worker/test_ffn_metadata.py"
  - "tests/unit/v1/worker/test_ffn_model_runner.py"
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
  - "tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_mega_npu.py"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "vLLM vllm.v1.worker.gpu_worker.Worker"
  - "vLLM vllm.v1.worker.gpu.model_runner.GPUModelRunner construction seam"
  - "vLLM vllm.v1.engine.core.EngineCore"
  - "vLLM-Ascend vllm_ascend.worker.worker.NPUWorker"
verified_platform_refs:
  - "CUDA paths marked gpu in tests/e2e"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
related_issues:
  - "#86"
  - "#88"
  - "#105"
  - "#107"
  - "#129"
last_reviewed: 2026-12-28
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
  adapter resolves a local model path and leaves a Hugging Face model ID to
  vLLM's loaders, as `vllm serve` does; it does not parse or name a model
  family.
  Like the `vllm serve` FFN, it leaves the wire format to the connector,
  which takes it from the experts kernels after the load.
- `GPUFFNEnvironment` parses the connector options as the connector does
  (before any weight is read), selects the GPU, preflights the transport,
  builds the F-only `VllmConfig` with `EngineArgs.from_cli_args`
  (`external_launcher`, DP = F ranks, TP 1, EP; `--moe-backend` as given),
  selects the FFN model (below), and creates the F-only world through vLLM's
  `init_worker_distributed_environment`.
- The AFD model registry selects the FFN model, as on the Worker path. Qwen3-MoE,
  DeepSeek-V2, DeepSeek-V4.1, Gemma 4 and Qwen3.5/3.6 use the shared
  `AFDFFNExpertsModel` FFN-only shell (`AFDQwen3MoeRoutedExperts`,
  `AFDDeepseekV2RoutedExperts`, `AFDDeepseekV41RoutedExperts`,
  `AFDGemma4RoutedExperts` and `AFDQwen3_5MoeRoutedExperts`) for both standalone
  `ffn_faas` and the DeepEP M2N `AFDFFNWorker` path. Each shell builds only the
  MoE layers' native sparse blocks at `model.layers.<i>.mlp` (DeepSeek-V4.1: only
  the experts, at `model.layers.<i>.ffn.experts`; Gemma 4: only the
  experts, at `model.layers.<i>.experts`; Qwen3.5/3.6: only the experts, at
  `model.layers.<i>.mlp.experts`). It leaves dense layers empty, omits shared
  experts, embedding, final norm and LM head, and loads through vLLM's
  `DefaultModelLoader`, so the EP
  weight filter, FusedMoE expert loading, and strict loaded-weights check run
  unchanged.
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
| NPU | `afd_plugin.v1.worker.npu.AFDNPUFFNWorker` | `AFDNPUFFNModelRunner` (sync), `AsyncNPUFFNModelRunner` or `MegaNPUFFNModelRunner` | `CAMP2pAFDConnector`, `CAMAsyncAFDConnector`, `CAMAsyncMegaAFDConnector` |

GPU and NPU FFN runners are independent, connector-driven owners. The CUDA
FFN worker selects `GPUFFNRoutedExpertsModelRunner` when the connector class
is an `AFDRoutedExpertsConnector`; that runner keeps the experts kernels
modular (see [Routed-experts forward](#routed-experts-forward)). Ascend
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
every GPU case in `tests/e2e/models/*/cases.py`: 34 recipes,
81 single-deployment cases and 16 multi-pod cases. Each recipe and case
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
- **V**: service case only, no FFN Worker case.
- **–**: no recipe or case.
- **R**: recipe only, no E2E case; its FFN runs on the service by default and
  on `vllm serve` with `FFN_LAUNCH=worker`.

| Model | Layout | Eager | Graph | Eager + DBO | Graph + DBO | Sources |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-30B-A3B | 2A2F | S | S | – | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| Qwen3-30B-A3B | 2A2F, Attention TP2 | S | S | – | – | `afd-deepep-m2n-{eager,graph}-tp2-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-tp2-2a2f`, `2a2f_eager_dp1tp2.sh` |
| Qwen3-30B-A3B | 2 pods: 2A0F,0A2F and 1A1F,1A1F | S | S | – | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}` |
| Qwen3-30B-A3B, `transport: nccl` | 2A2F | V | V | – | V | `afd-deepep-m2n-nccl-{eager,graph,graph-dbo}-2a2f` |
| Qwen3-30B-A3B-FP8, FFN `--moe-backend auto` | 2A2F | – | V | – | – | `afd-deepep-m2n-faas-fp8-graph-2a2f` |
| Qwen3-30B-A3B-FP8, FFN `--moe-backend humming` | 2A2F | – | V | – | – | `afd-deepep-m2n-faas-humming-graph-2a2f` |
| Qwen3-30B-A3B-FP8, FFN `--moe-backend marlin` (`standard` wire) | 2A2F | – | V | – | – | `afd-deepep-m2n-faas-marlin-graph-2a2f` |
| DeepSeek-V2-Lite | 2A2F | S | S | – | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| DeepSeek-V2-Lite | 2A2F, Attention TP2 | S | S | – | – | `afd-deepep-m2n-{eager,graph}-tp2-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-tp2-2a2f`, `2a2f_eager_dp1tp2.sh` |
| DeepSeek-V2-Lite, `transport: nccl` | 2A2F | V | V | – | V | `afd-deepep-m2n-nccl-{eager,graph,graph-dbo}-2a2f`, `2a2f_graph_dp2tp1_nccl.sh` |
| DeepSeek-V2-Lite, `transport: nccl` | 2A2F, Attention TP2 | – | V | – | – | `afd-deepep-m2n-nccl-graph-tp2-2a2f` |
| DeepSeek-V2-Lite | 2P1A1F | – | – | R | R | `2p1a1f_{eager,graph}_dbo.sh` |
| Qwen3.6-35B-A3B | 2A2F | S | S | – | – | `afd-deepep-m2n-{eager,graph}-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-2a2f` |
| Qwen3.6-35B-A3B | 2A2F, Attention TP2 | – | S | – | – | `afd-deepep-m2n-graph-tp2-2a2f`, `afd-deepep-m2n-faas-graph-tp2-2a2f` |
| GLM-5.3-MXFP4xFP8, FFN `--moe-backend auto` | 4A4F | V | V | – | V | `afd-deepep-m2n-faas-{eager,graph,graph-dbo,graph-mtp,graph-mtp-dbo}-4a4f` |
| GLM-5.3 (block-128 FP8), FFN `--moe-backend auto` | P/D: native prefill pods + AFD decode `0A4F,0A4F,4A0F,4A0F`; two prefill instances + `0A4F,4A0F` | – | R | – | R | `multipod_pd_afd_fp8.sh`, `multipod_pd_afd_mtp_fp8.sh`, `multipod_2p_afd_mtp_fp8.sh` |
| DeepSeek-V4-Flash | 2A2F | V | V | – | – | `afd-dsv4-flash-deepep-m2n-faas-{eager,graph}-2a2f`, `2a2f_{eager,graph}_dp2tp1.sh` |
| DeepSeek-V4.1-Flash | 2A4F | V | V | – | – | `afd-dsv41-flash-deepep-m2n-faas-{eager,graph}-2a4f`, `2a4f_{eager,graph}_dp2tp1.sh` |
| DeepSeek-V4.1-Flash, DSpark on Attention | 2A4F | – | V | – | – | `afd-dsv41-flash-deepep-m2n-faas-dspark-graph-2a4f`, `2a4f_graph_dspark_dp2tp1.sh` |
| Gemma-4-26B-A4B | 2A2F | V | V | – | – | `afd-deepep-m2n-faas-{eager,graph}-2a2f`, `2a2f_{eager,graph}_dp2tp1.sh` |
| Mistral 5 Nano | 1A2F, 2A2F | V | V | – | – | `afd-deepep-m2n-faas-{eager,graph}-{1a2f,2a2f}` |
| Mistral 5 Nano | 2A2F, Attention TP2 | – | V | – | – | `afd-deepep-m2n-faas-graph-tp2-2a2f` |

Qwen3.6 has no DBO rows because GDN DBO is unsupported. Gemma 4 has no DBO or
Attention TP2 rows because its adapter rejects both. Mistral 5 has no DBO rows
because its adapter rejects DBO.
The GLM-5.3-MXFP4xFP8 row's 8-GPU cases run outside CI. vLLM's `auto` runs its
experts as W4A8: on SM90 with Humming, which has not run on the FFN service yet; on
SM100 with TRT-LLM (BF16 payload), where the graph cases (with DBO, MTP and
both) pass on two GB200 trays. The cases pass Attention
`--quantization-config '{"linear":{"activation":null}}'` (BF16 inputs for the
linear layers): on SM100 vLLM 0.34 has no kernel for the checkpoint's block-FP8
ones.
The `graph-mtp` cases and the GLM-5.3 MTP recipes add MTP (3 draft tokens) on
Attention, which this matrix has no column for. GLM-5.x, DeepSeek-V4.1 and
Mistral 5 run their FFN on the service only; the `vllm serve` FFN Worker is rejected.

### P2P

P2P rows run on the FFN Worker only. These layouts have no M2N row: 1A1F,
2A1F, TP2 on both roles, 4A4F and three pods.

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
| Qwen3.5-122B-A10B-FP8 | 3 pods: 2A0F,2A0F,0A2F | – | ✓ | – | – | `multipod_2a_2a_2f_graph.sh` |
| Qwen3.6-35B-A3B | 2A1F | ✓ | ✓ | – | – | `afd-{eager,graph}-2a1f` |
| DeepSeek-V4-Flash | 2A2F | ✓ | ✓ | ✓ | ✓ | `afd-dsv4-flash-{eager,graph,eager-dbo,graph-dbo}-2a2f` |

### Native baselines

Runs without AFD, kept as references.

| Model | Layout | Modes | Sources |
| --- | --- | --- | --- |
| DeepSeek-V2-Lite | DP4 | graph | `baseline-graph` |
| Qwen3-30B-A3B | DP4 | graph | `baseline-graph` |
| Qwen3.6-35B-A3B | DP4 | graph | `baseline-graph` |
| Gemma-4-26B-A4B | DP4 | eager, graph | `baseline-{eager,graph}` |
| DeepSeek-V4-Flash | DP2/TP2 | eager, graph, eager + DBO, graph + DBO | `baseline-dsv4-flash-{eager,graph,eager-dbo,graph-dbo}` |
| DeepSeek-V4-Flash | DP4 | eager | `baseline-dsv4-flash-eager-dp4` |
| DeepSeek-V4.1-Flash | DP6 | eager | `baseline-dsv41-flash-eager-dp6` |
| GLM-5.3-MXFP4xFP8 | DP8 | eager | `baseline-eager` |
| GLM-5.3 (block-128 FP8) | P/D: DP8 instances over several pods | eager prefill, graph decode, optional MTP | `multipod_pd_fp8.sh`, `multipod_pd_mtp_fp8.sh` |

### Gaps

- **FP8.** Only the GLM-5.3 multi-pod recipes run GLM's block-FP8 experts; no
  E2E case does. The Qwen3-30B-A3B-FP8 cases run block-FP8 experts on vLLM's
  `auto` kernel, Humming and Marlin. With `--moe-backend deep_gemm` on the FFN, the payload is `fp8_block128_fp32` on Hopper. Where
  DeepGEMM takes packed UE8M0 scales (Blackwell) or a kernel takes transposed
  scales, the payload falls back to BF16; the service's `/status` reports the
  `payload_format` in use.
- **`--ubatch-size 2`.** No recipe or case runs it.
- **DeepSeek-V3/V3.2.** Registered, but it has no GPU recipe or E2E case, and
  DeepEP M2N refuses it at startup (it is not in
  `ATTENTION_ROUTING_MODEL_ARCHITECTURES`).
- **DeepSeek-V4 over DeepEP M2N.** Attention routes it at TP1, and the FFN
  runs V4-Flash's MXFP4 experts and their SwiGLU clamp. The E2E cases leave
  the kernel to vLLM (`auto`: Humming on Hopper), as V4.1's do; the recipes of
  both pass `--moe-backend marlin`, which no E2E case runs on MXFP4 experts.
  V4's cases and recipes run the FFN on the service, without DBO.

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

FFN owns no request KV blocks. Both workers return empty per-layer KV
configurations. Their runners accept the empty cache initialization and
expose the native no-op KV connector for inherited polling.
`compile_or_warm_up_model()` returns zero language-model and encoder
`CompilationTimes`. The connector drives any later warmup or capture.
Because the FFN EngineCore skips that upstream warmup path,
the NPU worker performs vLLM-Ascend's CPU-binding step once immediately before
starting its connector daemon when `enable_cpu_binding` is enabled. The
EngineCore compatibility patch keeps FFN daemon mode out of upstream
scheduler/KV-cache startup assumptions and selects the daemon busy loop. See
[compatibility and patches](compatibility_and_patches.md).

The worker owns the daemon thread, shutdown event, and captured loop error.
The model runner owns the model, connector, profiler, and graph cache. The
connector owns transport/process-group resources.

The standalone Ascend V4 parameter owner uses the native
`hf_to_vllm_mapper`. It accepts `RoutedScaleMode.ROUTER` because the
Attention rank already scaled the routes. It rejects runner-applied scaling
and expert relocation. The standalone 910C path has no device result on
the current stack.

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
  reuses queue slots in order as the oldest device events complete.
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

The worker selects the FFN step path from the runner chosen at construction and
the optional `connector.control_plane` interface:

| Selection state | Connectors | Worker behavior |
| --- | --- | --- |
| Mega runner | `CAMAsyncMegaAFDConnector` | Queue up to eight fused receive/compute/send calls per FFN rank on one stream shared by all ubatches. Each call selects a ready DP and layer on the device. Shutdown bounds local device drain and peer acknowledgement before releasing resources. |
| `control_plane is not None` | `P2pNcclAFDConnector`, `DeepEPM2NAFDConnector`, `CAMP2pAFDConnector` | Call `control_plane.recv_dp_metadata_list()`, then profile, warm, capture, replay, or execute its stage map. |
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

The Mega connector uses neither path: the worker calls
`MegaNPUFFNModelRunner.execute_connector_driven_step()`, which calls
`connector.execute_next_experts()`. The connector submits the first eight calls
without waiting for completion. Once the queue is full, it polls the oldest
event and reuses it for the next call when that slot is free. The stream runs
the calls in order. Each call scans DP publication flags and selects its layer
when it starts on the device. During shutdown the worker keeps its loop live
until `stop_after_attention()` observes all Attention drain acknowledgements.
It signals idle polls, stops submissions and joins the loop before runner
shutdown. The [Mega drain protocol](connector_contracts.md#ascend-950-async-mega-shutdown)
protects queued work and holds the communication windows on failure.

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

`GPUFFNRoutedExpertsModelRunner` serves connectors that deliver rows already
routed to the FFN's experts (DeepEP M2N). Routing runs on Attention, so the
runner skips the DP metadata setup above and sets an empty forward context
around the layers, which vLLM's Humming kernels read in `apply`.

The runner builds the model inside `decomposed_routed_experts()`, which
registers `DecomposedRoutedExperts` as vLLM's out-of-tree `RoutedExperts`, so
every MoE layer of every model gets a modular kernel (the rows are already
routed) and a monolithic `--moe-backend` fails before the weights load. With
`--moe-backend auto` the layer's activation format is `PaddedStandard`, so
vLLM's oracle picks what it picks for native DeepEP V2; an explicit backend
may also name Marlin, a `Standard` kernel.

After the load, `FFNRoutedExperts` (`model_executor/ffn/gpu/routed_experts.py`)
runs each MoE layer as vLLM's `FusedMoEKernel` of its experts kernel and a wire
prepare/finalize (`model_executor/ffn/gpu/wires/`), which hands the kernel
what vLLM's DeepEP V2 receive would. Kernels vLLM pairs with DeepEP V2
(`PaddedStandard`) use the `deepep_v2` wire; Marlin, the one allow-listed
`Standard` kernel, uses the `standard` wire (a sentinel expert mapped to
`-1`, as vLLM runs it under allgather EP); vLLM's `TritonWNA16Experts`
(unmasked `moe_sum`, vllm-project/vllm#54083) and any other kernel fail at
load. The
FFN calls the kernel's private steps (`_prepare`, `_fused_experts`,
`_finalize`) so the output lands in the connector's buffer, and `reserve`
grows vLLM's workspaces for the connector's `max_received_rows` before graph
capture. The
`ExpertsSpec` the FFN reports to `init_afd_connector()` carries the wire
format: FP8 block-128 when every layer takes block-FP8 input, as vLLM's
DeepEP V2 quantizes before dispatch, else BF16.

The kernels set the receive layout:

- Every layer on block-FP8 DeepGEMM with plain SiLU on SM90 (fp32 scales,
  weight dimensions multiples of 128): the spec asks for 128-row alignment,
  the connector uses the expert-major receive, and the experts run vLLM's
  grouped DeepGEMM on the receive buffer in place (GEMM, SiLU-mul with FP8
  requant, GEMM, with the routing weight folded into the second GEMM's input
  scales and DeepGEMM's M alignment pinned to the agreed one). This replaces
  `DeepGemmExperts.apply`'s permute and gather until vLLM takes producer
  expert ends there (vLLM PR 71667).
- Otherwise: the token-major receive and the kernel's steps on the layer's
  wire (above), which also applies a layer's SwiGLU clamp (DeepSeek-V4's
  `swiglu_limit`). The `standard` wire sends inactive routes to a sentinel
  expert that an `[E_local + 1]` expert map sends to `-1`; the `deepep_v2`
  wire gives Humming kernels the `-1` ids with the model's expert count, the
  size of their permute scratch.

For each MoE layer and stage, in Attention's order, the runner receives the
rows, runs `connector.run_experts(payload, experts.layer(i))` and sends the
weighted rows back; at the end of the step it calls
`connector.synchronize_lanes()`. vLLM's MoE layer forward (router,
all-to-all) never runs here. The FFN runs only routed experts: DeepSeek-V2,
Qwen3.5/3.6 and DeepSeek-V4 run dense layers and shared experts on
Attention, and Qwen3 MoE rejects models that have them.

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

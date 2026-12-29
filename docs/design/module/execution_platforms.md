---
title: Execution platforms
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@ronenkat"
  - "@francisleely"
primary_code_paths:
  - "afd_plugin/compat/profiler.py"
  - "afd_plugin/compat/npu/forward_context.py"
  - "afd_plugin/compat/npu/ops.py"
  - "afd_plugin/compat/npu/profiler.py"
  - "afd_plugin/v1/worker/cuda_graph.py"
  - "afd_plugin/v1/worker/dbo.py"
  - "afd_plugin/v1/worker/npu/mla_graph.py"
  - "afd_plugin/v1/worker/npu/ubatch_runner.py"
  - "csrc/**"
  - "setup.py"
  - "MANIFEST.in"
related_code_paths:
  - "afd_plugin/v1/worker/{attention_metadata,attention_model_runner_v2,ffn_model_runner}.py"
  - "afd_plugin/v1/worker/npu/{attention_model_runner_v2,ffn_model_runner,async_ffn_model_runner}.py"
  - "afd_plugin/connectors/{gpu,npu}/**"
depends_on:
  - "plugin_boundary.md"
validation_paths:
  - "tests/npu/check_pull_layout.cpp"
  - "tests/unit/compat/test_profiler.py"
  - "tests/unit/compat/test_ascend_ops.py"
  - "tests/unit/compat/npu/test_profiler.py"
  - "tests/unit/package/test_afd_async_build.py"
  - "tests/unit/package/test_ascend_build_files.py"
  - "tests/unit/package/test_ascend_op_host_build.py"
  - "tests/unit/package/test_mega_activation_patch.py"
  - "tests/unit/package/test_mega_build_files.py"
  - "tests/unit/v1/worker/test_cuda_graph.py"
  - "tests/unit/v1/worker/test_dbo.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_mla_graph.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
  - "tests/unit/v1/worker/test_npu_model_runner_v2.py"
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py"
  - "tests/npu/**"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/deepseek_v4_flash/test_gpu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "vLLM vllm.compilation and vllm.v1.worker.gpu V2 graph/ubatching APIs"
  - "vLLM-Ascend ACL graph, forward-context, and ModelRunnerV2 APIs in the tested environment"
  - "PyTorch CUDA, torch_npu, CMake, and Ascend CANN build interfaces used by the repository"
verified_platform_refs:
  - "CUDA eager, graph, DBO, and ModelRunnerV2 E2E paths; see runtime matrix for tested scope"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
related_issues:
  - "#86"
  - "#129"
last_reviewed: 2026-12-28
---

# Execution platforms

## Purpose and boundary

This document is the primary design for CUDA and NPU mechanisms: runtime
class strategy, device graphs, native DBO/ubatching, streams, forward-context
adaptation, profilers, native operators, and packaging. User-facing execution
limits and validation evidence live in the [support reference](../../support.md).
[Attention](attention_runtime.md) and [FFN](ffn_runtime.md) retain role
lifecycle orchestration; [connector contracts](connector_contracts.md) retain
transport and topology semantics.

## Ownership and dependency direction

Platform mechanisms consume the common plugin boundary and upstream device
runtimes. They may be used by role, connector, and model modules but must not
introduce a CUDA-to-Ascend or Ascend-to-CUDA inheritance dependency.

## Runtime class strategy

CUDA and Ascend workers/Attention runners extend their matching native
runtime. FFN runners independently own connector-driven execution:

| Role | CUDA | Ascend |
| --- | --- | --- |
| Attention worker | `AFDAttentionWorker(Worker)` | `AFDNPUAttentionWorker(NPUWorker)` |
| Attention runner V2 | `AFDAttentionModelRunnerV2(GPUModelRunnerV2)` | `AFDNPUAttentionModelRunnerV2(NPUModelRunnerV2)` |
| FFN worker | `AFDFFNWorker(Worker)` | `AFDNPUFFNWorker(NPUWorker)` |
| FFN runner | Independent `GPUFFNModelRunner` or `GPUFFNRoutedExpertsModelRunner` | Independent `AFDNPUFFNModelRunner` (CAMP2P), `AsyncNPUFFNModelRunner` (Async CAM), or `MegaNPUFFNModelRunner` (A5 Async Mega) |

The NPU classes do not inherit CUDA AFD classes. Shared behavior is carried
by configuration, connector payloads, forward-context metadata, graph-policy
helpers, and small role helpers. This keeps CUDA Graph assumptions out of ACL
Graph classes and keeps vLLM-Ascend lifecycle behavior visible through its own
upstream types.

Runtime modules import their real device dependencies. CPU safety applies to
the top-level package, common configuration/validation, version checks, and
the graph policy helper; importing a CUDA or Ascend runtime module requires
the corresponding runtime stack.

## Backend execution session

Worker admission and validation placement follow
[plugin boundary](plugin_boundary.md#adding-or-moving-a-check); CUDA FFN
receives its resolved `AFDCUDAGraphPolicy` from the Worker factory instead of
recomputing it.

Connectors expose `attention_step()` and a backend-owned `FFNExecutionSession`.
The Async FFN runner and worker use its service predicate, first-step hook,
completion hook, drain callback, receiver completion and pre-release validation;
they do not inspect Pull state. Push uses the no-op default session. Pull owns
idle enablement, sticky status checks and the `quiet → drain → stopped` handshake
in `connectors/npu/async_cam_runtime/async_cam_session.py`. Shutdown validates the
session before releasing graph, profiler, model or communication resources;
failures retain those resources. Attention batches the same device-status fence
at step exit.
Generic graph startup negotiation remains backend-owned and is imported without
loading torch, vLLM or NPU modules through the connector package namespaces.

## Platform mechanism map

| Mechanism | CUDA owner | NPU owner |
| --- | --- | --- |
| Worker/device lifecycle | vLLM `Worker` plus AFD role worker | vLLM-Ascend `NPUWorker` plus AFD role worker |
| Attention execution | native V2 `GPUModelRunner` extension | native V2 `NPUModelRunner` extension |
| FFN execution | independent connector-driven runner | independent synchronous/Async connector-driven runners |
| Graph policy/keying | `v1/worker/cuda_graph.py` | shared policy/keying plus ACL/NPUGraph integration |
| Native ubatching | native `UBatchRunner` with scoped AFD metadata preparation | `NPUUBatchRunner` adapting native child inputs, contexts and streams |
| Profiling | `compat/profiler.py` | `compat/npu/profiler.py` |
| Native operators | PyTorch/vLLM CUDA runtime (NCCL P2P, and DeepEP M2N `nccl`), `afdEP-comm` or NIXL AFD (`nixl_afd`) + bundled DeepGEMM (DeepEP M2N), and opt-in `_C_gpu_async` NVSHMEM transport | plugin CANN A2E/E2A, 910C routed-only async CAM and layered GMM, and A5 async Mega ops |
| Build/packaging | opt-in `_C_gpu_async` CUDA extension (`csrc/gpu/**`, off by default; see `csrc/gpu/README.md`) | `setup.py`, `csrc/npu/**`, packaged `_cann_ops_custom` vendor tree |

```mermaid
flowchart TB
    COMMON["Shared plugin boundary and contracts"]
    COMMON --> CUDA["CUDA role workers"]
    COMMON --> NPU["Ascend role workers"]
    CUDA --> GPU_RUNNERS["GPUModelRunner extension / minimal FFN runner"]
    CUDA --> CUDA_GRAPH["CUDA Graph and native UBatchRunner"]
    CUDA --> NCCL["NCCL P2P transport"]
    NPU --> NPU_RUNNERS["Native Attention V2 / independent FFN runners"]
    NPU --> ACL["ACL/NPUGraph and native UBatchRunner"]
    NPU --> CANN["Plugin CANN A2E/E2A and async CAM operators"]
    CUDA_GRAPH --> DEVICE["Device execution"]
    GPU_RUNNERS --> DEVICE
    NCCL --> DEVICE
    ACL --> DEVICE
    NPU_RUNNERS --> DEVICE
    CANN --> DEVICE
```

## CUDA mechanisms

### Worker and device setup

Both CUDA workers validate the AFD configuration and select the role's model
before delegating device and distributed setup to native `Worker.init_device()`.
Their `_make_model_runner()` overrides construct `AFDAttentionModelRunnerV2`
or the connector-driven FFN runner (`GPUFFNModelRunner` for P2P,
`GPUFFNRoutedExpertsModelRunner` for DeepEP M2N). Both roles require
ModelRunnerV2. Attention retains upstream request, KV-cache, sampling, and
output ownership.

### CUDA Graph policy

`validate_cuda_graph_mode()` resolves the shared AFD policy without importing
torch or vLLM at module import time. Current behavior is:

- `enforce_eager=true` disables graph execution;
- when graph execution is enabled, only vLLM `FULL_DECODE_ONLY` is accepted;
- Attention may use the upstream full-decode graph path;
- FFN owns a graph cache keyed by stage-indexed token-count metadata;
- native ubatching with graphs is accepted only for exactly two ubatches;
- other graph modes fail before runtime execution.

Attention treats DP metadata transfer as a control-plane side effect. For a
single-stage capture it sends the padded capture shape before entering formal
CUDA Graph capture. For an ubatched capture, the native `UBatchRunner`
preparation hook attaches AFD metadata to the exact stage slices and sends
their layout before the graph body.

CUDA ModelRunnerV2 supports exactly two native microbatches at Attention
DP1 or DP > 1 and reuses the native full-graph manager. Its Attention wrapper observes
each capture descriptor at input preparation and publishes warmup/capture
control outside the graph. Two-stage preparation installs metadata on both
children and sends the complete layout before eager execution or graph replay.
Single-stage full replay bypasses context creation, so an instance-scoped
`run_fullgraph` hook publishes its padded shape; two-stage replay reuses the
already-published layout. Temporary symbols and state are restored in `finally`.

FFN uses the Attention payload's warmup/capture flags. It creates a shared
CUDA graph memory pool, uses `connector.control_plane` to update the owning
connector state before `torch.cuda.graph(...)`, captures only
model/data-plane work, and stores the graph by `make_ffn_graph_key()`. A
future payload replays only when `is_graph_replaying=true` and its key matches;
otherwise FFN executes eagerly.

### CUDA native ubatching

Native `UBatchRunner` owns input slicing, stage contexts, execution threads,
streams, capture/replay, and output merge. AFD attaches stage-local metadata
and publishes the complete stage layout before native execution. Padded token
sizes drive graph coordination while unpadded lengths retain transfer semantics.
Scoped factory and dispatch adapters enable the native path at Attention DP1
as well as DP > 1. AFD accepts exactly two native ubatches.

Qwen3.5/3.6 GDN DBO is unsupported; native hybrid/multimodal DBO validation
applies. Qwen3 MoE DBO remains supported. See the [runtime matrix](../../support.md#tested-runtime-matrix)
for tested configurations and known DeepSeek-V2-Lite DBO shutdown failures.

### CUDA profiling

Attention and FFN runners create separate optional `torch.profiler` instances.
They are controlled by `AFD_GPU_ATTENTION_PROFILER_*` and
`AFD_GPU_FFN_PROFILER_*` environment prefixes. Each runner advances its
profiler on execution and stops it during shutdown. `VLLM_TORCH_PROFILER_DIR`
is a fallback trace directory.

## NPU mechanisms

### NPU worker and runtime setup

NPU workers apply AFD-scoped vLLM-Ascend compatibility patches before
upstream construction. During device initialization they:

1. validate the selected Worker/role wiring and, on Attention, normalize
   Async CAM DBO;
2. apply the non-sequence-parallel all2all backend correction when needed;
3. admit the common MRV2/topology/execution contract, then additional features;
4. select the target AFD model config and configure DSpark draft/transport
   dimensions, updating both Worker and `VllmConfig` model references;
5. for Async CAM, check transport operators on both roles and A3/910C on FFN
   before calling `NPUWorker.init_device()` for device selection and FLA setup;
6. in `_init_workspace_and_model_runner`, use the AFD ubatch count and the
   native deferred workspace allocator, then construct the runner inside
   the runtime pool.

Attention retains native target and draft workspace lanes and initializes
static kernels for capture when enabled without NPUGraphEx. The native
worker releases that runtime on shutdown. FFN shares the connector-driven
executor between target and draft experts and skips Attention capture setup.

Config-based errors precede native device initialization; capability failures
precede workspace and weight loading. Later compute-operator/workspace failures
are still published through the existing FFN startup plan. Connector
initialization does not repeat the transport-op loader before Store publication.

The all-to-all correction selects `flashinfer_all2allv` when sequence
parallelism is disabled. Automatic worker selection receives the matching
upstream default-worker rewrite during config normalization; the worker-side
correction remains as a fallback for legacy explicit-worker launches.

### NPU forward context

Attention extends the upstream vLLM-Ascend forward flow and installs AFD data
in `ForwardContext.additional_kwargs`. FFN uses
`ascend_forward_context()` to create the minimal upstream context needed for
connector-driven MoE compute, including token counts and ACL graph runtime
mode when applicable.

`ascend_forward_context()` uses native
`set_forward_context()` plus vLLM-Ascend's MRV2 profile override. This places
Ascend-specific state, `model_instance`, and AFD metadata in
`additional_kwargs`, matching the proxy layout read by the V2 runtime.

For native ubatching, `NPUUBatchRunner._make_forward_contexts()` obtains
one context per stage from the parent, then calls
`current_platform.set_additional_forward_context()`. Each stage has its own
ubatch index for HCCL group selection and a separate MC2 mask when present.
Sequence-parallel intermediate tensors and DP token counts are sliced or
reassembled to match the upstream Ascend layout.

### NPU native ubatching and DBO

`NPUUBatchRunner` extends native MRV2 `UBatchRunner`. Native code owns child
slicing, threads, handoff, capture/replay and output merge. AFD supplies Ascend
child metadata builders, NPU stream/context scopes, model-specific transport
coordinates, and stage-local graph metadata. Native vLLM merges nested
auxiliary outputs.

`v1/worker/dbo.py` registers the model-side yield operation and dispatches to
the platform DBO implementation. Eager Async Attention uses native DBO at every
DP size, including DP1:
MRV2 reuses `NPUUBatchRunner` child preparation and output merge. Async children
are created with `dp_metadata=None` and establish local DP coordination scopes in their
threads. Before the next dispatch, a peer raw receive reclaims CAM's single
physical window; layout restoration, collectives and shared output stay with
the owner. DP1 has scoped factory/threshold adapters for upstream's DP1 early
returns. Native slicing owns request/token boundaries and distinguishes real
tokens from padding. FlashComm1
is Attention-local; without it, the CAM boundary shards replicated Attention
tokens and restores the FFN result with TP all-gather.

`NPUUBatchRunner` creates independent Ascend metadata builders per child and
keeps stable stage-owned block tables and RoPE buffers for graph capture and
replay. Stage block tables match the native KV cache group capacities.
Each child uses its own group-specific cache configuration, prefill
eligibility and query bounds. An empty eager child produces an empty
metadata map. Its forward context uses `None` to skip cache writes.
Its scoped input adapter applies native request truncation to
Ascend's exact CPU sequence lengths as well as the native upper bounds. Native
NPU contexts update both the NPU stream and vLLM's thread-local stream cache.
A failed child aborts the bounded startup barrier and wakes its peer; a failed
CAM transfer still requires restarting the A/F group. These host-side wakeups
cannot cancel a kernel already polling a device communication window.

Synchronous MRV2 CAMP2P applies group-wise token padding before eager input
preparation, including graph fallback. Padding follows strided FFN receiver
groups and also keeps Attention TP peers aligned.

### ACL Graph and NPU Graph

NPU Attention follows the upstream ACL graph dispatcher while adding AFD
metadata and, for synchronous CAMP2P, control-plane coordination. Native MRV2
owns single/two-stage graph descriptors, warmup/capture, persistent outputs and
replay. Synchronous CAMP2P publishes one matching FFN control
payload before each warmup, capture or live replay; Async CAM stages local
AFD metadata without sending DP control messages.

For MLA DBO full graphs, AFD passes the active Ascend `UpdatableGraph` to
both capture threads and tags each native task provider with its stage ID.
On replay the provider resolves the current metadata for its own stage.
Ascend owns the task events, workspace and update order.

With synchronous CAMP2P, the NPU V2 runner supports eager, `FULL`, and
`FULL_DECODE_ONLY`; Async CAM additionally admits DSV4 target native
`FULL` or `FULL_DECODE_ONLY`, with native mode resolution and no DBO. DSpark
draft may be eager or native Graph. Attention-local FlashComm1/SP and native PD
can remain enabled. Device qualification uses compilation mode 0.
Synchronous CAMP2P publishes descriptor-matched warmup/capture control outside
formal graph capture. Async CAM has no control plane and only stages local
AFD metadata. Both install an instance-scoped pre-replay hook because native
full replay creates no `ForwardContext`. Native `NPUUBatchRunner` owns
preparation, execution and merge for eager and graph DBO. Plain MLA graph DBO
requires `FULL_DECODE_ONLY`; SFA/DSA
accepted modes still require model-specific qualification.
Each child carries its actual stage ID for the opaque CAMP2P HCCL
group lookup. Async CAM enables eager native DBO at DP1; it has no separate
MoE stage pipeline. Async FFN FULL accepts eager Attention DBO; FFN stays
outside Attention's native DBO thread schedule.

The synchronous FFN runner owns a separate ACL graph cache keyed by stage token
counts and A/F topology. Warmup runs the eager FFN path. Formal capture updates
connector state through `connector.control_plane` before entering `torch.npu.graph(...)`,
so replay contains only model and data-plane operations. Replay additionally requires the control payload's
`is_graph_replaying=true`; an unknown key or eager payload executes eagerly.
Async CAM has no control plane and uses the separate complete-transaction
graph described in the [Async FFN runtime guide](../npu/async_ffn_runtime.md).

### Ascend native operators and packaging

`CAMP2pAFDConnector` uses plugin-owned A2E/E2A CANN operators. `setup.py`
builds the Ascend extension by default when `torch_npu`, Ascend environment
variables, or the default toolkit path identifies an Ascend environment.
`AFD_BUILD_ASCEND_OPS` explicitly enables or disables that selection, and
`AFD_SKIP_ACLNN_BUILD=1` skips the preceding ACLNN vendor build when the
artifacts already exist.

On A5, `csrc/npu/pybind/a2e_mxfp8.h` extends the Torch A2E operator
with optional scale and mode arguments. Mode 4 carries the E4M3 activation
bytes followed by the E8M0 scale bytes in one MTE copy region. If their
combined width per token is odd, the binding appends one padding byte per
token at the end of the buffer. The 16-bit storage view preserves every bit.
The routing tensors, ACLNN signature and CANN kernel are unchanged. Mode 0
retains its five outputs. Mode 4 returns the scale as its sixth output.
For paired ranks the CANN host shape uses the batch size directly, matching
the Torch allocation. The extension reports planar layout ID `0x104`
(revision 1, mode 4). The startup verdict for mode 4 uses this ID for
success so a legacy peer expecting `1` also rejects a mixed deployment.
The verdict covers the A5 window at the largest published Attention batch,
including the rank offset and the BF16 return.

The build performs the CANN vendor build under `csrc/npu`, builds the PyTorch
CMake extension, and packages `_cann_ops_custom`. Loading remains lazy:
`ensure_cam_p2p_ops_available()` updates the vendor/library environment, imports
`afd_plugin._C_ascend`, and verifies `torch.ops.afd_ascend.a2e/e2a` only when
the connector initializes. The package can therefore be imported without the
NPU extension, but the CAMP2P data path cannot run without it.

`CAMAsyncAFDConnector` loads the same AFD extension and additionally requires
the four compact dispatch and combine operators built for Ascend 910C.
Attention owns shared experts and FFN owns routed experts.
See [the routed-only guide](../npu/cam_async_routed_ops.md) for metadata
and window lifetime contracts. Device validation remains necessary for each
target topology.

For Async CAM `HCCL_BUFFSIZE` and `hccl_buffer_size` window alignment, see
[communication window configuration](../npu/cam_async_routed_ops.md#communication-window-configuration).

`CAMAsyncMegaAFDConnector` loads the Ascend 950 extension and AFD OPP
together. The [Mega build](../../../csrc/npu/README.md) resolves the MC2
and quantization headers inside the selected SDK, including the split
header directories in CANN 9.3. Rebuild both components when changing the
device-side window protocol.

### NPU profiling

Attention and FFN use independent optional `torch_npu.profiler` instances,
controlled by `AFD_NPU_ATTENTION_PROFILER_*` and
`AFD_NPU_FFN_PROFILER_*`. The helper configures CPU/NPU activities, Level 2
experimental output, role-specific defaults, optional stacks/modules, and a
TensorBoard trace handler. Runners step the profiler on execution and stop it
during shutdown.

## Failure and cleanup boundaries

Unsupported graph, ubatch, async, gate, or quantization combinations fail in
configuration/worker/runner initialization. Missing native operators fail at
connector initialization rather than package import. Device graph caches and
profilers are runner-owned; process groups and communication handles are
connector-owned; workspace/device teardown remains upstream-owned after the
AFD role releases its resources.

## Candidate invariants

The following RFC candidate is non-normative while this document is draft:

- `PLAT-INV-001`: CUDA and Ascend AFD classes do not inherit from each other;
  platform extensions use matching upstream classes, while
  `GPUFFNModelRunner` remains a plugin-owned minimal runner.

No cross-connector graph invariant is recorded until evidence is verified on
both platforms.

## Upstream relationship and validation requirements

Both platforms use the pinned vLLM release. Ascend additionally requires
the exact [vLLM-Ascend source revision](../../installation.md#ascend-npu-installation)
from the image build. Build, graph, profiler and native-op changes require
the matching unit and hardware E2E paths listed above.

## Limitations and open issues

The canonical CUDA/Ascend versus GPU/NPU terminology remains unresolved.
This document uses CUDA/Ascend for backend
mechanisms and preserves GPU/NPU where it appears in public names, environment
variables, or test markers. See
[#129](https://github.com/vllm-project/afd-plugin/issues/129).

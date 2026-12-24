---
title: Compatibility and patches
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths:
  - "afd_plugin/compat/__init__.py"
  - "afd_plugin/compat/vllm.py"
  - "afd_plugin/compat/npu/__init__.py"
  - "afd_plugin/compat/npu/feature_validation.py"
  - "afd_plugin/compat/npu/routing_ids.py"
  - "afd_plugin/compat/npu/runtime.py"
  - "afd_plugin/compat/npu/runtime_config.py"
  - "afd_plugin/compat/patches/**/*.py"
related_code_paths:
  - "afd_plugin/__init__.py"
  - "afd_plugin/v1/worker/**"
  - "AGENTS.md"
depends_on:
  - "plugin_boundary.md"
validation_paths:
  - "tests/unit/compat/**"
  - "tests/unit/package/test_package.py"
  - "tests/unit/v1/worker/test_runtime_classpaths.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_npu_runtime.py"
upstream_refs:
  - "GPU: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM vllm.v1.engine.core.EngineCore and EngineCoreProc"
  - "vLLM vllm.v1.engine.core_client.DPAsyncMPClient"
  - "vLLM vllm.forward_context.set_forward_context"
  - "vLLM vllm.engine.arg_utils.EngineArgs and vllm.config.VllmConfig"
  - "vLLM vllm.v1.worker.gpu.model_runner.GPUModelRunner"
  - "vLLM-Ascend platform and fused-MoE symbols referenced by NPU patches"
verified_platform_refs:
  - "CPU/runtime compatibility tests in tests/unit/compat"
  - "Ascend patch evidence in NPU unit and E2E paths"
related_issues:
  - "#86"
  - "#129"
last_reviewed: 2026-11-09
---

# Compatibility and patches

## Purpose and boundary

This document owns supported vLLM compatibility, compatibility adapters,
monkey-patch boundaries, upstream deltas, validation, and patch removal or
upstream plans. Backend mechanisms that do not alter upstream behavior belong
to [execution platforms](execution_platforms.md).

## Ownership and dependency direction

Compatibility code consumes the common plugin boundary and adapts pinned
upstream behavior for AFD roles. Role modules may rely on those adaptations;
patch modules must not become a general home for AFD-owned functionality.

## Supported upstream boundary

Worker admission placement is owned by
[plugin boundary](plugin_boundary.md#validation-ownership).
[`compat/vllm.py`](../../../afd_plugin/compat/vllm.py) checks the pinned vLLM
release declared in [installation](../../installation.md) (accepting dev
suffixes); strict calls raise on mismatch, while plugin registration checks
with `strict=False` and logs a warning. See the
[runtime matrix](../../support.md#tested-runtime-matrix) for hardware
validation scope and
[Ascend installation](../../installation.md#ascend-npu-installation) for the
pinned vLLM-Ascend commit and container image.

## Implementation evidence

| Area | Source | Focused validation |
| --- | --- | --- |
| Version policy | [`compat/vllm.py`](../../../afd_plugin/compat/vllm.py) | [`test_vllm.py`](../../../tests/unit/compat/test_vllm.py) |
| Core vLLM patches | [`compat/patches/`](../../../afd_plugin/compat/patches) | [`tests/unit/compat/patches/`](../../../tests/unit/compat/patches) |
| CUDA benchmark routing | [`model_executor/routing_simulator.py`](../../../afd_plugin/model_executor/routing_simulator.py) | [`test_routing_simulator.py`](../../../tests/unit/model_executor/test_routing_simulator.py) |
| NPU adapters | [`compat/npu/`](../../../afd_plugin/compat/npu) | [`test_runtime.py`](../../../tests/unit/compat/test_runtime.py), [`test_ascend_ops.py`](../../../tests/unit/compat/test_ascend_ops.py) |
| NPU routing-ID balancing | [`compat/npu/routing_ids.py`](../../../afd_plugin/compat/npu/routing_ids.py) | [`test_routing_ids.py`](../../../tests/unit/compat/npu/test_routing_ids.py), using the shared [`routing_ids_op.py` fixture](../../../tests/unit/fakes/routing_ids_op.py) |
| NPU patch paths | [`compat/patches/npu/`](../../../afd_plugin/compat/patches/npu) | [`test_npu_runtime.py`](../../../tests/unit/v1/worker/test_npu_runtime.py) |
| CUDA native V2 DBO preparation | [`gpu_mrv2_ubatching.py`](../../../afd_plugin/compat/patches/gpu_mrv2_ubatching.py) | [`test_gpu_mrv2_ubatching.py`](../../../tests/unit/compat/patches/test_gpu_mrv2_ubatching.py) |

## Patch application lifecycle

The vLLM plugin entry point applies compatibility in this order:

1. perform the non-strict vLLM version check;
2. import `async_dp_engine`, `async_dp_forward_context`, `config_validation`,
   and `engine_core` in one best-effort block;
3. register the plugin-owned CUDA benchmark routing strategy as a required
   step;
4. register the plugin-owned DBO yield operator in a best-effort block;
5. register model mappings, which is required for registration to complete.

After Ascend platform initialization, AFD config normalization installs the
Ascend config factory and platform-config wrapper. The factory keeps the AFD
namespace out of native constructor arguments without changing the shared
source mapping. Synchronous Attention and FFN DP child entry points install
that factory before Ascend validates their config; async Attention keeps its
AFD engine entry point. NPU worker startup verifies those config patches and
installs the MLA graph resolver. CUDA-only plugin registration does not import
vLLM-Ascend.

To force-balance FFN-side experts, configure vLLM-Ascend's native
`additional_config.enable_force_eplb`. The native policy cycles through all
local routed experts. The Attention-side Async CAM `AFD_FORCE_BALANCED_TOPK_IDS`
switch is a separate AFD routing path.

Python module import provides process-level one-time execution in the ordinary
path. Some patches also preserve originals or set explicit sentinels, but this
is not consistent across the inventory. There is no transaction or rollback:
because core patch imports share one `try`, a failure can leave earlier patches
installed and later ones skipped. Registration logs these failures at debug
level and continues to model registration.

## Monkey-patch inventory

Every row describes current pinned behavior. `Guard` is the patch's own guard,
not the package dependency policy.

| Patch and upstream symbols | AFD delta and non-AFD path | Application, guard, and idempotence | Validation | Removal or upstream plan |
| --- | --- | --- | --- | --- |
| [`async_dp_engine.py`](../../../afd_plugin/compat/patches/async_dp_engine.py): `EngineCoreProc.run_engine_core` and `vllm.v1.engine.utils.launch_core_engines` with its imported aliases | Async-DP Attention selects regular `EngineCoreProc`. The copied launch disables DP wave coordination for AFD async Attention and retains coordinator statistics. The request client uses upstream behavior. | Imported by `register_afd`; the installer keeps the target/dev guard. Its plugin-owned process target reapplies the engine-core loop in spawn children, and the Ascend late re-apply is scoped to AFD async Attention so vLLM-Ascend's own `run_engine_core` wrap is overridden only there. | [`test_async_dp_engine.py`](../../../tests/unit/compat/patches/test_async_dp_engine.py) covers async-DP Attention process selection, non-AFD MoE DP preservation, wave-coordination gating, target-version isolation, backend-override rebinding, and reload idempotence. | Remove when vLLM exposes role-selectable async-DP engine scheduling and wave policy. |
| [`async_dp_forward_context.py`](../../../afd_plugin/compat/patches/async_dp_forward_context.py): `vllm.forward_context.set_forward_context` plus already-imported worker aliases | Skips native `DPMetadata` construction/coordination only for AFD async-DP; otherwise uses the copied upstream flow. | Imported by `register_afd`; same target/dev/unknown guard. Rebinds known already-imported aliases so callers do not retain the old function. | [`test_async_dp_forward_context.py`](../../../tests/unit/compat/patches/test_async_dp_forward_context.py) covers async skip and non-async coordination. | Remove when vLLM supports a per-engine-role opt-out from native MoE DP metadata coordination. |
| [`config_validation.py`](../../../afd_plugin/compat/patches/config_validation.py): `EngineArgs.create_engine_config`, `VllmConfig.__post_init__` | For AFD-owned ubatching with a non-DeepEP backend, temporarily presents `deepep_low_latency` during upstream validation and restores the configured backend. After upstream platform normalization, maps an initial `worker_cls="auto"` to the role-specific CUDA or standard Ascend AFD worker. Native hybrid/multimodal DBO rejection remains intact, including Qwen3.5/3.6 GDN models. | Imported by `register_afd`; accepts the target version, development versions, or missing version metadata. Saves originals on upstream modules under AFD-specific attributes before installing wrappers. Explicit worker paths and non-AFD configs are not remapped. | [`test_config_validation.py`](../../../tests/unit/compat/patches/test_config_validation.py) covers backend relaxation, four role/platform mappings, explicit and non-AFD preservation, repeated validation, unsupported platforms, and dev versions. | Remove the backend branch when upstream validation distinguishes plugin-owned ubatching; remove worker mapping when vLLM offers plugin-owned role-aware worker selection. |
| [`engine_core.py`](../../../afd_plugin/compat/patches/engine_core.py): `EngineCore.__init__`, `_initialize_kv_caches`, `shutdown`; `EngineCoreProc.run_busy_loop`; `DPEngineCoreProc.run_busy_loop` | AFD FFN becomes a connector daemon: construct executor, skip scheduler/KV setup, return an empty KV-shaped result on late paths, start/monitor/stop the FFN worker loop, and use FFN-safe shutdown. Non-FFN branches copy pinned upstream behavior. | Imported by `register_afd`; Installs under the target/dev compatibility check (also permitting missing version metadata); no saved-original sentinel. Direct class assignment remains tied to the pinned upstream implementation. | [`test_engine_core.py`](../../../tests/unit/compat/patches/test_engine_core.py) covers FFN initialization, non-FFN behavior, and daemon start/stop; role runtime tests cover error propagation. | Remove when vLLM offers a headless connector-daemon engine lifecycle or an executor mode that does not require scheduler/KV ownership. |
| [`npu/v41_dbo.py`](../../../afd_plugin/compat/patches/npu/v41_dbo.py) | Keep native Engram validation on each eligible V4.1 stage and preserve unrelated DBO conflicts. Retire idle readers before engine close and drain active clients first. | The NPU plugin installs both config checks before config construction. The per-instance shutdown patch covers the V4.1 DBO opt-in and native V4.1 CAM V2 peers in PA-only or mixed deployments, including peers with DBO off. Other clients retain native shutdown order. | [Config and shutdown tests](../../../tests/unit/compat/patches/npu/test_v41_dbo.py) and [stage isolation tests](../../../tests/unit/model_executor/models/npu/test_v41_microbatch.py) | Remove the checks when upstream accepts plugin-managed Engram batches. Remove the shutdown wrapper when upstream handles idle readers. |
| [`npu/engram_uva.py`](../../../afd_plugin/compat/patches/npu/engram_uva.py) | Register complete host table chunks and resolve each device address independently. | Scope both buffer factories to the V4.1 Attention model constructor with a nonzero registration cap. Restore the original bindings on exit, including failure. | [Registration and retry tests](../../../tests/unit/compat/patches/npu/test_engram_uva.py) | Remove when native private and DP-shared host buffers support segmented registration. |
| [`npu/ascend_platform.py`](../../../afd_plugin/compat/patches/npu/ascend_platform.py): `NPUPlatform.check_and_update_config` | Snapshots AFD DBO state, runs upstream normalization, and restores configured `enable_dbo`, `ubatch_size`, and `all2all_backend` in `finally`; non-AFD behavior is unchanged. | Installed through the config facade during AFD NPU normalization and verified again by the worker runtime facade; no version guard. Saves the original on the class and uses a class sentinel. The runtime facade caches success only after the wrapper is installed, so an early missing vLLM-Ascend import remains retryable. | [`test_runtime.py`](../../../tests/unit/compat/test_runtime.py) and [`test_npu_runtime.py`](../../../tests/unit/v1/worker/test_npu_runtime.py). | Remove when vLLM-Ascend recognizes plugin-owned DBO workers or no longer clears these fields. |
| [`npu/ascend_config.py`](../../../afd_plugin/compat/patches/npu/ascend_config.py): `vllm_ascend.ascend_config.init_ascend_config`, loaded factory aliases, and the AFD DP child entry point | Excludes the AFD namespace from native constructor arguments; preserves config identity, validation, singleton publication, and cache refresh. DP children install the factory before native Ascend initialization. | Installed by the NPU config facade; rebinds already-loaded aliases. The DP entry point is selected only for AFD synchronous Attention or FFN. | [`test_ascend_config_lifecycle.py`](../../../tests/unit/compat/npu/test_ascend_config_lifecycle.py), [`test_ascend_engine_core_binding.py`](../../../tests/unit/compat/npu/test_ascend_engine_core_binding.py). | Remove when Ascend accepts plugin namespaces and loads general plugins before config validation in every DP child. |
| [`v1/worker/npu/mla_graph.py`](../../../afd_plugin/v1/worker/npu/mla_graph.py): `UpdatableGraph.register_task` and `ModelAclGraphManager._updatable_graph_replay` | Capture tags each native provider with its ubatch ID. Replay supplies live per-ubatch Attention metadata to native task resolution. Ascend owns task handles, events, workspaces, and update order. | Bind the active graph instance during capture and the graph manager instance during replay. Each scope restores the prior method binding on exit. | [`test_npu_mla_graph.py`](../../../tests/unit/v1/worker/test_npu_mla_graph.py) covers equal-shape ubatches and restoration after a replay error. [Lite Graph + DBO E2E](../../../tests/npu/README.md) checks live two-stage replays on each A/F rank. | Remove when native capture and replay accept ubatch IDs and separate per-ubatch metadata. |
| [`npu/mrv2_ubatching.py`](../../../afd_plugin/compat/patches/npu/mrv2_ubatching.py): native ubatch factory, dispatch, child DP metadata, input slicing, context and stream aliases | Builds `NPUUBatchRunner`, enables Async CAM DBO at DP1, omits Async child DP coordination, applies native truncation to Ascend CPU sequence lengths, preserves model-specific PP slices, and provides NPU stream/failure handling during eager and capture. Native MRV2 owns execution and graph lifecycle. | Scoped to AFD initialization, preparation or execution; every replaced alias is restored in `finally`. The scope temporarily changes module symbols, so it is not an independent concurrent-runner API. | [`test_npu_model_runner_v2.py`](../../../tests/unit/v1/worker/test_npu_model_runner_v2.py), [`test_async_cam_dbo.py`](../../../tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py), [`test_mrv2_dbo.py`](../../../tests/npu/test_mrv2_dbo.py). | Remove when native vLLM/Ascend supports NPU child builders and streams, optional child DP metadata, DP1 DBO and peer cancellation. |

### Experimental V4.1 Engram microbatching on Ascend

#### CAM V2 prefill with native FFN

The [V4.1 PA recipe](../../../recipe/npu/CAMAsyncAFDConnector/deepseek_v41_flash/README.md)
enables two eager stages with `--enable-dbo` and DP-shared host Engram.
For mixed PA and DA, the placement check derives PA's local size from the
prefill source mask. Each stage runs native single-batch validation and
owns its replay state. The parent prepares Engram once per step using the
original request boundaries. The stages consume disjoint views of the
result. DA and the shared FFN retain their own scheduling.

#### Persistent MegaFFN Attention

Keep vLLM at `62d4bc3c` and vLLM-Ascend at `7dcdb690`. Include `afd` in
`VLLM_PLUGINS` before startup. On the Attention side set `P2_V41_DBO=1`
and pass `--enable-dbo --ubatch-size 2 --enforce-eager`. The opt-in covers
text-only V4.1 with Engram and persistent Async CAM MegaFFN with Attention
routing and `dynamicQuant=0`. The model supplies the layer count, Engram layer
IDs and routed expert count. Use one Attention rank per DP replica (TP=1),
with PP, PCP and DCP set to 1. The FFN rank count must divide the routed
expert count. Keep prefix caching, prompt embeddings and decoder replay disabled.

Each asynchronous Attention rank needs a complete private Engram table so a
lookup never waits for an idle DP peer. Budget for one copy per Attention
rank in HBM or, for standalone DBO with private CPU offload, in host memory.
With eager DSpark, the FFN rank count must also divide the draft expert
count and multi-rank Attention requires HBM tables.

For HBM storage, pass
`--engram-config '{"cpu_offload":false,"dp_shared_memory":false}'` to both
roles. Budget HBM on the Attention rank for the entire table and allow host
memory for checkpoint loading. Disk offload is unsupported.

The parent prepares one lookup and mask. Each child uses its own token
views, RoPE and sparse indices. The FFN side stays on its normal path.
Existing guards still reject unsupported combinations.

#### Optional V4.1 DBO decode graphs

On the Attention worker, opt into [piecewise NPUGraph
replay](../../../afd_plugin/model_executor/models/npu/v41_decode_graph.py)
to reduce repeated host submissions. Keep the V4.1 Engram requirements
above. Enable MRV2 with `VLLM_USE_V2_MODEL_RUNNER=1`, set
`P2_V41_DBO=1 AFD_V41_DBO_GRAPH=1` and pass
`--enforce-eager --enable-dbo --ubatch-size 2 --dbo-decode-token-threshold 2`
and `--no-enable-prefix-caching`. Merge
`"multistream_dsv4_dsa_overlap": false` into the **top level** of the
existing `--additional-config` JSON alongside `afd`. Ascend `7dcdb690`
defaults to true. Both model and runner check the resolved Ascend setting
used by DSA and leave it unchanged. A rejected opt-in logs the reason once.
Unset `AFD_V41_DBO_GRAPH` and restart the worker to restore default eager
execution. Keep all other settings fixed for a comparison.

Use A5, standalone 1A1F, DP1, TP1, private Engram, inline A5 packed-cache
builders and SWA/C2 attention. Disable sequence-parallel MoE, speculative
decoding (including DSpark), LoRA and KV transfer. Only two unpadded,
non-dummy one-token decode requests split 1+1 are eligible. Each sequence
length must be at least two. Prefill, mixed batches, profiling dry runs
and unsupported layouts stay on the original path.

##### Ownership and ordering

- Each runner child warms up eagerly and owns one metadata graph and one
  prefix graph per layer. Three layers give two plus six graphs. The runner
  holds their static inputs, outputs and source views until teardown.
  Metadata replay updates device lengths, positions, RoPE, slots, block
  tables and plans. The host refreshes CPU fields and compression bounds.
  Inline builders own their scratch for the stage lifetime. The runner
  initializes C2 source RoPE when it creates each stage's builders.
- Each prefix copies current hidden states, delayed mix and IDs, then runs
  attention HCPre, norm, DSA including KV writes, HCPost, FFN HCPre, norm
  and routing. The parent Engram lookup, routing balance, expert dispatch,
  combine and final HCPost stay outside capture. The FFN mix passes to the
  next layer. Model parameters and topology must stay fixed for the worker
  lifetime. Restart after a weight or topology change.
- Each child has a dedicated **capture** stream. The parent submits metadata
  replay on its current stream. Native `UBatchRunner.begin_capturable_run`
  passes one compute stream to both children. `NPUUBatchContext` restores
  it on entry and after handoff. Prefix copies and replay require that
  same stream, so they follow metadata and previous readers in stream order.
  The two children have separate storage and share compute submission.
  DSA still joins auxiliary indexer work with events.
- Async CAM records input readiness on the producer stream. DispatchSend
  waits on the send stream and records `sent`. The receive hook enqueues
  CombineRecv on the current stream after the send dependency. The single
  window gates the next send on the prior return. Cross-stream reads keep
  the original stream wait and output lifetime tracking. No new stream
  synchronization is added to steady replay.

##### Fallback and first capture

Before capture, a change of input storage, stream or builder starts another
eager warmup for that child. Capture requires a second eligible step with
the same bindings. Once captured, a change selects eager execution until
the original bindings return.

Before metadata replay the runner verifies each layer still refers to its
captured metadata object. It checks device addresses, shapes, strides,
dtypes and devices and refreshes CPU fields once per distinct object.
This includes the SWA cosine and sine tensors behind each RoPE proxy.
A replacement requires a fresh eager build for the current positions
before attention can read the replacement. The prefix still checks stage,
stream, layer RoPE, local and source caches (including index scales and
folded keys), C2 state, TopK, candidates and lengths. Changing tensor
contents in place is expected. A binding mismatch selects eager execution
before the affected graph runs. It does not trigger recapture. An exception
during capture, replay or expert dispatch propagates through the native
DBO failure path. Never retry the layer after a possible KV write or send.
Restart the worker group after a failed transaction.

First capture is on the request path. In `torch_npu 2.10.0.post7`,
`npu/graphs.py:graph.__enter__` synchronizes the device and calls
`empty_cache()` once per capture, with optional GC. Capturing eight graphs
can therefore stall the peer and incurs eight such calls. Keep the official
capture contexts intact. Record first capture separately from warm replay.

##### Validation still required on the revised code

CPU tests cover eligibility, warmup rebinding, shared metadata remapping,
RoPE fallback, router handoff and failure propagation. Run
`python3 -m pytest tests/npu/test_mrv2_graph_inputs.py -k v41`
on an allocated device for the [storage test](../../../tests/npu/test_mrv2_graph_inputs.py).
Then compare both token streams and CAM transactions on real three-layer
1A1F with graphs off/on, alternating mixed and pure decode across lengths
127/128/129. Trace capture and actual replay stream IDs, producer/consumer
events and eight replays per eligible warm step. Check clean shutdown and
device release. Measure steady performance separately with tracing off.

The optional `P2_ENGRAM_REGISTER_MIB=4096` setting works independently of
DBO. Private host buffers round down to a whole number of gather chunks.
Shared host buffers register one gather chunk per mapping on each rank.
Leaving the setting unset or zero keeps native allocation. The persistent
MegaFFN DBO path described here requires private tables. Native CAM V2 PA
DBO uses the DP-shared CPU allocation described above.

## Temporary CUDA DeepSeek-V4 DBO fixes

[`gpu_deepseek_v4_dbo.py`](../../../afd_plugin/compat/patches/gpu_deepseek_v4_dbo.py)
records the pinned source, four workarounds, upstream PRs and removal conditions.
The CUDA runner scopes input/indexer preparation and reserves workspace before
profiling; on Attention, each V4 layer uses an AFD subclass of the selected
attention class that applies the padding guard. Instance bindings are restored
on exit. Regressions live in
[`test_gpu_deepseek_v4_dbo.py`](../../../tests/unit/compat/patches/test_gpu_deepseek_v4_dbo.py)
and [`test_model_runner_v2.py`](../../../tests/unit/v1/worker/test_model_runner_v2.py).

## Non-patch compatibility adapters

These modules adapt upstream behavior without replacing a global symbol:

| Adapter | Current purpose |
| --- | --- |
| [`model_executor/routing_simulator.py`](../../../afd_plugin/model_executor/routing_simulator.py) | Registers the opt-in `afd_balanced` strategy through vLLM's public `RoutingSimulator` interface. Select it with `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=afd_balanced`; `AFD_BENCHMARK_FORCE_LB_TOPN_PER_RANK` optionally limits each rank's expert pool. It provides deterministic source-rank phases and normalized weights for controlled CUDA performance tests without replacing router internals. EPLB remains outside the validated scope. |
| [`compat/npu/runtime_config.py`](../../../afd_plugin/compat/npu/runtime_config.py) | Preserves model SP while applying the non-SP backend fallback; normalizes Async CAM native ubatching to Attention DBO, checks thresholds, and derives model/PP tensor layout and active ubatch count. |
| [`compat/npu/feature_validation.py`](../../../afd_plugin/compat/npu/feature_validation.py) | Runs after common Worker admission; parses connector extras and checks additional DSV4/DSpark, quantization, plain MLA graph, topology and capacity restrictions. |
| [`compat/npu/routing_ids.py`](../../../afd_plugin/compat/npu/routing_ids.py) | Registers the opaque `afd_balance_routing_ids_` custom op. It reads Ascend's live profile flag inside the op and balances logical expert IDs in place during profiling or when forced. NPU worker construction registers it before the first Attention-side gate; standalone scripts must import the module after device initialization and before using the op. |
| [`compat/npu/forward_context.py`](../../../afd_plugin/compat/npu/forward_context.py) | Uses native `set_forward_context` and the Ascend MRV2 profile override for connector-driven FFN compute, installing AFD metadata and the model instance in `additional_kwargs`. |
| [`compat/npu/ops.py`](../../../afd_plugin/compat/npu/ops.py) | Discovers plugin-owned CAMP2P and routed-only async CAM operators with explicit missing-runtime errors; operator build/runtime ownership is documented in [execution platforms](execution_platforms.md). |

Several scoped upstream adaptations live with their semantic owners rather
than this patch directory. Model dummy runs and V2 execution temporarily wrap
`create_forward_context`; V2 graph capture temporarily wraps native input
preparation; and full-graph replay installs an instance-local manager hook.
CUDA workers select AFD runners through the native `_make_model_runner` factory.
Every scope restores symbols and runner state in `finally`. Connector process
groups also call private PyTorch/vLLM helpers as described in
[connector contracts](connector_contracts.md). All of these seams must be
included in an upstream upgrade audit even though they are not process-global
import-time patches.

The NPU V2 runner additionally scopes `_use_camp2p_dp_padding()` around native
dispatch for many-to-one CAMP2P: eager and graph-fallback token counts are
padded consistently within FFN receiver groups before input preparation.
It delegates graph selection and DP agreement to the pinned native function.
Replace this seam when upstream exposes a pre-input padding callback.

Async-DP queue statistics are a separate audit boundary. Current AFD selects
ordinary `EngineCoreProc`, retains the native coordinator/stat channels, and
disables wave coordination. Existing DPLB tests exercise native routing with
supplied counts;
they do not prove end-to-end publication from a running async Attention
scheduler. Audit the applicable pinned publisher path before adding another
queue-statistics patch.

## Patch review and refresh procedure

For every new patch or upstream upgrade, reviewers must:

1. identify the exact upstream file, symbol, version/tag, and signature;
2. confirm that the patch targets the owning upstream layer rather than hiding
   AFD-owned behavior in a convenient global hook;
3. copy the pinned upstream function when feasible and mark only AFD deltas
   with `# ### PATCH START` / `# ### PATCH END`;
4. document any original-function delegation exception immediately above the
   function;
5. test both the selected AFD branch and the non-AFD/upstream branch, including
   initialization, failure, shutdown, and idempotence where relevant;
6. assess hot-path, graph/compile, memory, and distributed-lifecycle impact;
7. record an upstream contribution or concrete removal condition.

When the pinned upstream version changes, copied bodies must be refreshed from
that version before reapplying marked AFD deltas. Passing unit tests against a
different signature is not sufficient compatibility evidence.

## Failure visibility and resource ownership

- Patch modules own symbol replacement only; the patched engine or connector
  continues to own its runtime resources.
- Patch import errors are currently best effort at plugin startup and may be
  visible only in debug logs. Runtime paths must therefore fail explicitly if
  a required adaptation is absent rather than silently serving incorrect
  results.
- Copied non-AFD branches are intended to preserve pinned upstream behavior;
  they still require regression tests because global replacement affects every
  process that loads the plugin.
- A patch that saves an original callable must never overwrite that saved
  original with its own wrapper on reload.
- Patch removal requires deleting registration/application code and focused
  tests only after the replacement upstream behavior is part of the supported
  pinned stack.

## Candidate invariants

The following RFC candidates are non-normative while this document is draft:

- `PATCH-INV-001`: new or modified patches follow `AGENTS.md`, including
  upstream context, marked AFD deltas, validation, and a removal or upstream
  plan.
- `PATCH-INV-002`: a global patch preserves the pinned non-AFD path and has a
  focused regression test for it.
- `PATCH-INV-003`: unsupported upstream versions are not treated as supported
  merely because best-effort registration continued.
- `PATCH-INV-004`: patch initialization is idempotent or explicitly guarded,
  and partial application is observable before the affected runtime executes.

## Upstream relationship and validation requirements

Patch signatures and copied code must match their pinned upstream symbols.
Every modification requires focused tests for AFD and non-AFD behavior plus
the architectural review required by `AGENTS.md`. Version guard changes also
require package compatibility tests. Ascend patch refreshes require an exact
vLLM-Ascend source reference and the NPU unit/E2E evidence for the affected
path.

## Limitations and open issues

The inventory covers current production patch files, but the document remains
**draft** because:

- `engine_core` has a target/dev version check but no saved-original
  idempotence sentinel; scoped native DBO adapters rely on pinned private APIs;
- best-effort grouped imports can produce a partially applied patch set;
- the exact vLLM-Ascend source commit is documented but not pinned as package metadata;
- owners have not approved the candidate invariants as normative contracts.

Runtime refactor decisions in
[#86](https://github.com/vllm-project/afd-plugin/issues/86) may remove or relocate
patches. The documentation RFC remains tracked by
[#129](https://github.com/vllm-project/afd-plugin/issues/129).

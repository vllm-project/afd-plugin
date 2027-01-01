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
  - "afd_plugin/compat/vllm_backport.py"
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
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "vLLM vllm.v1.engine.core.EngineCore and EngineCoreProc"
  - "vLLM vllm.v1.engine.core_client.DPAsyncMPClient"
  - "vLLM vllm.forward_context.set_forward_context"
  - "vLLM vllm.engine.arg_utils.EngineArgs and vllm.config.VllmConfig"
  - "vLLM vllm.v1.worker.gpu.model_runner.GPUModelRunner"
  - "vLLM-Ascend platform and fused-MoE symbols referenced by NPU patches"
verified_platform_refs:
  - "CPU/runtime compatibility tests in tests/unit/compat"
  - "Ascend 950DT: shared and Ascend signature tests, V2-Lite and V4-Flash E2E at 401ef2544977"
related_issues:
  - "#86"
  - "#129"
last_reviewed: 2027-01-01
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
| vLLM source backports | [`compat/vllm_backport.py`](../../../afd_plugin/compat/vllm_backport.py) | [`test_vllm_backport.py`](../../../tests/unit/compat/test_vllm_backport.py) |
| Core vLLM patches | [`compat/patches/`](../../../afd_plugin/compat/patches) | [`tests/unit/compat/patches/`](../../../tests/unit/compat/patches) |
| CUDA benchmark routing | [`model_executor/routing_simulator.py`](../../../afd_plugin/model_executor/routing_simulator.py) | [`test_routing_simulator.py`](../../../tests/unit/model_executor/test_routing_simulator.py) |
| NPU adapters | [`compat/npu/`](../../../afd_plugin/compat/npu) | [`test_runtime.py`](../../../tests/unit/compat/test_runtime.py), [`test_ascend_ops.py`](../../../tests/unit/compat/test_ascend_ops.py) |
| NPU routing-ID balancing | [`compat/npu/routing_ids.py`](../../../afd_plugin/compat/npu/routing_ids.py) | [`test_routing_ids.py`](../../../tests/unit/compat/npu/test_routing_ids.py), using the shared [`routing_ids_op.py` fixture](../../../tests/unit/fakes/routing_ids_op.py) |
| NPU patch paths | [`compat/patches/npu/`](../../../afd_plugin/compat/patches/npu) | [`test_npu_runtime.py`](../../../tests/unit/v1/worker/test_npu_runtime.py) |
| CUDA native V2 DBO preparation | [`gpu_mrv2_ubatching.py`](../../../afd_plugin/compat/patches/gpu_mrv2_ubatching.py) | [`test_gpu_mrv2_ubatching.py`](../../../tests/unit/compat/patches/test_gpu_mrv2_ubatching.py) |

## Patch application lifecycle

The [registration lifecycle](plugin_boundary.md#registration-lifecycle)
publishes the available A5 vendor before resolving the platform. The shared
best-effort block imports `async_dp_engine` and `async_dp_forward_context`
only on NPU, then `config_validation` and `engine_core` on both platforms.
After the routing strategy and DBO yield registration steps, NPU requires
the Ascend config factory **before** model registration. An error installing
the factory propagates. Early installation covers direct scheduler calls
and already imported aliases.

AFD NPU configuration rechecks the factory and installs the platform
wrapper. The factory excludes `afd` from the native constructor while
keeping the original mapping. Synchronous Attention and FFN DP children
install the factory before native config validation. Async Attention keeps
its own engine entry point. Worker startup registers the routing ID op and
rechecks the config patches. The ubatch runner scopes MLA task resolution
to the active graph or manager instance during capture and replay.

For synthetic FFN routing in performance tests, configure vLLM-Ascend's
native `additional_config.enable_force_eplb`. By default it distributes
routes across EP ranks. `force_eplb_peak_to_mean` can request a skewed
distribution. CAM Attention gates use the same Ascend generator with
the connector's FFN count and Attention source rank. The remote proxy
has no local expert group. Each microbatch reuses its own route tables.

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
| [`async_dp_engine.py`](../../../afd_plugin/compat/patches/async_dp_engine.py): `EngineCoreProc.run_engine_core` and `vllm.v1.engine.utils.launch_core_engines` with its imported aliases | The pinned vLLM copies select `EngineCoreProc` for async-DP Attention and disable wave coordination while retaining coordinator statistics. They leave `DPEngineCoreProc` available for late Ascend subclasses. DP1, non-MoE and ordinary DP launches retain upstream selection. | On NPU, `register_afd` installs the launch aliases under the target/dev guard and preserves any existing backend process entry point. Only async Attention rebinds the process target after Ascend configuration. | [`test_async_dp_engine.py`](../../../tests/unit/compat/patches/test_async_dp_engine.py) covers both registration orders, late subclassing, engine selection, overlapping launches, coordinator statistics and store lifetime, failure notification, shutdown during construction and version isolation. | Remove when vLLM exposes role-selectable async-DP engine scheduling and wave policy. |
| [`async_dp_forward_context.py`](../../../afd_plugin/compat/patches/async_dp_forward_context.py): `vllm.forward_context.set_forward_context` plus already-imported worker aliases | Skips native `DPMetadata` construction/coordination only for AFD async-DP; otherwise uses the copied upstream flow. | Imported by `register_afd` on NPU with the same target/dev/unknown guard. Rebinds known already-imported aliases so callers do not retain the old function. | [`test_async_dp_forward_context.py`](../../../tests/unit/compat/patches/test_async_dp_forward_context.py) covers async skip and non-async coordination. | Remove when vLLM supports a per-engine-role opt-out from native MoE DP metadata coordination. |
| [`config_validation.py`](../../../afd_plugin/compat/patches/config_validation.py): `EngineArgs.create_engine_config`, `VllmConfig.__post_init__` | For AFD-owned ubatching with a non-DeepEP backend, temporarily presents `deepep_low_latency` during upstream validation and restores the configured backend, also on an expert-parallel draft. CUDA resolves `all2all_backend="auto"` to `allgather_reducescatter` to avoid a one-sided backend on B200 and GB200. Ascend preserves native SP derivation. AFD selects `dispatch-combine-overlap` for DBO and explicit ubatching on both platforms and rejects other schedules. After upstream platform normalization, maps an initial `worker_cls="auto"` to the role-specific CUDA or standard Ascend AFD worker. The text-only V4.1 Mega path filters the PCP and multimodal DBO checks. Qwen3.5/3.6 GDN rejection remains intact. | Imported by `register_afd`; accepts the target version, development versions, or missing version metadata. Saves originals on upstream modules under AFD-specific attributes before installing wrappers. Explicit worker paths and non-AFD configs are not remapped. | [`test_config_validation.py`](../../../tests/unit/compat/patches/test_config_validation.py) covers schedule selection and rejection, backend relaxation, four role/platform mappings, explicit and non-AFD preservation, repeated validation, unsupported platforms, and dev versions. | Remove the backend branch when upstream validation distinguishes plugin-owned ubatching; retire schedule selection when upstream supports connector-specific handoffs and remove worker mapping when vLLM offers role-aware worker selection. |
| [`engine_core.py`](../../../afd_plugin/compat/patches/engine_core.py): `EngineCore.__init__`, `_initialize_kv_caches`, `shutdown`; `EngineCoreProc.run_busy_loop`; `DPEngineCoreProc.run_busy_loop` | AFD FFN becomes a connector daemon: construct executor, skip scheduler/KV setup, return an empty KV-shaped result on late paths, start/monitor/stop the FFN worker loop, and use FFN-safe shutdown. For every non-FFN engine, `shutdown` is a copy of the pinned upstream source and the other wrappers call the native method. | Installed by `register_afd` for target/dev versions or missing version metadata. Reloads retain the native method wrappers and rebind the shutdown copy. | [`test_engine_core.py`](../../../tests/unit/compat/patches/test_engine_core.py) covers FFN initialization, non-FFN behavior, and daemon start/stop; role runtime tests cover error propagation. | Remove when vLLM offers a headless connector-daemon engine lifecycle or an executor mode that does not require scheduler/KV ownership. |
| [`npu/ascend_platform.py`](../../../afd_plugin/compat/patches/npu/ascend_platform.py): `NPUPlatform.check_and_update_config` | Snapshots AFD DBO state, runs upstream normalization, and restores configured `enable_dbo`, `ubatch_size`, and `all2all_backend` in `finally`; non-AFD behavior is unchanged. | Installed through the config facade during AFD NPU normalization and verified again by the worker runtime facade; no version guard. Saves the original on the class and uses a class sentinel. The runtime facade caches success only after the wrapper is installed, so an early missing vLLM-Ascend import remains retryable. | [`test_runtime.py`](../../../tests/unit/compat/test_runtime.py) and [`test_npu_runtime.py`](../../../tests/unit/v1/worker/test_npu_runtime.py). | Remove when vLLM-Ascend recognizes plugin-owned DBO workers or no longer clears these fields. |
| [`npu/ascend_config.py`](../../../afd_plugin/compat/patches/npu/ascend_config.py): `vllm_ascend.ascend_config.init_ascend_config`, loaded factory aliases, and the AFD DP child entry point | Excludes the AFD namespace from native constructor arguments; preserves KV and retired-option checks before cache hits, typed EPLB resolution, config identity, singleton publication and cache refresh. DP children install the factory before native Ascend initialization. | Installed at NPU registration and rechecked by the config facade. Rebinds loaded aliases including the Mooncake SFA scheduler. The DP entry point is selected only for AFD synchronous Attention or FFN. | [`test_ascend_config_lifecycle.py`](../../../tests/unit/compat/npu/test_ascend_config_lifecycle.py), [`test_ascend_engine_core_binding.py`](../../../tests/unit/compat/npu/test_ascend_engine_core_binding.py). | Remove when Ascend accepts plugin namespaces and loads general plugins before config validation in every DP child. |
| [`v1/worker/npu/mla_graph.py`](../../../afd_plugin/v1/worker/npu/mla_graph.py): `UpdatableGraph.register_task` and `ModelAclGraphManager._updatable_graph_replay` | Capture tags each native provider with its ubatch ID. Replay supplies live per-ubatch Attention metadata to native task resolution. Ascend owns task handles, events, workspaces, and update order. | Bind the active graph instance during capture and the graph manager instance during replay. Each scope restores the prior method binding on exit. | [`test_npu_mla_graph.py`](../../../tests/unit/v1/worker/test_npu_mla_graph.py) covers equal-shape ubatches and restoration after a replay error. [Lite Graph + DBO E2E](../../../tests/npu/README.md) checks live two-stage replays on each A/F rank. | Remove when native capture and replay accept ubatch IDs and separate per-ubatch metadata. |
| [`gpu_mrv2_ubatching.py`](../../../afd_plugin/compat/patches/gpu_mrv2_ubatching.py): `vllm.v1.worker.gpu.model_runner.maybe_build_ubatch_runner` and `vllm.v1.worker.gpu.model_runner.dispatch_cg_and_sync_dp` (with internal `sync_cudagraph_and_dp_padding` helper) | Enables DP1 native GPU `UBatchRunner` construction, applies local DP1 DBO threshold and graph-descriptor dispatch, and tightens the DP > 1 microbatched graph guard so a trailing padding-only microbatch falls back to eager. Native `UBatchRunner` owns input slicing, threads, and stage contexts; `CudaGraphManager` owns graph capture, storage, and replay; AFD Attention installs and sends AFD stage metadata separately. Non-AFD callers retain upstream behavior. | Scoped by `use_gpu_mrv2_ubatch_factory` during KV initialization and `use_gpu_mrv2_dbo_dispatch` during one `execute_model` call; both replace only their `model_runner` module binding and restore the original in `finally`. | [`test_gpu_mrv2_ubatching.py`](../../../tests/unit/compat/patches/test_gpu_mrv2_ubatching.py) and [`test_signatures.py`](../../../tests/unit/compat/patches/test_signatures.py). | Remove each seam as its upstream gap closes: DP1 factory when native GPU DBO supports DP1, DP1 descriptor dispatch when native dispatch selects DP1 microbatch descriptors, and the DP > 1 padding guard when upstream rejects padding-only trailing microbatches ([vllm#65128](https://github.com/vllm-project/vllm/pull/65128)). |
| [`npu/mrv2_ubatching.py`](../../../afd_plugin/compat/patches/npu/mrv2_ubatching.py): native ubatch factory, dispatch, child DP metadata, input slicing, context and stream aliases | Builds `NPUUBatchRunner`, enables Async CAM DBO at DP1, omits Async child DP coordination, applies native truncation to Ascend CPU sequence lengths, preserves model-specific PP slices, and provides NPU stream/failure handling during eager and capture. Native MRV2 owns execution and graph lifecycle. | Scoped to AFD initialization, preparation or execution; every replaced alias is restored in `finally`. The scope temporarily changes module symbols, so it is not an independent concurrent-runner API. | [`test_npu_model_runner_v2.py`](../../../tests/unit/v1/worker/test_npu_model_runner_v2.py), [`test_async_cam_dbo.py`](../../../tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py), [`test_mrv2_dbo.py`](../../../tests/npu/test_mrv2_dbo.py). | Remove when native vLLM/Ascend supports NPU child builders and streams, optional child DP metadata, DP1 DBO and peer cancellation. |

## vLLM source backports

A backport brings merged upstream changes to the pinned release when they are
too broad for a monkey patch: new files, new enum members, or modules that
load before the plugin does. It is a directory under
[`compat/backports/`](../../../afd_plugin/compat/backports) with one patch per
upstream pull request and a `manifest.json` listing the pull requests, their
merge commits and the hash of each file before and after.

[`compat/vllm_backport.py`](../../../afd_plugin/compat/vllm_backport.py) edits
the installed vLLM on request, never at import time. It patches a temporary
copy and writes to the installation only if every file matched its hash before
and after. Each file is replaced in one step, never edited in place, because
package managers share files between environments through hardlinks. The
originals are kept in `.afd_vllm_backport/` next to the `vllm` package: an error
rolls back, and a killed run can be completed or reverted by running the tool
again. `apply` accepts only a CUDA build of the pinned vLLM release.

`revert` is a best-effort action: it restores the files in the manifest and
deletes only the originals it saved, never through a link. Always do a fresh
vLLM install after a revert.

Patches hold upstream code only: tests, docs and recipes are left out, and AFD
changes stay in the plugin. The CI image keeps the released vLLM; a job that
needs a backport applies it as its first step.

| Backport | Upstream changes | Remove when |
| --- | --- | --- |
| `mistral5` | Mistral 5: [vllm#75326](https://github.com/vllm-project/vllm/pull/75326), [vllm#75716](https://github.com/vllm-project/vllm/pull/75716), [vllm#75682](https://github.com/vllm-project/vllm/pull/75682), [vllm#75718](https://github.com/vllm-project/vllm/pull/75718), [vllm#76631](https://github.com/vllm-project/vllm/pull/76631), [vllm#76945](https://github.com/vllm-project/vllm/pull/76945), [vllm#76066](https://github.com/vllm-project/vllm/pull/76066), [vllm#76948](https://github.com/vllm-project/vllm/pull/76948), [vllm#76861](https://github.com/vllm-project/vllm/pull/76861), [vllm#71968](https://github.com/vllm-project/vllm/pull/71968), [vllm#75378](https://github.com/vllm-project/vllm/pull/75378), [vllm#74430](https://github.com/vllm-project/vllm/pull/74430), [vllm#76901](https://github.com/vllm-project/vllm/pull/76901), [vllm#77071](https://github.com/vllm-project/vllm/pull/77071), [vllm#77285](https://github.com/vllm-project/vllm/pull/77285), [vllm#79004](https://github.com/vllm-project/vllm/pull/79004), [vllm#78788](https://github.com/vllm-project/vllm/pull/78788) | The pinned vLLM release includes Mistral 5 |

The `mistral5` backport also changes code that other models use:

- a synchronization fix in the BF16 split-K kernel, which some MoE routers run;
- the default maximum length of draft models in speculative decoding;
- tensor-parallel all-reduce through FlashInfer, which now keeps one workspace
  per row size: this prevents corrupted results on NVLink multicast, and each
  extra row size takes 512 MiB per GPU from the KV cache;
- race fixes in Blackwell CuTe kernels: GEMM with reduce-scatter, the fp32
  router, GDN prefill, and MiniMax M3 and Ergo kernels;
- quantized LM heads of draft models, now also allowed with an fp32 head;
- Pixtral, Mistral 3 and LightOnOCR vision encoders, which gain
  `--mm-encoder-tp-mode data`.

## Temporary CUDA GLM-5.x DBO fix

[`gpu_deepseek_v32_dbo.py`](../../../afd_plugin/compat/patches/gpu_deepseek_v32_dbo.py)
records the pinned source and removal condition for per-micro-batch DSA top-k
state. When `index_topk_freq` is configured (for example every four decoder
layers on GLM-5.3 with `index_topk_freq=4`), GLM-5.x runs its lightning indexer
on those layers and reuses the result across following layers, while native
vLLM 0.36.0 holds one shared `topk_indices_buffer` and one `SparseMLAIndexGroup`
per indexer layer. Because `AFDRemoteMoEMethod.apply()` in
[`model_executor/ffn/remote.py`](../../../afd_plugin/model_executor/ffn/remote.py)
yields between send and receive under DBO, the second micro-batch would
otherwise overwrite top-k indices that the first micro-batch still reads.
[`deepseek_v32.py`](../../../afd_plugin/model_executor/models/deepseek_v32.py)
calls `install_per_ubatch_topk_indices` on the Attention role only when
`parallel_config.use_ubatching` is enabled (decode-only micro-batching); it
explicitly rejects `HiSparseMLAIndexGroup` (`RuntimeError`). The helper
attaches per-instance subclasses whose `topk_indices_buffer`,
`_topk_indices_buffer`, and `index_group` properties resolve by
`dbo_current_ubatch_id()`; micro-batch 0 and non-ubatched steps keep the native
objects and native forward code is not copied. Regressions live in
[`test_gpu_deepseek_v32_dbo.py`](../../../tests/unit/compat/patches/test_gpu_deepseek_v32_dbo.py)
and
[`test_deepseek_v32_construction.py`](../../../tests/unit/model_executor/models/test_deepseek_v32_construction.py).
Remove the module when the pinned vLLM keeps per-micro-batch sparse-index
state.

## Temporary CUDA DeepSeek-V4 DBO fixes

[`gpu_deepseek_v4_dbo.py`](../../../afd_plugin/compat/patches/gpu_deepseek_v4_dbo.py)
records the pinned source, three workarounds, upstream PRs and removal conditions.
The CUDA runner scopes input preparation and reserves workspace before
profiling; on Attention, each V4 layer uses an AFD subclass of the selected
attention class that applies the padding guard. Instance bindings are restored
on exit. Regressions live in
[`test_gpu_deepseek_v4_dbo.py`](../../../tests/unit/compat/patches/test_gpu_deepseek_v4_dbo.py)
and [`test_model_runner_v2.py`](../../../tests/unit/v1/worker/test_model_runner_v2.py).

## Temporary CUDA DeepSeek-V4.1 DSpark drafter fix

[`gpu_deepseek_v41_dspark.py`](../../../afd_plugin/compat/patches/gpu_deepseek_v41_dspark.py)
replaces `DSparkSpeculator.load_draft_model` on one speculator instance while
AFD Attention loads its model. vLLM loads V4.1's drafter (the checkpoint's
`mtp.*` stages) with the target's expert parallelism and EP weight filter: an
Attention rank would shard the drafter's experts over the Attention DP group,
and the filter, which takes its expert count from the target's config (384),
would skip the drafter's own experts (ids 0-127) on every rank but the first.
The copy builds the drafter's experts whole on the rank
(`use_local_drafter_experts` in the V4.1 adapter) and loads them with the
filter off. Both parts stay until vLLM can load a drafter without the target's
expert parallelism, which nothing upstream offers yet. The filter's wrong
expert count is [vllm#70841](https://github.com/vllm-project/vllm/issues/70841),
but its open fixes ([vllm#66045](https://github.com/vllm-project/vllm/pull/66045)
and [vllm#72728](https://github.com/vllm-project/vllm/pull/72728)) would still
load only the rank's share of the drafter's experts. Regressions live in
[`test_gpu_deepseek_v41_dspark.py`](../../../tests/unit/compat/patches/test_gpu_deepseek_v41_dspark.py)
and [`test_model_runner_v2.py`](../../../tests/unit/v1/worker/test_model_runner_v2.py).

## Temporary CUDA Gemma 4 MTP fix

[`gpu_gemma4_mtp.py`](../../../afd_plugin/compat/patches/gpu_gemma4_mtp.py)
records the pinned source and the removal condition. vLLM rejects expert
parallelism for the MTP assistant, which has no experts, and an AFD role always
runs with it. While the CUDA Attention runner loads its model, its speculator
builds the assistant's config with expert parallelism off; the instance binding
is removed on exit. The regression lives in the same runner tests. vLLM
[#56936](https://github.com/vllm-project/vllm/pull/56936) deletes the
patched method, but vLLM 0.36.0 does not contain it; remove the module when
the pinned vLLM does.

## Non-patch compatibility adapters

These modules adapt upstream behavior without replacing a global symbol:

| Adapter | Current purpose |
| --- | --- |
| [`model_executor/routing_simulator.py`](../../../afd_plugin/model_executor/routing_simulator.py) | Registers the opt-in `afd_balanced` strategy through vLLM's public `RoutingSimulator` interface. Select it with `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=afd_balanced`; `AFD_BENCHMARK_FORCE_LB_TOPN_PER_RANK` optionally limits each rank's expert pool. It provides deterministic source-rank phases and normalized weights for controlled CUDA performance tests without replacing router internals. EPLB remains outside the validated scope. |
| [`compat/npu/runtime_config.py`](../../../afd_plugin/compat/npu/runtime_config.py) | Preserves model SP while applying the non-SP backend fallback; normalizes Async CAM native ubatching to Attention DBO, checks thresholds, and derives model/PP tensor layout and active ubatch count. |
| [`compat/npu/feature_validation.py`](../../../afd_plugin/compat/npu/feature_validation.py) | Runs after common Worker admission; parses connector extras and checks additional DSV4/DSpark, quantization, plain MLA graph, topology and capacity restrictions. |
| [`compat/npu/routing_ids.py`](../../../afd_plugin/compat/npu/routing_ids.py) | Registers the opaque `afd_balance_routing_ids_` custom op. It reads Ascend's live profile flag inside the op and balances logical expert IDs in place during profiling or when forced. NPU worker construction registers it before the first Attention-side gate; standalone scripts must import the module after device initialization and before using the op. |
| [`compat/npu/forward_context.py`](../../../afd_plugin/compat/npu/forward_context.py) | Uses native `set_forward_context` and the Ascend MRV2 profile override for connector-driven FFN compute, installing AFD metadata and the model instance in `additional_kwargs`. |
| [`compat/npu/ops.py`](../../../afd_plugin/compat/npu/ops.py) | Discovers plugin-owned CAMP2P, routed-only Async CAM and Async Mega operators with explicit missing-runtime errors; operator build/runtime ownership is documented in [execution platforms](execution_platforms.md). |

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

### Verify patch sources during upgrades

For a release upgrade, inventory copies, monkey patches, wrappers, and
private-hook overrides for every runtime whose pin changes. Include unchanged
files and adaptations in models, workers, runners, and services. For a rolling
sync, cover the changed upstream contracts and new or affected AFD patches,
including patches brought in by a merge or rebase without a conflict.

For each retained entry, record the upstream repository, full target commit,
file, symbol, and source comparison. Use the pin for the backend and runtime that
actually reach the patch. Verify that the source annotation resolves to that
commit, file, and symbol.

- For a copy, compare the AFD implementation with the target definition and
  account for each difference through the marked AFD changes. If it has drifted,
  start from the target function and reapply the required AFD changes. Review
  upstream changes inside those blocks too.
- For a wrapper or override that delegates, check the actual target binding,
  signature, and any ordering or state assumptions the adaptation relies on.
- If the implementation already matches the target contract, refresh stale
  source annotations after recording the comparison. For behavior changes,
  validate the affected path with focused checks.

Complete the source comparison before device validation. On the final AFD
candidate, search the affected production paths for prior SHA prefixes and
upstream source annotations, and reconcile hits with the inventory. Preserve
historical references and the correct pins for deliberately supported older
runtimes. Record the audited AFD commit and source evidence separately from
signature and E2E test results.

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

- scoped native DBO adapters rely on pinned private APIs;
- best-effort grouped imports can produce a partially applied patch set;
- the exact vLLM-Ascend source commit is documented but not pinned as package metadata;
- owners have not approved the candidate invariants as normative contracts.

Runtime refactor decisions in
[#86](https://github.com/vllm-project/afd-plugin/issues/86) may remove or relocate
patches. The documentation RFC remains tracked by
[#129](https://github.com/vllm-project/afd-plugin/issues/129).

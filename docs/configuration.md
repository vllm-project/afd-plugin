# AFD configuration

> **A5 operator migration**  The legacy CANN Async Mega service and its
> qualification commands apply to the upstream `b5454a3a` checkout. This branch
> uses the [V4.1 Flash 4A4F path](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md).

Pass settings through vLLM `--additional-config` under the `afd` key. Omit
`afd` to disable the plugin. When `--worker-cls` is omitted, AFD selects the
Attention or FFN worker for CUDA or standard Ascend NPU. Explicit worker paths
are accepted for compatibility, but are not stable launch interfaces.

Attention uses native ModelRunnerV2. FFN runs a connector-driven loop.
Send requests only to the Attention API.

## Common fields

```json
{
  "afd": {
    "role": "attention",
    "connector": "DeepEPM2NAFDConnector",
    "async_dp": false,
    "host": "127.0.0.1",
    "port": 1239,
    "afd_process_group_timeout_s": 120,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 1,
    "compute_gate_on_attention": true,
    "connector_extra_config": {}
  }
}
```

| Field | Default | Meaning and constraint |
| --- | --- | --- |
| `role` | `attention` | `attention` or `ffn`. |
| `connector` | `DeepEPM2NAFDConnector` | One of the four connectors linked below. |
| `async_dp` | `false` | Must be `true` for CAM async and CAM async Mega, and `false` for synchronous connectors. |
| `host` | `127.0.0.1` | Shared, reachable rendezvous host; placement depends on the connector. |
| `port` | `1239` | Rendezvous port in `1..65535`, separate from the HTTP service ports. |
| `afd_process_group_timeout_s` | `120` | Positive rendezvous timeout in seconds; also bounds the NPU native DBO startup barrier, not device-kernel execution. |
| `num_attention_ranks` | `1` | Positive total Attention worker count, including DP/TP ranks. |
| `num_ffn_ranks` | `1` | Positive total FFN worker count, including DP/TP ranks. |
| `compute_gate_on_attention` | `false` | Gate placement; allowed values depend on the connector and model. The default connector requires `true`. |
| `connector_extra_config` | `{}` | Connector-specific mapping; unknown keys fail in the selected connector parser. |

The example describes Attention in a 2A1F deployment. Set `role` to `ffn` on
FFN; all ranks must agree on rendezvous and topology. Role rank is derived at
runtime and is not a configuration field. Increase the rendezvous timeout when
model loading or rank placement delays group initialization.

## Compatibility aliases

`afd_connector`, `afd_role`, `afd_host`, `afd_port`, and `async` map to
`connector`, `role`, `host`, `port`, and `async_dp`. Supplying an alias and its
canonical key together is rejected. Unknown top-level AFD keys are rejected;
put connector-specific settings under `connector_extra_config`.

## Moving from the GPU P2P connector

`P2pNcclAFDConnector` was removed. A config that names it, as `connector` or
`afd_connector`, is rejected. A config that names no connector used to select
it on CUDA and now selects `DeepEPM2NAFDConnector`, which is rejected until the
gate runs on Attention. Change both roles together:

- `connector`: `DeepEPM2NAFDConnector`, or leave it out.
- `compute_gate_on_attention`: `true`.
- `connector_extra_config`: `{"transport": "nccl"}` to stay on NCCL, for
  example on SM80 GPUs or over PCIe, with the FFN on the
  [standalone FFN service](gpu/STANDALONE_FFN_SERVICE.md). The default, `afdep`,
  needs afdEP-comm, SM90 or newer, and NVLink or RDMA between the GPUs.
- vLLM flags: `--enable-expert-parallel` on both roles, and
  `--tensor-parallel-size 1` on the FFN, with one DP rank per FFN GPU.

DeepSeek-MoE and DeepSeek-V3/V3.2 no longer run with AFD on CUDA. The other
models and layouts are in [supported configurations](support.md) and the
[DeepEP M2N guide](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#requirements-and-limitations).

## Connector-specific settings

Each guide owns its extra fields, topology rules and launch examples:

- [DeepEP M2N](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  Attention-side routing and FFN TP1; `transport` selects afdEP-comm (`afdep`,
  default), NCCL point-to-point only (`nccl`, SM80+, any placement) or NIXL
  AFD (`nixl_afd`).
- [CAMP2P](npu/CAM_P2P_CONNECTOR_USER_GUIDE.md#afd-configuration): synchronous NPU;
  `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1
  (omit the legacy connector-local `compute_gate_on_attention` key).
- [CAM async](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#afd-configuration): NPU;
  requires `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`.
- [CAM async Mega (A5)](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#configuration-contract): experimental
  Ascend A5; requires `async_dp=true`, `compute_gate_on_attention=true`, and
  `enable_fused_mc2=0` with optional `attn_ranks_per_dp`.

For native DBO or explicit ubatching, AFD selects
`dispatch-combine-overlap` and rejects other schedules. On 950DT the tested
V4-Flash deployments use an FP8 indexer cache. This is independent of
CAMP2P transport quantization.

See [supported configurations](support.md) before combining graph, DBO,
parallelism, or quantization settings.

## Synthetic routing on Ascend

For CAM with an Attention-side gate, set `"enable_force_eplb": true` in
Attention's `--additional-config` alongside `afd`. Ascend's
`force_eplb_peak_to_mean` defaults to `1.0` for balanced FFN load. Larger
values request skew under Ascend's linear placement constraints. This
benchmark mode replaces expert IDs and retains the gate weights. Leave it
disabled for accuracy and serving. Keep `--enable-eplb` off.

## Environment variables

This section is the single reference for AFD-owned and AFD-required environment
variables. Connector guides and build READMEs link here instead of repeating
defaults.

### Runtime and execution

| Variable | Default | Scope | Meaning and constraint |
| --- | --- | --- | --- |
| `VLLM_USE_V2_MODEL_RUNNER` | unset | Both | Leave unset. Upstream accepts the redundant value `1` and rejects other values. |
| `VLLM_PLUGINS` | auto-discovery | Both | Optional comma-separated allow-list (for example `afd` on CUDA, or `ascend,afd` on Ascend) when restricting loaded vLLM plugins. Automatic A3 vendor ordering requires an AFD config. Native A3 Prefill can explicitly include `afd_ascend_ops` to order CANN vendors without enabling `afd` model registration. |
| `AFD_FORCE_SPAWN_MULTIPROCESSING` | unset | NPU | Set to `1` to force `multiprocessing` `spawn` start method on package import for affected CAM async recipes. |
| `BATCH_SIZE_FACTOR` | `1` | NPU | Decimal in `(0, 1]` scaling native Async CAM receive capacity (`floor(262144 * BATCH_SIZE_FACTOR)` rows); must allocate at least one row and cover Push dispatch envelopes. |
| `AFD_CUST_OPAPI_LIB_PATH` | auto-detected / `libopapi.so` | NPU | Path to the packaged AFD custom ACLNN `libcust_opapi.so` (or A5 `libafd_cust_opapi.so`) library; populated automatically by the AFD loader when installed. |
| `ASCEND_CUSTOM_OPP_PATH` | unset (updated by loader) | NPU | Colon-separated CANN custom-OPP vendor search path. Set native and AFD vendor paths before launching Python when using layered operators; see [vLLM-Ascend coexistence](../csrc/npu/README.md#vllm-ascend-coexistence). |
| `NVSHMEM_HOME` | unset | CUDA | Explicit NVSHMEM root (`include/` and `lib/`) used at build time and runtime by the opt-in `_C_gpu_async` extension when not loading from the `nvidia.nvshmem` wheel. |

### Diagnostics and routing simulation

| Variable | Default | Scope | Meaning and constraint |
| --- | --- | --- | --- |
| `AFD_ASYNC_MOE_LAYOUT_LOG` | `0` | NPU | Boolean (`1`/`true`/`yes`/`on`). Logs shape-only parent token extent, CAM-local slice, padding, and TP gather state on Attention without device sync. |
| `AFD_CAM_OP_IO_LOG` | `0` | NPU | Boolean (`1`/`true`/`yes`/`on`). Logs tensor shape, dtype, and device around Async CAM operator calls without reading device values; disable for performance runs. |
| `AFD_FORCE_BALANCED_TOPK_IDS` | `0` | Legacy | The CAM Attention gate ignores this variable. Use [Ascend synthetic routing](#synthetic-routing-on-ascend). |
| `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` | unset | CUDA | Set to `afd_balanced` to select AFD's deterministic balanced routing simulator registered via vLLM's `RoutingSimulator` interface. |
| `AFD_BENCHMARK_FORCE_LB_TOPN_PER_RANK` | `0` | CUDA | Optional non-negative integer limiting each rank's active expert pool when `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=afd_balanced` (`0` uses all local experts). |

### Profiling

AFD runners expose plugin-owned profiler controls under four role/backend
prefixes:

- CUDA: `AFD_GPU_ATTENTION_PROFILER_*` and `AFD_GPU_FFN_PROFILER_*`
- Ascend NPU: `AFD_NPU_ATTENTION_PROFILER_*` and `AFD_NPU_FFN_PROFILER_*`

| Suffix | CUDA default | NPU default | Meaning |
| --- | --- | --- | --- |
| `_ENABLE` | `false` | `false` | Boolean (`1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`) enabling the role profiler. |
| `_WAIT` | `2500` | `2` | Schedule `wait` steps before warmup. |
| `_WARMUP` | `1` | `1` | Schedule `warmup` steps. |
| `_ACTIVE` | `10` | `10` (Attention), `20` (FFN) | Schedule `active` traced steps. |
| `_REPEAT` | `1` | `1` | Number of profiler schedule cycles. |
| `_SKIP_FIRST` | `0` | `1500` | Initial steps skipped before the first `wait`. |
| `_DIR` | `./profiler_logs/{attn,ffn}` | `/tmp/profile/{attn,ffn}` | Trace output directory; falls back to `VLLM_TORCH_PROFILER_DIR` when unset. |
| `_WITH_STACK` | — | `false` | NPU-only boolean enabling Python stack and module capture. |

### Native build controls

| Variable | Default | Scope | Meaning |
| --- | --- | --- | --- |
| `AFD_BUILD_ASCEND_OPS` | auto-detect | NPU | Force (`1`) or skip (`0`) building the Ascend custom ops and `_C_ascend` extension during install. |
| `AFD_SKIP_ACLNN_BUILD` | `0` | NPU | Set to `1` to skip rebuilding the ACLNN operator run package while compiling `_C_ascend`. |
| `SOC_VERSION` | `910c` | NPU | Target Ascend SoC for native builds (`910c` / `ascend910_93*` for A3; `950` or `ascend950*` for A5). See [native Ascend builds](../csrc/npu/README.md). |
| `ASCEND_HOME_PATH` | `/usr/local/Ascend/ascend-toolkit/latest` | NPU | CANN toolkit root used for Ascend auto-detection (when non-empty) and native extension headers/libraries (falls back to `ASCEND_TOOLKIT_HOME`). |
| `ASCEND_TOOLKIT_HOME` | unset | NPU | Fallback CANN toolkit root when `ASCEND_HOME_PATH` is unset; setting a non-empty value also triggers Ascend auto-detection in `setup.py`. |
| `ASCEND_OPP_PATH` | unset | NPU | CANN OPP path; setting a non-empty value triggers Ascend auto-detection in `setup.py` when `AFD_BUILD_ASCEND_OPS` is unset. |
| `ASCEND_CANN_PACKAGE_PATH` | `ASCEND_HOME_PATH` → `ASCEND_TOOLKIT_HOME` → `/usr/local/Ascend/ascend-toolkit/latest` | NPU | CANN package installation providing `ops-transformer` and MC2 headers required by A3 Pull Mega and A5 async Mega builds. |
| `TORCH_NPU_PATH` | auto-detected from `torch_npu` | NPU | Optional path to the installed `torch_npu` package for Ascend extension headers and libraries. |
| `AFD_BUILD_JOBS` | `8` | NPU | Parallel CMake build jobs for the ACLNN operator package (`csrc/npu/scripts/compile_ascend_proj.sh`). |
| `CMAKE_BUILD_TYPE` | `Release` | Both | CMake build type (`Release` or `Debug`) for native extensions and the Ascend ACLNN operator package. |
| `AFD_BUILD_GPU_ASYNC_OPS` | `0` | CUDA | Opt-in (`1`) build of the NVSHMEM `_C_gpu_async` extension. See [async GPU extension](../csrc/gpu/README.md). |
| `AFD_CUDA_ARCHITECTURES` | `90` | CUDA | Semicolon-separated CMake `CUDA_ARCHITECTURES` list when `AFD_BUILD_GPU_ASYNC_OPS=1`. |
| `MAX_JOBS` | CPU count | Both | Parallel CMake build jobs for PyTorch native extensions (`_C_ascend`, `_C_afd_async_mega`, `_C_gpu_async`). |

## Ascend 950 MegaMoE operator settings

The [DeepGEMM build](../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
uses the following environment variables. Apply identical runtime settings
on all eight ranks before creating the buffer.

| Variable | Default | Scope |
| --- | --- | --- |
| `AFD_MAX_MBT` | `32768` | Build-time token budget across both A slots. Accepts 1 to 131072. Each slot rounds half the budget up to a power of two, with a minimum of 4096 rows. Rebuild after changing the budget. |
| `AFD_DG_MERGE_LIMIT` | `4` | CP1 can claim 1 to 8 ready slots for the same layer. Set 1 to disable merging. CP2 and CP4 use fixed groups. |
| `AFD_DG_SOURCE_ORDER` | `interleaved` | Read routed rows in interleaved or `contiguous` order. |
| `AFD_DG_DISPATCH_TRANSPORT` | `urma` | Read attention inputs with URMA READ or `mte`. |
| `AFD_DG_COMBINE_TRANSPORT` | `urma` | Return directly to the originating A rank using URMA WRITE or `mte`. |
| `AFD_DG_ROOTINFO` | `/etc/hccl_rootinfo.json` | Node inventory for explicit URMA plane selection. All ranks must see the same endpoint sets. |
| `AFD_DG_DISPATCH_MESH_AIVS`, `AFD_DG_DISPATCH_P1_AIVS` | `10`, `6` for URMA | Assign Dispatch AIV1 cores to Mesh and switched P1. The remaining 16 use switched P2. |
| `AFD_DG_COMBINE_MESH_AIVS`, `AFD_DG_COMBINE_P1_AIVS` | `10`, `6` for URMA | Assign the same 32 cores independently for Combine. |
| `AFD_DG_SEND_BUCKET` | `1` | Bucket routes by expert for each A slot with at least 5120 input rows. The compiled slot must fit 20-bit route indices and 256 KiB of metadata per AIV. Reduce `AFD_MAX_MBT` at build time or set this flag to `0` for larger layouts. |
| `AFD_DG_EARLY_REDUCE` | `1` | Reduce completed expert contributions on A while the shared expert runs. |
| `AFD_DG_FFN_PROFILE` | `0` | In standalone tests, set 1 for FFN diagnostics and supply a 32-word int64 profile tensor per launch. |

For each URMA direction, setting either AIV count replaces both defaults.
An omitted count becomes zero. The sum must be at most 32. For three-way
routing each card needs disjoint two-port P1 and six-port P2 EIDs in the
layer-1 inventory. Before registering memory, every rank checks its local HCCL graph for
the required UB_MEM and CTP links. All ranks must accept the configuration
and link selection. They also verify the resulting mappings before exchanging
URMA ports. P2, each Mesh pairing round and P1 exchange a zero port on
local registration failure. All ranks confirm channel setup before entering
the next round. Offline compilation only needs the settings.

MTE Dispatch uses the original single mapping by default. Setting
`AFD_DG_DISPATCH_MESH_AIVS` to 0 through 32 requests paired UB_MEM mappings
for direct and switched links. Use a fresh communicator to switch mapping policies.
MTE Combine uses the original mapping. Leave P1 counts unset for MTE.

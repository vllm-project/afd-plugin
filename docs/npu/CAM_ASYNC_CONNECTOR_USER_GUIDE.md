# CAM Async Connector User Guide

`CAMAsyncAFDConnector` is the Ascend CAM-backed asynchronous connector for AFD
Attention/FFN disaggregation. It lets Attention workers compute MoE routing and
exchange routed-expert activations with independent FFN expert ranks
through CAM async dispatch/combine operators.

Use the pinned dependency pair in the
[installation instructions](../installation.md#ascend-npu-installation).
Current runtime constraints and validation evidence are summarized in the
[runtime matrix](../support.md#tested-runtime-matrix).

The [eight-die DeepSeek-V4-Flash case](../../tests/e2e/README.md#dsv4-flash-async-cam-on-ascend-950-local-8-npus)
uses the AFD_ASYNC registered-buffer operators on Ascend 950. It selects BF16 dispatch
(`dynamicQuant=0`) and W4A8MXFP experts, with eager ModelRunnerV2 on both
roles, no DBO, and a 2048 MiB HCCL domain. The case guide includes the role
layout, checkpoint and network settings, answer oracle and validation status.

> [!WARNING]
> CAM async is experimental. V4 true DBO boundary qualification and performance
> remain unverified. The [0.32 validation record](https://github.com/vllm-project/afd-plugin/pull/507)
> describes historical results and their limitations.

## When to use this connector

Use this connector for asynchronous Ascend inference with these requirements:

- plugin-owned Ascend operators are built and installed on every node;
- Attention performs MoE gating before dispatch to FFN ranks;
- Attention uses eager execution or the DeepSeek-V4 graph profile below;
  **`async_dp=true` is required**;
- regular prefill and autoregressive decode steps use the same CAM path;
- optional ubatching uses exactly two native MRV2 DBO microbatches,
  including Attention DP1.

CAM async supports eager execution. Native DBO requires Attention-side gating,
PP=PCP=DCP=1, and two ubatches. A step below the native DBO threshold runs
unsplit locally. Both token thresholds must be at least two.
Attention DP replicas make that decision independently; FFN is connector-driven.

FFN also supports the experimental complete-transaction FULL mode described in
[Async FFN runtime](../design/npu/async_ffn_runtime.md#selection-and-startup).
FULL requires MRV2 on both roles and accepts eager Attention-side DBO under
the existing constraints. The target Attention graph profile is described below.

## ModelRunnerV2 deployment

Set `VLLM_USE_V2_MODEL_RUNNER=1` and `VLLM_PLUGINS=ascend,ascend_model,afd` on both roles.
`ascend_model` registers native DeepSeek-V4 for the initial checkpoint inspection.
`afd` registers the role-specific AFD model.
Attention uses native Ascend ModelRunnerV2; FFN uses the independent
`AsyncNPUFFNModelRunner`. Neither role selects or falls back to MRV1. Use the pinned vLLM/vLLM-Ascend pair in the installation instructions.

The 910C/A3 ModelRunnerV2 Async CAM contract is:

- DeepSeek-V4 with homogeneous W4A8 or W8A8 routed experts on Ascend 910C/A3;
- eager Attention or the target graph profile below, and `--enable-expert-parallel` on both roles, with
  `async_dp=true` and `compute_gate_on_attention=true`;
- on FFN, select eager with `--enforce-eager`; for FULL, omit `--enforce-eager`
  and pass `--compilation-config '{"cudagraph_mode":"FULL"}'`, following the narrow
  W4A8/W8A8 runtime contract in the linked Async FFN guide;
- PP=PCP=DCP=1, static expert placement, and each role's configured rank count
  equal to its DP x TP size;
- `attn_ranks_per_dp` equal to Attention TP, and Attention
  `--max-num-batched-tokens` divisible by that TP size;
- `dynamicQuant=1` for DeepSeek-V4 Flash W4A8 or W8A8.

Attention-local FlashComm1/SP is supported. Set
`VLLM_ASCEND_ENABLE_FLASHCOMM1=1` only on Attention and `0` on FFN.
Attention supports `enable_shared_expert_dp=true` with EP and TP > 1.
MRV2 rejects finegrained TP configuration. Use the model-specific settings in the
[DSV4 E2E profiles](../../tests/e2e/models/deepseek_v4_flash/config.py).

At every Attention DP size, `--enable-dbo` uses native child preparation,
per-ubatch model forwards, and output merge. Native
splitting can divide one request across microbatches. Native draft-model/MTP
paths other than DeepSeek-V4 DSpark are unsupported.

On Ascend 950 BF16, only the model-specific V4.1 layouts (including mixed
PA/DA with two logical microbatches) and the existing CAM V2 DA ubatching
forms are admitted. A generic non-V4.1 PA configuration does not inherit the
DA range. `num_ubatches` is a logical computation width; it is not the number
of registered transport buffers.

### DeepSeek-V4 target Attention graph

For a DeepSeek-V4 deployment, replace Attention's `--enforce-eager`
with native ACL decode graph selection:

```bash
--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

The profile requires PP=PCP=DCP=1, static expert placement,
and DBO/ubatching disabled. Attention-local FlashComm1/SP and native PD may remain
enabled. DSpark may stay enabled: `speculative_config.enforce_eager=true` keeps the
draft eager; `false` enables its native query Graph alongside target Graph. Target and draft use matching
TP widths. Other model-based drafts and MTP remain unsupported. PD uses the
existing upstream KV connector; the W4A8 device comparison covers
`MooncakeHybridConnector` with a native full-draft P. Draft Graph requires target Graph because
native target capture owns the draft capture lifecycle.
Attention DPs remain independent. Each Attention TP group uses the existing
CAM token split and output gather; set `attn_ranks_per_dp` to Attention TP
on both roles.

Native Ascend owns graph inputs, batch buckets, attention-parameter updates and
replay. Ineligible batches, including prefill, retain native eager fallback.
`FULL` is also accepted and resolved by the native attention backend; the
current DSV4 backend resolves it to `FULL_DECODE_ONLY`. The device qualification
uses compilation mode 0, which disables Dynamo while retaining ACL graph
capture. Other compilation modes have not been validated by this qualification.
AFD stages local real/padded token metadata before capture/replay; Async CAM
does not send synchronous DP control messages. Existing synchronous connectors
retain their control-plane behavior.

Keep the existing FFN execution settings. Transport warmup and F
service readiness use the existing startup protocol. This option introduces no
new graph owner, native kernel or shutdown protocol.

## CAM async data flow

CAM async removes synchronization between data-parallel replicas and avoids the
rank-wide synchronization imposed by dispatch/combine all-to-all communication
at large expert-parallel sizes. When requests are unevenly distributed across
DP replicas, each replica can continue its CAM dispatch/combine work without
waiting for every other replica to reach the same communication point. This
eliminates unnecessary idle time caused by DP request imbalance.

On 910C, one MoE layer follows this sequence:

1. Attention computes top-k expert IDs and weights.
2. `afd_async_dispatch_send` sends hidden states and routing IDs into the CAM group.
3. Each FFN rank calls `afd_async_dispatch_recv` and receives its routed expert
   tokens, compact metadata, per-expert counts, and optional dynamic-quant scales.
4. The FFN worker executes its local routed experts; Attention computes shared experts.
5. `afd_async_combine_send` returns those outputs with the dispatch metadata.
6. Attention calls `afd_async_combine_recv`; CAM routes, weights, and combines the
   expert results for the original tokens, then adds its local shared output.

CAM dispatch payloads carry the token-count and routing metadata. Consequently,
this connector does not use the separate Gloo DP-metadata control plane used by
the synchronous connectors.

## Topology and rank derivation

The connector creates one HCCL world with all Attention ranks first and all FFN
ranks second:

```text
world rank:  0    1   ...  A-1   A    A+1  ...  A+F-1
member:      A0   A1  ...  A_    F0   F1   ...  F_
```

For `A = num_attention_ranks` and `F = num_ffn_ranks`:

- Attention role rank `i` has world rank `i`;
- FFN role rank `j` has world rank `A + j`;
- world size is `A + F`;
- each role rank must be unique and within its role's configured rank count.

Attention ranks are `DP x TP`. `attn_ranks_per_dp` must equal the Attention TP
width passed to CAM. Before connector initialization, the connector factory
resolves the effective role rank as:

```text
role_rank =
    global_dp_rank * tp_size + tp_rank
```

The role rank is runtime state, not public configuration. vLLM's global DP
rank already includes `data_parallel_start_rank`, and the connector factory
uses one shared resolver before constructing any connector.

For example, a DP3TP2 Attention + DP2TP1/EP2 FFN topology uses:

```text
num_attention_ranks = 3 * 2 = 6
num_ffn_ranks = 2
attn_ranks_per_dp = 2

No role-rank field is configured. Attention runtime role ranks are `0..5`, and
FFN runtime role ranks are `0..1`.

CAM world ranks: A0..A5 = 0..5, F0..F1 = 6..7
```

FFN ranks follow expert parallel placement. The runtime derives experts per rank
from the model routed-expert count and `num_ffn_ranks`; use a model/topology in
which routed experts divide evenly across FFN ranks. All roles must use the same
model, routed-expert layout, quantization, HCCL address, rank counts, CAM
settings. Enable native DBO only on Attention; FFN must not receive
`--enable-dbo` or native ubatching flags. Every Attention and FFN process must
set `--max-num-batched-tokens` to the same value.

## AFD configuration

Pass AFD configuration through vLLM's `--additional-config` under the `afd`
key. The presence of the `afd` object enables AFD; omit it to disable AFD.
There is no separate `--afd-config` option.

```jsonc
{
  "afd": {
    "role": "attention",
    "connector": "CAMAsyncAFDConnector",
    "async_dp": true,
    "host": "10.0.0.1",
    "port": 6239,
    "num_attention_ranks": 6,
    "num_ffn_ranks": 2,
    "compute_gate_on_attention": true,
    "connector_extra_config": {
      "dynamicQuant": 1,
      "attn_ranks_per_dp": 2,
      "hccl_buffer_size": 4096
    }
  }
}
```

Use the [common configuration reference](../configuration.md) for defaults
and aliases. CAM async requires `async_dp=true`,
`compute_gate_on_attention=true`, and `host` on Attention rank 0.
Enable native DBO through Attention CLI flags, not connector extra config.

### CAM async `connector_extra_config`

| Field | Type | Default | Meaning and constraint |
| --- | --- | --- | --- |
| `dynamicQuant` | `int` | `0` | The A3 layered FFN uses `1` for quantized activations and scale tensors; the 950 eager W4A8MXFP case uses `0` for BF16 transport and expert-side block quantization. |
| `ffn_mega_moe` | `bool` | `false` | Selects Mega FFN with Pull transport; requires `dynamicQuant=1` and the same setting on all A/F ranks. See the [Pull execution session](../design/npu/async_ffn_runtime.md#opt-in-pull-execution-session). |
| `attn_ranks_per_dp` | `int` | `1` | Positive Attention TP rank count per DP replica. It is the CAM Attention grouping width and is independent of the FFN process's local TP size. |
| `hccl_buffer_size` | `int` | unset | CAM HCCL domain window in MiB. On 950, the Store compares the configured value across ranks, using HCCL_BUFFSIZE when the override is unset. Other paths use HCCL's environment and built-in defaults when the override is unset. |
| `registration_timeout_s` | `int` | 1800 | Seconds to wait for all Ascend 950 DeepEP buffer owners to publish registration after local initialization. |
| `cam_version` | `str` | `v1` (`v2` with a PD role) | Explicit CAM version selection. See [CAM version and split PA/DA Persistent service](#cam-version-and-split-pada-persistent-service). |
| `cam_v2_pd_role` | `str` | unset | V2 prefill/decode role: `pa` or `da` on Attention ranks, `shared_ffn` on FFN ranks. Setting it selects V2 even without `cam_version`. |
| `dispatch_dtype` | `str` | `mxfp8` | V2 dispatch precision, `mxfp8` or `bf16`. The Persistent recipe requires `bf16`. |
| `pa_comm_round_tokens` | `int` | 32768 | Positive V2 PA token budget per communication round, at most 32768. |
| `attention_topology` | `str` | `mixed` | V2 Attention split: `mixed`, `pa`, or `da`. |
| `num_pa_dps` | `int` | unset | Optional number of PA data-parallel replicas in `mixed` topology; requires `attention_topology=mixed`. |
| `megaffn_core_config` | `object` | unset | MegaFFN service core binding. Only valid with the registered MegaFFN service and not with V2. |

For a DP+SP deployment such as DP3TP2 Attention + DP2TP1/EP2 FFN, set
`VLLM_ASCEND_ENABLE_FLASHCOMM1=1` only on Attention and explicitly set it to
`0` on FFN. Attention then holds contiguous TP-local sequence shards. For plain
DP+TP Attention, leave FlashComm1 disabled on both roles. In either case, FFN
consumes expert-routed CAM work items and may independently use TP1.

## CAM version and split PA/DA Persistent service

### Selecting CAM V1 or V2

Set `connector_extra_config.cam_version` to `v1` or `v2` on every role. The
key is only accepted by `CAMAsyncAFDConnector`. The selection rules and their
defaults are:

- with neither `cam_version` nor `cam_v2_pd_role` set, the connector runs V1;
  every pre-V2 deployment keeps its behavior unchanged;
- with `cam_version` omitted but `cam_v2_pd_role` set, the connector runs V2;
  older V2 configurations that only named a PD role keep working;
- explicit `cam_version=v1` rejects any PD role;
- explicit `cam_version=v2` requires `pa` or `da` on Attention ranks and
  `shared_ffn` on FFN ranks.

Set the same selection on every A/F rank. A mismatch in the negotiated
transport or service plan aborts startup.

V1 runs the layered Push/Pull sessions on 910C/A3 and the registered-buffer
session on 950. V2 is the A5 (Ascend 950) split prefill/decode path: PA and
DA ranks own separate registered owners, and `ffn_compute_backend=mega_ffn`
keeps the FFN service Persistent. V1 does not load the CAM V2 provider; a V2
deployment needs the CAM V2 build below. Check the
[vector core requirements](../../csrc/npu/README.md#cam-v2-vector-core-selection)
when choosing the rank layout on Ascend 950.

### V1 Attention/FFN launch configuration

The 910C layered-GMM deployment (DP3TP2 Attention + DP2TP1/EP2 FFN) passes
one `--additional-config` JSON per role. Attention ranks:

```json
{
  "afd": {
    "role": "attention",
    "connector": "CAMAsyncAFDConnector",
    "async_dp": true,
    "compute_gate_on_attention": true,
    "host": "10.0.0.1",
    "port": 6239,
    "num_attention_ranks": 6,
    "num_ffn_ranks": 2,
    "connector_extra_config": {
      "cam_version": "v1",
      "dynamicQuant": 1,
      "attn_ranks_per_dp": 2,
      "hccl_buffer_size": 4096
    }
  }
}
```

FFN ranks use the same JSON with `"role": "ffn"`. Both roles must carry an
identical `connector_extra_config`; `host` is read on Attention rank 0.
Export `HCCL_BUFFSIZE=4096` on every rank to match `hccl_buffer_size`.
`cam_version` may be omitted (V1 is the default without a PD role). For the
950 BF16 eager case, set `dynamicQuant=0` and keep the remaining fields.

### V2 split PA/DA/Shared-FFN launch configuration (4 PA + 4 DA + 8 F)

The A5 V4.1 target-only Persistent recipe uses eight Attention ranks and
eight FFN ranks with `ffn_compute_backend=mega_ffn`,
`mega_ffn_execution_mode=persistent`, `compute_gate_on_attention=true` and
`async_dp=true`. All 16 ranks share `attention_topology=mixed`,
`num_pa_dps=4`, `attn_ranks_per_dp=1`, `dispatch_dtype=bf16` and
`dynamicQuant=0` in the connector extras; only `role` and `cam_v2_pd_role`
differ by rank group. `cam_version` may be omitted (the PD role selects V2)
but writing it out is recommended. The network build must match the model
and rank geometry.

Attention ranks 0–3 (PA):

```json
{
  "afd": {
    "role": "attention",
    "connector": "CAMAsyncAFDConnector",
    "async_dp": true,
    "compute_gate_on_attention": true,
    "host": "10.0.0.1",
    "port": 6239,
    "num_attention_ranks": 8,
    "num_ffn_ranks": 8,
    "ffn_compute_backend": "mega_ffn",
    "mega_ffn_execution_mode": "persistent",
    "connector_extra_config": {
      "cam_version": "v2",
      "cam_v2_pd_role": "pa",
      "attention_topology": "mixed",
      "num_pa_dps": 4,
      "attn_ranks_per_dp": 1,
      "dispatch_dtype": "bf16",
      "dynamicQuant": 0
    }
  }
}
```

Attention ranks 4–7 (DA) use the same JSON with
`"cam_v2_pd_role": "da"`. FFN ranks 8–15 (Shared FFN) use:

```json
{
  "afd": {
    "role": "ffn",
    "connector": "CAMAsyncAFDConnector",
    "async_dp": true,
    "compute_gate_on_attention": true,
    "host": "10.0.0.1",
    "port": 6239,
    "num_attention_ranks": 8,
    "num_ffn_ranks": 8,
    "ffn_compute_backend": "mega_ffn",
    "mega_ffn_execution_mode": "persistent",
    "connector_extra_config": {
      "cam_version": "v2",
      "cam_v2_pd_role": "shared_ffn",
      "attention_topology": "mixed",
      "num_pa_dps": 4,
      "attn_ranks_per_dp": 1,
      "dispatch_dtype": "bf16",
      "dynamicQuant": 0
    }
  }
}
```

Each rank's vLLM DP/TP placement must match its PD role; a mismatch fails
startup with `CAM V2 PD {role} requires role=..., DP=..., TP=...`.

| PD role | Global ranks | Process group DP | Windows per source |
| --- | --- | --- | --- |
| pa | 0–3 | 4 | 1 |
| da | 4–7 | 4 | 2 with two-way DBO |
| shared_ffn | 8–15 | 8 | One registered owner per source group |

Keep the global Attention count at eight. The V4.1 DBO check uses only the
DA placement for the local DP size. Enable native DBO on DA with eager TP1,
two microbatches and CPU Engram offload without DP sharing or cross-DP
embeddings, through Attention CLI flags, not connector extra config.
Admission does not guarantee the scheduler will split a batch.

Communication windows. PA sources dispatch in rounds bounded by
`pa_comm_round_tokens` (default and maximum 32768 tokens per round; the
session divides the budget across the DP width). PA receive rows are sized
from that budget through the `BATCH_SIZE_FACTOR` environment override
(default 1.2, allowed from 1 up to the routing top-k). DA uses fixed
512-token windows; the number of windows per DA source is the DA microbatch
count negotiated at startup, at most three, and vLLM's explicit DBO mode
fixes it at two. A DA rank caps its receive capacity at one window. The
shared-FFN ranks hold one registered owner per source group. The HCCL domain
window follows `hccl_buffer_size` and `HCCL_BUFFSIZE` as on V1; when set it
must be identical on all 16 ranks.

MegaFFN backend. `mega_ffn_execution_mode` accepts only `persistent`, and
`ffn_compute_backend=mega_ffn` requires `CAMAsyncAFDConnector` with
`async_dp=true` and `compute_gate_on_attention=true`. With V2, Persistent
additionally requires the mixed PA/DA topology and `dispatch_dtype=bf16`,
runs eager only, and needs the A5 registered BF16 connector. The V1 Pull
Mega path (`ffn_mega_moe=true`) requires `dynamicQuant=1` and is therefore
not combinable with V2; `megaffn_core_config` likewise applies to the
registered MegaFFN service only, never to V2.

Build dependencies. Build the plugin from source with the CAM V2 owner
enabled (the pinned DeepEP checkout must be a git repository at revision
`f5ea3045ba7f5c181b10f804f1eabd572db7b431`; the build stages sha-pinned host
headers from it):

```bash
SOC_VERSION=950 AFD_BUILD_ASCEND_OPS=1 AFD_CAM_V2_ENABLE=1 \
AFD_CAM_V2_DEEPEP_SOURCE=/path/to/deep_ep \
python -m pip install -v --no-build-isolation --no-deps -e .
```

`AFD_CAM_V2_ENABLE` compiles the CAM V2 owner and its bindings into
`afd_plugin._C_ascend`; a build without it has no V2 provider. At runtime the
provider library `libafd_async_opapi_v2.so` is resolved from
`AFD_CAM_V2_OPAPI_LIB_PATH` or from the vendor roots under
`ASCEND_CUSTOM_OPP_PATH` and the plugin's
`_cann_ops_custom_v2/vendors/afd-plugin-v2/op_api/lib/`; exactly one
candidate must match. V1 builds stay as in [Requirements](#requirements)
and load no CAM V2 artifacts.

All FFN services must report ready before Attention can submit. Shutdown
drains both source groups before stopping Persistent and releasing the two
owners. A failed fence retains resources. KV transfer and request routing
between PA and DA are separate deployment responsibilities.

### Eager DSpark with CAM V2

Use `--enforce-eager` and `dynamicQuant=0`. Add the same draft configuration
to every DA and shared FFN process. For example, when the checkpoint includes
the draft weights, pass the following option to each launch command.

```bash
--speculative-config "{\"method\":\"dspark\",\"model\":\"$MODEL\",\"num_speculative_tokens\":4,\"enforce_eager\":true}"
```

With MooncakeHybridConnector, configure the same DSpark draft on PA and DA
so that both sides allocate matching KV groups. CAM alone can also serve
a target-only PA if the KV transport supports that layout. Keep DBO off on F.
V4.1 PA and DA can use two-way target DBO with PCP=1 and shared CPU tables under the
[Engram requirements](../design/module/compatibility_and_patches.md#experimental-v41-engram-microbatching-on-ascend).
The draft runs on the merged batch. Keep the DA scheduler budget within
512 rows per Attention rank and leave room for all draft queries.

V4 requires matching target and draft routing geometry. V4.1 permits a
smaller draft with the same hidden size. Both expert counts must divide
evenly across F ranks. For a 384-expert Top-6 target and a 128-expert Top-3
draft on two F ranks, draft ID 64 maps to CAM ID 192. Three distinct
zero-weight routes fill the remaining columns. Dispatch and Combine share
these IDs. The registered layer table covers target and draft together
and holds at most 64 layers.

Native MXFP4 keeps separate target and draft weight banks. V2 Persistent
uses the same expert stride for every layer, so budget HBM for a full
target-width bank per draft layer. In the example, each F stores 64 draft
experts and 128 zero-filled slots per draft layer. V1 retains compact
draft weights.

### Illegal combinations and configuration constraints

Configuration is rejected at parse or validation time with these errors:

| Rejected configuration | Startup failure |
| --- | --- |
| `cam_version` set to anything but `v1`/`v2` | `cam_version must be v1 or v2` |
| `cam_version` under another connector | `cam_version requires CAMAsyncAFDConnector` |
| `cam_version=v1` together with `cam_v2_pd_role` | `cam_version=v1 conflicts with cam_v2_pd_role` |
| `cam_version=v2` without `cam_v2_pd_role`, or any other role value | `cam_version=v2 requires cam_v2_pd_role pa, da or shared_ffn` |
| `pa`/`da` on an FFN process, or `shared_ffn` on Attention | `cam_v2_pd_role=da requires role=attention` (likewise `shared_ffn` requires `ffn`) |
| a V2 option without `cam_v2_pd_role` | `CAM V2 settings require cam_v2_pd_role` |
| V2 with `dynamicQuant=1` | `CAM V2 requires dynamicQuant=0` |
| `dispatch_dtype` other than `mxfp8`/`bf16` | `dispatch_dtype must be mxfp8 or bf16` |
| `attention_topology` other than `mixed`/`pa`/`da` | `attention_topology must be mixed, pa or da` |
| `num_pa_dps` without `attention_topology=mixed` | `num_pa_dps requires mixed attention_topology` |
| `pa_comm_round_tokens` above 32768 | `pa_comm_round_tokens must be <= 32768` |
| `ffn_mega_moe=true` with `dynamicQuant=0` (hence with V2) | `ffn_mega_moe requires dynamicQuant=1` |
| unknown `connector_extra_config` key | `unknown AFD async connector_extra_config field(s): ...` |

Beyond the table: CAM async always requires `async_dp=true` and
`compute_gate_on_attention=true`, DBO/ubatching requires the Attention role,
`ffn_compute_backend` must be `native` or `mega_ffn`, and V2 requires
PP=DCP=1 with each role's configured rank count equal to its DP x TP size.

### Confirming the CAM version from startup logs

Every Attention and FFN rank logs one banner when the connector initializes:

```text
CAM version=v1 role=attention rank=0 backend=native mode=native dispatch=dynamicQuant=1 transport=push
CAM version=v2 role=pa rank=0 backend=mega_ffn mode=persistent dispatch=bf16 transport=registered_buffer
```

Search each role's log for `CAM version=`. The first field is the CAM
version; `role` prints the AFD role on V1 and the PD role on V2; `dispatch`
prints `dynamicQuant=N` on V1 and the V2 `dispatch_dtype` on V2; `transport`
is the negotiated session (`push`, `pull` or `registered_buffer`).

V2 ranks then log per-owner registrations that only the V2 path emits, for
example on a PA rank and a DA rank (`physical_device` is the resolved
physical device ID, so it may differ from the world rank):

```text
CAM V2 PD transport registered path=pa role=pa rank=0 physical_device=0 network_layer=1
CAM V2 PD transport registered path=da role=da rank=4 physical_device=4 network_layer=1
```

The examples above use Layer 1 CLOS, the default when `EP_HCCL_NET_LAYER`
is unset or set to `1`. For single-node Layer 0 mesh, export
`EP_HCCL_NET_LAYER=0` on **all Attention and FFN ranks** before startup.
Each participating pair needs a direct link supporting both UB_CTP and UB_MEM.
Check that every owner logs `network_layer=0` for mesh or `network_layer=1`
for CLOS. Do not mix layers. Restart all ranks to change the setting.
See the [CAM V2 regression guide](../../tests/e2e/operators/CAM_V2_REGRESSION.zh.md)
for mesh checks.

With `dispatch_dtype=mxfp8`, each owner also logs
`CAM V2 MXFP8 owner rank=... path=... registered_bytes=...`, and shutdown
logs `CAM V2 PD role owners released rank=...`. A V1 Mega deployment instead
prints the `Async CAM layered GMM quant=... layers=...` banner described in
[W4A8 and W8A8 layered GMM](#w4a8-and-w8a8-layered-gmm).

## Native DBO and Async CAM ubatching

### vLLM native DBO

For eager DeepSeek-V4 Attention at any DP size, enable native DBO explicitly:

```text
--enable-dbo
--dbo-decode-token-threshold <N>
--dbo-prefill-token-threshold <N>
```

`--ubatch-size 2` is also normalized to DBO on this Async Attention path.
Do not enable native DBO on FFN. FFN consumes independent CAM work items and
never joins Attention's DBO thread schedule. Native thresholds select eligible
prefill/decode batches and must be at least the microbatch count. Native slicing determines token and request ranges,
including parent padding and requests crossing a microbatch boundary. The model
owns SP padding and each owner's layout restoration/TP collectives.

For a CAM V2 DA source, explicitly enabled native ubatching keeps its existing
width of one through three logical microbatches. The optional
`connector_extra_config.window_count` chooses the number of physical transport
buffers; when omitted it defaults to the DA stage count, and one means that the
stages reuse a retired shared window. PA always owns one physical window even
when two logical microbatches are active. Startup negotiation derives
`max_inflight` from those buffers and admits no more concurrent transactions
than the advertised window count.

The connector keeps configuration, topology, HCCL, payload validation and
lifecycle coordination in `async_cam.py`. Its Push session keeps a FIFO per
stage. Both sessions live in `async_cam_runtime/async_cam_session.py`. Pull owns one window
across stages, native publish/combine, device status and shutdown coordination.
The session is selected once at construction. Attention uses the existing
connector entry points; FFN uses separate receive/send for Push, or Mega's fused
transaction for Pull. Graph execution remains in the FFN ModelRunner.

CAM has one physical window per Attention rank. Before another ubatch sends,
a native peer receive hook completes the preceding raw receive with its owner's
explicit transfer context. The resumed owner restores layout and adds shared
expert output. The final native context exit drains any remaining receive hook.
Each call sends and receives once; transfer errors require restarting the A/F
group rather than retrying inside the executor.

### Attention DP1 compatibility

DP1 uses the same native slicing, child attention metadata, execution and merge
as DP > 1. The Ascend adapter extends native factory and threshold selection to
DP1 because upstream otherwise returns early there. Async child contexts start
with `dp_metadata=None`; FFN DP coordination belongs to the connector.
DP1 model correctness still needs the hardware checks in the
[NPU validation guide](../../tests/npu/README.md#native-dbo-contracts-and-device-execution).

For shape-only runtime diagnostics, set
`AFD_ASYNC_MOE_LAYOUT_LOG=1` on Attention. The log reports the parent token
extent, CAM-local slice, padding, and whether the FFN result is TP all-gathered.
It does not inspect tensor values or force a device synchronization.

## Requirements

Use Ascend 910C, the pinned stack from the
[installation instructions](../installation.md#ascend-npu-installation),
and plugin-owned source-built operators on every node.

Build the AFD operators from the repository root inside the container:

```bash
SOC_VERSION=910c AFD_BUILD_ASCEND_OPS=1 python -m pip install -v --no-build-isolation --no-deps -e .
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

The loader configures the packaged `afd-plugin` vendor directory and loads
`afd_plugin._C_ascend`. No external CAM wheel or vendor library is required.
Async CAM sends routed experts only. Attention owns shared MLP weights and
computes shared outputs in the model's token layout. DeepSeek-V4 preserves
the native shared-expert policy through `AFDDeepseekV4SharedExperts`, including
all-gather/reduce-scatter for TP-sharded weights with SP and all-reduce without
SP. Replicated weights use local SP tokens or split/gather full tokens. Shared
weights and intermediates are included in Attention memory profiling.

On 910C, when setting `connector_extra_config.hccl_buffer_size`, export `HCCL_BUFFSIZE`
to the same value on every rank (for example `HCCL_BUFFSIZE=4096` above); see
the [operator window contract](../design/npu/cam_async_routed_ops.md#communication-window-configuration).

On Ascend 950, the Store handshake checks the AFD_ASYNC protocol, lane and receive
capacities, model geometry, and effective HCCL group size across A/F ranks.
`deep_ep.AFDBuffer` owns the registered data and control windows. The eight-rank
case uses a 2048 MiB HCCL domain. AFD_ASYNC admits up to 32,768 source rows on
each Attention rank (65,536 divisible batch tokens at TP2). The case uses
8,192 batch tokens and 4,096 rows per source.

For the experimental FlashComm1/SP cases, set
`VLLM_ASCEND_ENABLE_FLASHCOMM1=1` only on Attention. Set it to `0` for plain TP
Attention and on every FFN process.

At initialization, the runtime verifies all four
`torch.ops.afd_ascend.afd_async_*` operators on 910C, or the four
`torch.ops.afd_async_op_lib.afd_async_*_arch35` operators and the registered-buffer
vendor library on Ascend 950. Missing source operators fail startup.

## Current limitations

- Attention is eager except for the DeepSeek-V4 native decode graph profile above.
  FFN FULL targets homogeneous W4A8 or W8A8 layers on A3/910C;
  see [supported configuration](../design/npu/async_ffn_runtime.md#selection-and-startup)
  and [validation commands](../design/npu/async_ffn_runtime.md#validation).
  Broader models and topologies require separate validation.
- Regular prefill and autoregressive decode steps are supported; context
  parallel execution remains outside the supported Async CAM topology.
- Native DBO requires eager Attention, two ubatches, and no speculative
  decoding. FFN keeps its independent connector-driven execution.
- Attention DP1 reuses native DBO through scoped Ascend compatibility adapters.
- ModelRunnerV2 rejects PP, PCP, and DCP.
- Routed experts should divide evenly across FFN ranks.

For startup, HCCL, CAM operator, and shutdown failures, see the
[NPU troubleshooting guide](TROUBLESHOOTING.md).

## W4A8 and W8A8 layered GMM

By default, Async CAM FFN uses two layered GMM operators.
`ffn_mega_moe=true` selects the fused Mega executor and Pull transport using
the same weight table. Startup logs its quantization, layer count and layout
as `Async CAM layered GMM`.

The intended configuration is Ascend 910C / `ascend910_93`, async CAM FFN,
Attention-side gate, `dynamicQuant=1`, eager execution (or the separately
qualified FFN FULL mode), and static expert
placement. `VLLM_USE_V2_MODEL_RUNNER=1` is required on both roles; FFN uses
its independent connector-driven runner. This path applies only to Ascend DeepSeek V4;
other models fail validation. All remote MoE layers must share geometry,
SiLU activation, quantization layout, and scaling semantics. The extractor
can represent per-channel and per-group parameters, but the pinned Ascend
loader rejects positive `group_size`; the current target is limited to
per-channel W4A8, or dynamic W8A8 with FP32 W13/BF16 W2 per-channel scales.
W8A8 uses loaded INT8 NZ tensors and a single shared zero INT32 W2 bias;
it does not require W4A8 compensation or duplicate expert weights.
Historical DSV4 Flash W4A8 layered off/on comparisons and operator traces are in the
[runtime validation record](../support.md#tested-runtime-matrix).
Per-group operator coverage does not extend the checkpoint loader to
per-group weights.
Shared experts remain on Attention. DSV4 applies routed scaling in top-k, so
FFN does not apply it again.

Layered W4A8 applies the model's `swiglu_limit` (10.0 for DeepSeek-V4) in both
eager and FULL; layered W8A8 remains unclipped. See
[computation semantics](../design/npu/async_ffn_runtime.md#computation-semantics)
and [resource lifetime](../design/npu/async_ffn_runtime.md#resource-lifetime).
Missing W4A8 `w13_scale_bias` or `w2_scale_bias`, dynamic EPLB, non-SiLU
activation, incompatible parameters, other quantizations, mixed quantization,
and heterogeneous layers fail startup with a reason. Do not synthesize missing
W4A8 compensation parameters.

The layered path uses the full dispatch-recv capacity and device expert counts. A
slice of the original metadata, or a device mapping, selects the layer; the
original metadata goes to combine-send. Empty ranks, chunks, and ubatches use
the existing communication protocol. With `AFD_CAM_OP_IO_LOG` enabled, the
path logs only Tensor shape, dtype, and device without reading metadata values.
Input field names follow the registered native operator schema.
The Async eager worker synchronizes after each complete FFN layer loop; FULL
submits a bounded batch on one stream and waits once for that batch. These
submission loops do not define request boundaries. Measure peak
memory for the capacity-sized intermediates, and set `BATCH_SIZE_FACTOR` high
enough for every whole-expert chunk.

CPU contract tests cover layer mapping, repeated layer IDs, capacity, zero
counts, parameter rejection, startup selection, and the absence of explicit
metadata D2H in the Python path. They do not establish NPU numerical
accuracy, empty-work completion, hidden synchronization, or a performance gain.
Run the compiled Meta and NPU numerical tests described in the
[testing guide](../../tests/npu/README.md#layered-operator-precision) and the
[FULL runtime checks](../design/npu/async_ffn_runtime.md#validation). Deployments require
target-device validation of completion, checkpoint accuracy and performance.

To switch from FULL to layered eager, pass `--enforce-eager` before restarting
FFN.
For performance runs, disable `AFD_CAM_OP_IO_LOG` and
`AFD_FORCE_BALANCED_TOPK_IDS`, retain the actual-path startup log, and measure
the existing group synchronization separately.

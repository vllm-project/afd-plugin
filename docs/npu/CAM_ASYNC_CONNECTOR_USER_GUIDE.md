# CAM Async Connector User Guide

`CAMAsyncAFDConnector` is the Ascend CAM-backed asynchronous connector for AFD
Attention/FFN disaggregation. It lets Attention workers compute MoE routing and
exchange routed-expert activations with independent FFN expert ranks
through CAM async dispatch/combine operators.

Use the pinned dependency pair in the
[installation instructions](../installation.md#ascend-npu-installation).
Current runtime constraints and validation evidence are summarized in the
[runtime matrix](../support.md#tested-runtime-matrix).

> [!WARNING]
> Layered Async CAM is experimental on 910C/A3. The current A5 tests used
> [Mega](CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md) and synchronous CAMP2P.
> Layered Async CAM has no device result on this runtime pair. The
> [0.34 A3 record](https://github.com/vllm-project/afd-plugin/pull/651) and
> [0.32 record](https://github.com/vllm-project/afd-plugin/pull/507)
> apply to the versions tested there.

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

Use `VLLM_PLUGINS=ascend,afd` on both roles when restricting plugin discovery.
Attention uses native Ascend ModelRunnerV2; FFN uses the independent
`AsyncNPUFFNModelRunner`. Neither role selects or falls back to MRV1. Use the pinned vLLM/vLLM-Ascend pair in the installation instructions.

The V2 Async CAM contract is:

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
existing upstream KV connector. The historical [A3 comparison](../support.md#earlier-validation)
used `MooncakeHybridConnector` with a native full-draft P. Draft Graph
requires target Graph because native target capture owns the draft capture
lifecycle.
Attention DPs remain independent. Each Attention TP group uses the existing
CAM token split and output gather; set `attn_ranks_per_dp` to Attention TP
on both roles.

Native Ascend owns graph inputs, batch buckets, attention-parameter updates and
replay. Ineligible batches, including prefill, retain native eager fallback.
`FULL` is also accepted and resolved by the native attention backend; the
current DSV4 backend resolves it to `FULL_DECODE_ONLY`. The historical
A3 run used compilation mode 0 to disable Dynamo while retaining ACL graph
capture. This profile requires separate validation on the current stack.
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

One MoE layer follows this sequence:

1. Attention computes top-k expert IDs and weights.
2. `async_dispatch_send` sends hidden states and routing IDs into the CAM group.
3. Each FFN rank calls `async_dispatch_recv` and receives its routed expert
   tokens, compact metadata, per-expert counts, and optional dynamic-quant scales.
4. The FFN worker executes its local routed experts; Attention computes shared experts.
5. `async_combine_send` returns those outputs with the dispatch metadata.
6. Attention calls `async_combine_recv`; CAM routes, weights, and combines the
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
| `dynamicQuant` | `int` | `0` | Use `1` for quantized V4 and `0` for experimental 910B3 V2-Lite BF16 Push. BF16 requires `attn_ranks_per_dp=1` on both roles, at most 65,535 rows per source, and an even partition of 64 experts across at least two FFN ranks (at most 1,024 physical groups). |
| `ffn_mega_moe` | `bool` | `false` | Selects Mega FFN with Pull transport; requires `dynamicQuant=1` and the same setting on all A/F ranks. See the [Pull execution session](../design/npu/async_ffn_runtime.md#opt-in-pull-execution-session). |
| `attn_ranks_per_dp` | `int` | `1` | Positive Attention TP rank count per DP replica. It is the CAM Attention grouping width and is independent of the FFN process's local TP size. |
| `hccl_buffer_size` | `int` | unset | Positive CAM HCCL buffer size in MB. The override applies only to the `afd_async_cam` communication domain. When unset, HCCL uses `HCCL_BUFFSIZE`, then its built-in default. Configure the same value on every Attention and FFN rank in the domain. |

For a DP+SP deployment such as DP3TP2 Attention + DP2TP1/EP2 FFN, set
`VLLM_ASCEND_ENABLE_FLASHCOMM1=1` only on Attention and explicitly set it to
`0` on FFN. Attention then holds contiguous TP-local sequence shards. For plain
DP+TP Attention, leave FlashComm1 disabled on both roles. In either case, FFN
consumes expert-routed CAM work items and may independently use TP1.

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

Use Ascend 910C with a compatible 910C toolchain, the
[pinned source revisions](../installation.md#ascend-npu-installation)
and plugin-owned source-built operators on every node. The A5 image and
operator package in the installation record are specific to 950DT.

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

When setting `connector_extra_config.hccl_buffer_size`, export `HCCL_BUFFSIZE`
to the same value on every rank (for example `HCCL_BUFFSIZE=4096` above); see
the [operator window contract](../design/npu/cam_async_routed_ops.md#communication-window-configuration).

For the experimental FlashComm1/SP cases, set
`VLLM_ASCEND_ENABLE_FLASHCOMM1=1` only on Attention. Set it to `0` for plain TP
Attention and on every FFN process.

At initialization, the runtime verifies all four
`torch.ops.afd_ascend.afd_async_*` operators and logs the plugin version and
actual vendor library path. Missing source operators fail startup.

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
configured FFN FULL mode), and static expert placement. FFN uses
its independent connector-driven runner. This path applies only to Ascend DeepSeek V4;
other models fail validation. All remote MoE layers must share geometry,
SiLU activation, quantization layout, and scaling semantics. The extractor
can represent per-channel and per-group parameters, but the pinned Ascend
loader rejects positive `group_size`; the current target is limited to
per-channel W4A8, or dynamic W8A8 with FP32 W13/BF16 W2 per-channel scales.
W8A8 uses loaded INT8 NZ tensors and a single shared zero INT32 W2 bias;
it does not require W4A8 compensation or duplicate expert weights.
See the [earlier A3 results](../support.md#earlier-validation) for the
DeepSeek-V4-Flash W4A8 layouts tested on vLLM 0.34.0.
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

## Local Ascend 910B3 BF16 model port

The local 910B3 target uses the four Push operators with the A2 HCCL combined
window layout and the AICPU control-task lifecycle. Build with
`SOC_VERSION=ascend910b`. Before distributed initialization, both workers
check for an A2 build and a visible `Ascend910B3` device. Other hardware
is rejected for BF16 Push. The quantized V4 path on A3 is unchanged.

The DeepSeek-V2-Lite adapter requires BF16, TP1,
static EP, `dynamicQuant=0`, no draft, and `ffn_mega_moe=false`. It keeps
layer 0, routing, and shared experts on Attention. Only the 26 routed expert
blocks run on FFN. The BF16 executor uses the received device layer ID to
supply counts to CANN grouped matmul and applies SwiGLU between projections.
Before HCCL startup, BF16 Push checks both the Attention return window and
the FFN dispatch window, including their final 32-byte slots. All peers must
agree on the window size. Set `HCCL_BUFFSIZE` in MiB on every rank and match
any `hccl_buffer_size` override to it. With neither setting, BF16 Push assigns
the host tiler's default of 408 MiB to the group. For 2A2F with 4,096 rows,
hidden size 2,048 and top-k 6, even 96 MiB is too small for the Attention
payload plus metadata. Use at least 97 MiB for that layout.

### Stopping a 910B3 BF16 Push deployment

Rebuild the CAM operators and deploy the same plugin and operators on both
roles. The BF16 TP1 service polls for a bounded time so an idle FFN can
finish a replay batch. An idle receive sets all expert counts to zero and
skips the reply. A real dispatch with zero local expert rows still gets its
reply. Graph warmup and the quantized V4 path retain blocking receives.

Give both vLLM servers time to drain. On the tested 4A4F MP deployment, set
`VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=25` in both environments and pass
`--shutdown-timeout 35` to both servers. Increase the timeouts for longer
requests. A zero server timeout requests an immediate abort.

Stop new requests and send SIGTERM to both server processes within the
grace period. Attention finishes outstanding combines and synchronizes the
device before announcing that it has stopped dispatching. FFN continues
serving until all Attention ranks have announced this, then finishes its
current batch. All ranks rendezvous before releasing the communication
windows. Stopping only FFN while leaving Attention running can exhaust the
grace period.

If a combine is pending or device synchronization fails, Attention retains
its communication resources and reports the error through the shared Store
without announcing quiet. If the Store itself is down, the original error
remains visible locally and peer notification cannot be guaranteed.

### Experimental 910B3 BF16 Layered GMM

Build the device kernels from the plugin root with
`bash csrc/npu/layered_bf16/build.sh` after the CAM build. Set
`ASCEND_HOME_PATH`, `PYTHONHOME` and `SP` (Python site-packages) for the
matching CANN and torch-npu installation. This implementation uses device
layer indices, fused gate/up and SwiGLU, and a separate down projection.
The current shape is 26 routed layers, 16 local experts, 2048 hidden
dimensions, 1408 intermediate dimensions and 1–256 or 4096 receive rows.
Without the optional library or outside these capacities the BF16 runner
keeps native BF16 grouped matmul. Automatic selection requires Ascend910B3.
Use ND BF16 weights on all layers. Disable NZ conversion for these weights.
An installed library must export the v1 ABI and every FFN rank must load the
same build. Incompatible binaries and non-ND weights fail during startup.

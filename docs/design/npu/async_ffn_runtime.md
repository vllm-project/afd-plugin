---
title: MRV2 Async CAM FFN eager/FULL runtime
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/v1/worker/npu/async_ffn_model_runner.py"
  - "afd_plugin/v1/worker/npu/ffn_worker.py"
  - "afd_plugin/connectors/npu/async_cam.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/**"
  - "afd_plugin/ffn_faas/**"
depends_on:
  - "../module/ffn_runtime.md"
  - "../module/connector_contracts.md"
  - "../module/execution_platforms.md"
validation_paths:
  - "tests/unit/v1/worker/test_async_ffn_graph.py"
  - "tests/unit/v1/worker/test_async_ffn_runtime.py"
  - "tests/unit/connectors/npu/test_async_cam.py"
  - "tests/unit/connectors/npu/test_async_cam_session.py"
  - "tests/unit/connectors/npu/test_async_cam_startup.py"
  - "tests/unit/connectors/npu/test_async_cam_startup_wiring.py"
  - "tests/npu/async_cam_runtime.py"
  - "tests/e2e/models/deepseek_v4_flash/ffn_graph.py"
upstream_refs:
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
verified_platform_refs:
  - "Historical Ascend A3/910C DeepSeek-V4 Flash W4A8/W8A8 eager and FULL evidence in PR #651 and docs/support.md"
related_issues:
  - "#129"
last_reviewed: 2027-01-01
---

# MRV2 Async CAM FFN eager/FULL runtime

FULL captures one routed-expert transaction: dispatch receive (DR),
W4A8/W8A8 FFN, and combine send (CS). Attention uses MRV2 eager or native target decode graphs.

`AsyncNPUFFNModelRunner` owns Async CAM model loading, eager/FULL transactions
and receive-safe resource release independently of the synchronous CAMP2P
`AFDNPUFFNModelRunner`. The FFN worker selects the owner from the connector.

## Selection and startup

This implementation targets 910C with homogeneous DeepSeek-V4 W4A8 or
W8A8 layers, `dynamicQuant=1`, static expert placement, F TP=1 and
Attention-side gating. The [current source pair](../../installation.md#ascend-npu-installation)
uses native MRV2. Its [950DT results](../../support.md#ascend-950dt-results)
do not cover this connector. Attention normally uses `--enforce-eager`. The
[target Attention graph](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#deepseek-v4-target-attention-graph)
profile accepts `FULL` or `FULL_DECODE_ONLY`, with native graph-mode resolution.
Attention-local FlashComm1/SP and native PD can be combined with the graphs.
DSpark draft may remain eager or use its native graph alongside target graph.
Historical device runs used compilation mode 0. Other modes remain unverified. Other model-based drafts and MTP remain unsupported.
Attention may enable native DBO under the
existing two-microbatch constraints. Enable native DBO only on Attention; FFN
consumes CAM work items without joining Attention's DBO thread schedule.
The [0.34 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651)
documents the A3 Async CAM and DSpark cases. The historical
[0.32 validation record](https://github.com/vllm-project/afd-plugin/pull/507)
describes an earlier W4A8 eager/FULL fixture and its graceful-exit failures.

On F, omit `--enforce-eager` and pass
`--compilation-config '{"cudagraph_mode":"FULL"}'`. To select eager explicitly,
use `--enforce-eager`. Unsupported FULL configurations and mismatched transport
parameters fail startup; there is no automatic eager fallback. Piecewise and
decode-only graph modes are rejected.

DeepSeek-V4 DSpark uses this same F graph for target and draft routed experts.
The combined layer table and startup agreement cover target0–42/draft43–45;
all layers must share the same W4A8 or W8A8 layout. Native P loads the complete
draft model. Target Attention may use the native decode graph; the draft can
remain eager or use its native query Graph. DSpark excludes DBO; see the
[DSpark recipe](../../../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md).

W8A8 reuses the loaded INT8 NZ weights, FP32 W13 scales and BF16 W2 scales.
The native static expert loader retains the FP32 scales. The AFD adapter no
longer needs to reconstruct them.
It needs no W4A8 compensation. The W2 binding requires per-layer bias entries,
so the executor shares one zero INT32 bias across all layers; with 32 local
experts and hidden size 4096 this is 0.5 MiB per F rank. The executor performs
no host layer read or per-transaction weight conversion. W4A8 retains its
existing packed INT4 weights and compensation path. Mixed quantizations do
not form a single layered table.

`BATCH_SIZE_FACTOR` determines the existing native receive capacity. Push must
cover the dispatched TP-group token envelope; Pull can split rows across rounds.
FULL additionally requires per-source indices to fit the compact uint16 bound. All F ranks must agree on execution mode
and static executor layout through the rendezvous Store before HCCL creation.

The shared `cam_receive_capacity()` validates the factor's native-compatible
literal and range `(0, 1]`, applies float32 rounding, and rejects capacities
below one row. Eager and FULL use this same calculation. Push must fit the
whole dispatch envelope; Mega/Pull can split receive rows across rounds.

Worker admission validates local execution, quantization, topology and capacity
before native device initialization. Model/draft configuration is resolved at
that boundary; device capabilities are checked before weight loading. The
standalone runtime harness explicitly performs the applicable admission before
constructing its connector/Runner. Loaded-weight construction failures still
reach peers through the existing FFN plan.

FULL Startup compares peer plans and transport signatures, checks the additional
uint16 row bound, runs a paired eager communication warmup across all A/F ranks, captures one graph per F, then waits for the F
receive threads to announce readiness. Every A rank participates concurrently
in cold MC2 initialization. Output comparison belongs to tests. Startup failures
are published to peers, including F ranks that join after an A timeout.

Service readiness requires an available A API and loaded F workers with capture
and receive loops ready. The baseline F EngineCore runs a connector daemon;
F HTTP API initialization is not a readiness requirement.

## Capture boundary and ownership

By default, the runner owns capture/replay, weights, stable buffers, a private graph pool
and one execution stream. The connector owns HCCL, payload validation and
communication lifecycle coordination. Its Push session owns per-stage queues;
its Pull session owns a single window, native publish/combine, device status
and quiet/drain/stopped. The host-only `AsyncCAMGraphStartup`
coordinator owns Store negotiation, stage waits and failure propagation; it owns
no device resources or threads. A captured transaction receives activations, scales, expert counts
and the original return metadata from DR. Device-side layer selection uses
`batch_info[2]`, through the existing mapping or a one-element clone. The same
metadata goes to CS; host code does not select the layer or copy per-item inputs.

| Resource | Owner |
| --- | --- |
| DR outputs and original metadata | Runner's retained payload/context |
| Layer-index tensor, FFN intermediates and output | Runner |
| CS completion tensor | Retained transfer state |
| Weights and scale/compensation lists | Runner's model and executor |
| Captured native workspace | Graph's private allocator pool |
| HCCL group and final communication cleanup decision | Connector facade |
| Communication arguments/windows and pending routing references | Selected Push/Pull session |

Each business batch submits as many replays as there are loaded FFN layers,
then waits once for device completion. This is a bounded submission count,
not a request boundary: each DR independently selects available work. Replays
reuse stable buffers in stream order. There is no per-transaction Store poll,
host metadata read or cancellation protocol.

Changing weights, layout, capacity or topology requires fresh workers. There
is no graph cache, online weight replacement or partial-rank restart.

## Resource lifetime

With default Push transport, a host event stops further batch submissions. Graph reset and model/communicator
release are permitted only after the receive thread exits normally and device
completion is confirmed. Partial capture, partial launch, execution failure or
a still-live receive thread retains resources for process cleanup. A failure
cannot be cleared by a health check or receive-thread restart.

The original DR cannot be cancelled. An idle receive or incomplete batch can
remain blocked after requests finish; stopping the host event does not interrupt
already submitted work. Such services require process-level cleanup. This change
does not guarantee graceful idle shutdown or all A/F processes exiting with code
zero. Test reports distinguish successful inference from cleanup, and forced
termination must not be described as normal shutdown. Single-stream eager and synchronous
stopping policies retain their connector/process-level cleanup boundaries.

### Opt-in Pull execution session

`connector_extra_config.ffn_mega_moe=true` on every Attention and FFN rank
selects MegaMoE and its dedicated Pull transport; Push remains the default.
Pull is not a standalone transport option: there is no `dispatch_mode` setting
or separate pull DispatchRecv/CombineSend operator. MegaMoE requires
`dynamicQuant=1` and per-channel W4A8 or W8A8 weights; per-group weights are
unsupported.

The connector owns its execution session and all Pull status/Store handshakes.
Attention fences pending dispatch at `attention_step()` exit. FFN keeps serving
until every Attention source is quiet, drains active work, then publishes stopped;
only then may Attention and FFN release their communication resources. Failed
handshakes retain those resources. Standalone `close()` also validates shutdown
status before release. Eager delegates Session validation to connector close;
FULL also validates before graph reset. These protect separate resource-release
boundaries without relocating the hot-path fence.

The worker notifies the runner of receiver exit only after drain and receiver
finish succeed. Pending or failed graph work blocks that notification and
resource release. Evidence readers use the read-only `receiver_exited` property.

## Computation semantics

For W4A8, FULL and layered eager forward the same model `swiglu_limit` to W13.
A positive `L` clamps gate above at `L` and up to `[-L, L]` before SiLU gating and output
quantization. Zero disables clipping. DeepSeek-V4's configured `10.0` therefore
applies on both execution paths. The limit is a host scalar fixed at graph
capture; layer selection remains controlled by the device `layer_index` tensor.
Layered and Mega W8A8 retain unclipped computation regardless of the model
`swiglu_limit`; the executors pass zero and the native W8A8 Plan skips clamp.
Native Mega W4A8 applies the limit in its MC2 ACT epilogue and bounded-column
fallback. Native W8A8 uses an INT8 GEMM with INT32 intermediate results and a
bounded-column activation; weight scales stay FP32 for W13 and BF16 for W2.
Both plans share Pull transport and the BF16 return path. W8A8 applies weight
and token scales in Vector before activation, preserving the Layered rounding
sequence. The mode is selected once through `config[11]` (1=W4A8, 2=W8A8).

One native Pull Mega launch selects a layer and drains one source transaction.
Receive capacity follows ordinary CAM (`int(262144 * BATCH_SIZE_FACTOR)`,
default 262144 rows), and only transactions exceeding this capacity use
multiple device rounds; capacity is independent of the MC2 matrix tile size,
so callers must not launch once per receive round. The workspace allocation ABI
and Attention Combine interface are unchanged. For W4A8 intermediate widths up
to 3072, ACT directly uses the installed MC2 W4A8 two-stage UB epilogue and
expert-group synchronization; wider supported W4A8 rows and W8A8 use
bounded-column activation. Return-address caching is bounded independently of
receive capacity. Large capacity reserves HBM scratch without computing padded
rows; for H4096/I2048 the default capacity needs about 12.5 GiB per FFN
executor, excluding weights and communication windows (including a 2 GiB buffer
for BF16 output staging).

The synthetic transport fixture accepts `--quantization W8A8 --swiglu-limit 0`
or `--swiglu-limit 10`; W8A8 ignores either model limit. Save matching Layered
eager outputs with `--save-outputs`,
then compare Mega eager and `--full-graph` using `--reference-outputs`; add
`--boundary` to exercise receive rounds, sparse experts and poisoned scratch.

## Validation

Use the pinned stack and native artifacts built from the same baseline sources.
The real-model fixture defaults to DeepSeek-V4 Flash per-channel W4A8 on
A3/910C, 4A/4F, A TP4, F TP1, receive capacity 128 and DBO disabled. Select
4A/8F with `--ffn-ranks 8` and twelve device IDs for a larger W8A8 checkpoint;
this topology still needs target-device validation. Synthetic per-group
coverage does not qualify loading real per-group checkpoints.

- Host contracts: `tests/unit/connectors/npu/test_async_cam.py`,
  `tests/unit/connectors/npu/test_async_cam_session.py`,
  `tests/unit/connectors/npu/test_async_cam_startup.py`,
  `tests/unit/v1/worker/test_async_ffn_graph.py`,
  `tests/unit/v1/worker/test_async_ffn_runtime.py`, and
  `tests/unit/connectors/npu/test_async_cam_startup_wiring.py`; fakes verify host ordering and
  ownership, not device execution.
- Finite native comparison: `tests/npu/async_cam_runtime.py`. Run eager with
  `--save-outputs PREFIX`, then FULL with `--full-graph --reference-outputs PREFIX`,
  keeping other arguments identical. `--boundary` covers chunking and poisoned
  unused capacity; `--attn-ranks 2` covers different Attention sources. The test
  supplies finite work counts, compares outputs and checks captured addresses.
  For Pull, add `--mega --idle-shutdown` to both eager and FULL runs so the
  fixture exercises the real worker drain/finish handshake. Compare FULL to its
  matching ON eager reference separately from the OFF-to-ON numerical check.
- Real MRV2 generation: the bounded 4A/4F fixture below. Its test observers add
  synchronization for functional evidence, so it is not a performance test.

```bash
python -m tests.e2e.models.deepseek_v4_flash.ffn_graph \
  --mode eager --mega --model /path/to/checkpoint --afd-host "$AFD_HOST" \
  --devices 0,1,2,3,4,5,6,7 --output-dir /path/to/on-eager-evidence
python -m tests.e2e.models.deepseek_v4_flash.ffn_graph \
  --mode full --mega --model /path/to/checkpoint --afd-host "$AFD_HOST" \
  --devices 0,1,2,3,4,5,6,7 --output-dir /path/to/on-full-evidence \
  --reference-dir /path/to/on-eager-evidence
python -m tests.e2e.models.deepseek_v4_flash.ffn_graph \
  --mode eager --model /path/to/checkpoint --afd-host "$AFD_HOST" \
  --devices 0,1,2,3,4,5,6,7 --output-dir /path/to/off-eager-evidence \
  --reference-dir /path/to/on-eager-evidence
```

The fixture saves inputs, generated tokens, actual runner identities and per-rank
execution evidence. FULL must capture once per F, replay during requests and
match eager tokens.
Batch-end metadata samples do not prove per-layer coverage.
Inference results and cleanup are recorded separately; remaining owned processes
or failed requests block acceptance. Validation evidence must identify the
source and native artifacts actually deployed.

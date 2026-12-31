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
  - "afd_plugin/v1/worker/npu/ffn_compute_backend.py"
  - "afd_plugin/v1/worker/npu/ffn_worker.py"
  - "afd_plugin/connectors/npu/async_cam.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/**"
depends_on:
  - "../module/ffn_runtime.md"
  - "../module/connector_contracts.md"
  - "../module/execution_platforms.md"
validation_paths:
  - "tests/unit/v1/worker/test_async_ffn_graph.py"
  - "tests/unit/v1/worker/test_async_ffn_runtime.py"
  - "tests/unit/v1/worker/npu/test_ffn_compute_backend.py"
  - "tests/npu/async_cam_runtime.py"
  - "tests/e2e/models/deepseek_v4_flash/ffn_graph.py"
upstream_refs:
  - "vLLM 62d4bc3c and vLLM-Ascend 7dcdb690"
verified_platform_refs:
  - "Ascend A3/910C: deployment-specific evidence in docs/support.md"
last_reviewed: 2026-12-29
---

# MRV2 Async CAM FFN eager/FULL runtime

On A3, FULL captures one routed-expert transaction: dispatch receive (DR),
W4A8/W8A8 FFN, and combine send (CS). Attention uses MRV2 eager or native target decode graphs.

`AsyncNPUFFNModelRunner` owns Async CAM model loading, eager/FULL transactions
and receive-safe resource release independently of the synchronous CAMP2P
`AFDNPUFFNModelRunner`. The FFN worker selects the owner from the connector.

## Selection and startup

On A5/950, `dynamicQuant=0` selects BF16 AFD_ASYNC communication and the native
DeepSeek-V4-Flash W4A8MXFP MLP. A compute slice can span layers. The executor
selects weights for each layer and passes the aligned row counts for its local
experts. The return is written to the owner's `combine_x` at the original
physical offsets. An empty slice still completes ComputeReady and CombineSend.
[Eight-NPU case](../../../tests/e2e/README.md#dsv4-flash-async-cam-on-ascend-950-local-8-npus).

The compact Push and Pull paths target the [pinned Ascend A3 stack](../../installation.md#ascend-npu-installation)
with vLLM 0.34, using
homogeneous DeepSeek-V4 W4A8 or W8A8 layers, dynamicQuant=1, static expert placement,
F TP=1 and Attention-side gating. Both roles select
`VLLM_USE_V2_MODEL_RUNNER=1`. Attention normally keeps `--enforce-eager`; the
[target Attention graph](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#deepseek-v4-target-attention-graph)
profile accepts `FULL` or `FULL_DECODE_ONLY`, with native graph-mode resolution.
Attention-local FlashComm1/SP and native PD can be combined with the graphs.
DSpark draft may remain eager or use its native graph alongside target graph.
Device qualification uses compilation mode 0; other compilation modes have not
been validated. Other model-based drafts and MTP remain unsupported.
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

`connector_extra_config.ffn_mega_moe=true` selects Pull; Push remains the default.
The connector owns its execution session and all Pull status/Store handshakes.
For online-capable recovery groups only, Attention writes quantized rows to
the destination FFN's local inbox. Each FFN reserves one slot per Attention
rank in its existing input window. A slot holds the original header, reserved
error lines, counts and payload, preserving global expert prefixes and row
stride. Its size in bytes is
`64 * (7 + F) + align64(8 * F * E) + N * K * (H + 512)`, where F is the
FFN rank count, E experts per FFN, N source token capacity, K top-k and H
hidden size. For TP2, N is half the maximum batch token budget, and
each physical Attention rank owns a slot. Validate the entire set against
the configured and actual window. The FFN advances one sequence per TP
domain, selecting only after all shards have committed the expected sequence,
epoch and layer. Incomplete domains are skipped, including during shutdown.
The fused executor keeps each shard's prefix and BF16 return address separate.

Each source has only one outstanding transaction. All lanes finish payload
stores before the owner publishes counts and header, with COMMIT last even
for empty destinations. An interrupted publication can commit on a subset
of FFNs. Each FFN selects only its own committed slots; it never reads peer
Attention memory for control, metadata or inputs. Return rows, errors and
flags are still stores to Attention. Local slots do not protect writes to a lost
peer; see [known limitations](../../support.md). Legacy sessions keep Attention-local publication.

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
fallback. The [MC2 header adapter](../../../csrc/npu/README.md#pull-mega-mc2-dependency)
matches the fallback's rounding: take the reciprocal of the rounded
`absmax / 127` scale for nonzero rows, then cast FP32 to FP16 before INT8.
The batched epilogue uses the same rule for each maximum and both tile
conversions. Native W8A8 uses an INT8 GEMM with INT32 intermediate results and a
bounded-column activation; weight scales stay FP32 for W13 and BF16 for W2.
Both plans share Pull transport and the BF16 return path. W8A8 applies weight
and token scales in Vector before activation, preserving the Layered rounding
sequence. The mode is selected once through `config[11]` (1=W4A8, 2=W8A8).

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

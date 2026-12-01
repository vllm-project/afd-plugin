# DeepSeek-V4-Flash on A5 with asynchronous Mega

The connector is now named `CAMAsyncMegaAFDConnector` and requires
`afd.async=true`. The work branch is
`feature/a5-async-megamoe`, rebased onto `main@0ec9ce6d` after
[PR #660](https://github.com/vllm-project/afd-plugin/pull/660) merged.
The history groups native operator integration and framework integration into
two commits; the framework commit includes the Mega runner adaptation.

See [A5 development notes](A5_DSV4_ASYNC.md) for the pinned vLLM 0.34.0 / Ascend environment,
operator dependencies, precision/weight handling and configuration contract.
The old 0.30 launch instructions do not apply to this branch.

The retained `afd-dsv4-flash-mega-eager-2a2f` E2E scenario generates a 2A2F eager
configuration for later device verification; it has not been run on A5.

## Model adapter boundary

The model admission entry is `get_mega_model_spec()` in
`model_executor/models/npu/deepseek_v4_mega.py`.
The admitted native FP4 checkpoints are DeepSeek-V4-Flash and
[DeepSeek-V4.1-Flash](../../recipe/npu/CAMAsyncAFDConnector/deepseek_v41_flash/README.md). The adapter,
`deepseek_v4_mega.py`, supplies explicit dimensions and activation parameters,
and extracts native expert parameters. The connector registration selects
`model_executor/ffn/npu/remote.py::AFDAsyncMegaMoERunner` for NPU execution.
The shared DSV4 MoE model owns the gate, Hash table and shared-expert weights;
the Mega runner performs routing and orchestrates the remote call. Ordinary TP
still slices real local tokens **before routing**; profiling routes the full
input before slicing, and sequence parallel keeps the model's local rows.
`async_mega/dispatch.py` computes the layout, applies the same slice to
activations, FP32 gate inputs and Hash IDs, and pads the outgoing payload.
The runner decides whether slicing precedes routing and owns gate execution,
send/shared-expert/yield/receive ordering and output restoration.

The factory uses the standard five-argument connector constructor. Mega resolves
its `MegaModelSpec` through the model adapter during setup and receives weights
indexed by model layer ID.
`mega_weights.py` owns output-major FP4 NZ conversion, E8M0 layout checks and
layer-bank packing; the model adapter replaces its native parameter storage with the converted
views so the old weight copy can be released. The FFN runner calls the model's
`get_mega_expert_weights(rank)` interface without traversing decoder layers.
Window/sequence handling, TP padding and the single FFN lane remain in Mega.
Adding another model requires a model adapter, while the communication and
FFN execution interfaces stay the same.

Boundary-refactor validation reuses the topology, layer-bank, dispatch-layout,
and FFN runner initialization tests. Model-side admission tests retain the
Flash-only acceptance check after its removal from the connector. The model
weight-extraction test checks native axes and shared converted storage; it
substitutes device format casting and makes no NPU accuracy claim. The existing
local-row routing regression also checks hash IDs, FP32 inputs and empty TP
shards. A5 end-to-end validation remains required after this Python refactor.

## PR #660 runner adaptation

The runner uses the shared NPU gate selector with the model's FP32 gate input
and loaded Hash table. It preserves Mega's zero-weight padding with distinct
valid expert IDs, including a TP rank with no real tokens. It sends through
Mega's existing receive closure, runs shared experts, yields for DBO, receives
on the original stage, restores the TP/SP layout and adds shared output once.
The connector retains its shared-window receive hook, sequence ring and single
FFN lane. Native operator sources and weight conversion are unchanged.

The migrated regression is
`tests/unit/model_executor/models/test_mega_moe_runner.py`. It constructs the
registered runner through the real vLLM factory on CPU and covers weightless
expert post-loading, TP routing, Hash IDs, FP32 inputs, profiling, SP, padding,
and stage ownership across yield. Existing connector tests cover tickets,
window reuse and FFN lifecycle separately. CPU stand-ins do not validate NPU
kernel execution or stream ordering.

Local validation on 2026-11-30 used Python 3.12.16, Torch 2.15.0 and the vLLM
0.34.0 source package on a CPU host without vLLM-Ascend. The CI host selection
below passed: **2,086 passed, 58 skipped, 14 deselected**, with 41 subtests
passed. Local TCP/HTTP tests require permission to bind loopback sockets.
Mega changes also passed mypy 1.11.1 (Python 3.11 target), Ruff 0.15.13,
typos 1.49.0 and SPDX checks. A5 runtime validation is pending.

```bash
python -m pytest -q -o addopts='' -m 'not gpu and not vllm_runtime' \
  tests/unit tests/npu/test_afd_async_harness.py \
  tests/npu/test_afd_async_performance.py tests/npu/test_afd_async_golden.py \
  tests/npu/test_gmm_layered_performance.py
```

The runner adaptation was first checked against PR #660 at
`67c91e6f721d155999b747cda56f5753328c9a7b` on the separate
`feature/a5-mega-runner-pr660` branch. Its production code matches the merged
`main@0ec9ce6d`; the merged version fixes the CAM test's yield-module fixture.
The work branch retains that fix. PR #660's reported A3 serving results cover
CAM; A5 Mega end-to-end validation remains separate.

For A5 validation, retain the existing environment and launch configuration.
Run the same accuracy workload with TP1 and TP2, DBO off/on, and FlashComm1
off/on where supported. Include uneven token counts and profile startup;
verify progress, output accuracy, and the existing greater-than-96-call ring
exercise. Compare prefill throughput and TTFT with `b1503d5b` on the same setup.

## Bundled operator protocol

The connector protocol uses `split_sequence` and `SPLIT_SEQUENCE_MAX` from
`afd_plugin.connectors.npu.async_mega.mega_runtime`. The maximum comes from the native constant
(`constexpr int64_t`, currently 32), shared by host tiling and device comparison.
Each Attention DP advances 1 through 32 and wraps to 1. The per-buffer launch tag also
wraps; each fused launch clears its local AIV done tags before the launch barrier.
The single FFN lane scans DPs round-robin. It claims a DP once
all its Attention ranks have published the next generation for that DP.
Device waits use half-ring ordering and distinguish waiting for this generation
from waiting for its predecessor.

After the fused operator's final AIV barrier, the leader reaffirms TAKEN before
publishing READY. This covers a missed nonblocking early fan-in. After READY is
published to all sources, the leader waits for the previous output generation to
be consumed, including sources with empty routes. These waits bound the sequence
skew required by half-ring comparison.

## Device layer selection

Use `CAMAsyncMegaAFDConnector` and keep `--enforce-eager` on both roles.
FFN ranks publish their sorted model layer IDs through the startup Store.
Attention adopts that mapping before creating the communication windows.

FFN builds four static TensorLists (W1, W2, scale1, scale2),
ordered by model layer ID, with one stacked expert tensor per layer. These lists
reference the already prepared weights; no second copy is allocated. Attention
maps `context.metadata.layer_idx` to the corresponding bank slot and supplies
it as `atten_send(..., layer_index=slot)`. For example, model IDs
`[2, 7]` occupy slots `[0, 1]`.

The dispatch kernel publishes the slot with the generation. FFN submits the
same complete weight bank on every call; mega_ffn reads the device task record
and selects W1/W2/scales internally. atten_recv continues to use its dispatch
ticket and does not need a layer argument. All TP members must publish the same
slot for a task, as checked by the kernel.

With DBO, one FFN stream submits one fused call at a time into the shared window.
Attention submits the previous receive before the next send through the native
DBO hook. An idle kernel scans all DPs for work; stopping it can require
terminating the workers.

CPU checks:

```bash
python -m pytest tests/unit/connectors/npu/test_mega_topology.py tests/unit/connectors/npu/test_mega_sequence_ring.py tests/unit/connectors/npu/test_mega_layers.py
```

These check host protocol messages and the actual C++ comparison arithmetic;
they do not validate NPU store visibility. On A5, rebuild both bundled artifacts,
run more than 96 dispatch/combine calls per active DP (three ring laps),
and include empty routes and uneven TP publication. Verify accuracy against the
reference as well as continued progress with DBO enabled and disabled.

With DBO enabled, also send work only to stage 0, then only to stage 1.
Verify that the active stage returns results while the other has no work.

## Startup preparation failures

FFN weight conversion and layer-bank packing are attempted before transport
initialization. On failure, the FFN runner still joins the host Store rendezvous
and publishes the exception type and message with its preparation status.
`mega_startup.py` exchanges preparation outcomes and layer IDs in the process-group
Store callback, before HCCL group or window creation. All A/F ranks read and
acknowledge the outcomes before raising the same error, so Attention can report
the failed FFN rank and original cause.

Rendezvous and preparation-status exchange retain the 30-minute startup allowance:
Attention may reach the Store while FFN is still loading or converting weights.
A caught conversion failure is published as an outcome, so peers receive the
error when preparation outcomes arrive instead of waiting for an absent rank.
After all outcomes are available, read acknowledgements have a 30-second timeout.
A worker that exits before publishing its outcome still requires the startup
timeout or external worker supervision.

Host regression coverage uses a shared Store to check matching layer maps,
invalid or inconsistent layer IDs, and an FFN conversion failure observed by
Attention and the other FFN rank. These tests do not exercise HCCL or NPU kernels.

## Host imports

The Mega package follows CAMP2P's lazy exports. Importing dispatch-layout or
FP4 byte-reordering helpers does not load the connector or vLLM-Ascend. The
connector imports Ascend device lookup only when performing device admission.
Host connector tests supply their own NPU event interfaces; actual device
behavior remains covered by A5 testing. The existing step/close tests retain
single-lane submission, ubatch result ownership and shutdown coverage. The
factory regression verifies a replacement Mega connector with the standard
constructor, while runner tests cover interface validation and forwarding a
weight-conversion failure into peer startup.

Run the affected host tests with Torch and vLLM installed, without vLLM-Ascend:

```bash
python -m pytest -q tests/unit/connectors/npu/async_mega \
  tests/unit/connectors/npu/test_mega_layers.py \
  tests/unit/connectors/npu/test_mega_topology.py \
  tests/unit/model_executor/npu/test_mega_weights.py \
  tests/unit/model_executor/models/test_mega_moe_runner.py \
  tests/unit/v1/worker/npu/test_async_mega_ffn_model_runner.py
```

Also use `--collect-only` with the selection in
`.buildkite/cuda/test-ready.yml` to check imports across the non-Ascend suite.

## Bounded shutdown

After the FFN loop stops submitting work, `close()` waits for local device work
with its five-second device-drain timeout. Only a drained rank publishes
`drained/<world_rank>` in the connector's shutdown Store prefix. Publication
and peer acknowledgement share a separate five-second deadline; the Store
operation timeout is shortened before publication, and the remaining budget
is passed explicitly to `Store.wait`. Shutdown does not enter an HCCL barrier
with the 30-minute startup timeout.

All A/F ranks must acknowledge before any local window or process group is
released. Missing peers, Store disconnection or a failed local drain raise an
error while retaining the window, group and expert weights. A rank whose local
drain failed never publishes a drained acknowledgement. The Store reference
is kept after successful cleanup so peers can still read their acknowledgements.
These deadlines bound separate close phases, rather than one five-second total.
Idle fused kernels still require external worker termination if they cannot drain.

The host close regressions in `test_mega_topology.py` cover a drained rank with
an absent peer, Store disconnection, a peer failing local drain, and successful
acknowledgement followed by idempotent cleanup. They exercise the actual close
methods with a deterministic Store transport; the former immediate-barrier
stub could not expose the missing-peer failure. Device memory visibility and
HCCL destruction still require A5 validation.

# NPU validation

Runtime checks, standalone operator harnesses, and opt-in Ascend device tests.
Device tests run outside CI; CPU harness checks also
run in the PR and merge unit-test jobs. Each entry states whether it needs a
device, a multi-rank launch, or only a host Python environment.

| File | Needs | Purpose |
| --- | --- | --- |
| `afd_async_precision.py` | torchrun, 4 ranks | Independent dispatch and weighted-combine reference |
| `afd_async_performance.py` | torchrun, 4 ranks | Per-operator and complete-round measurements |
| `afd_async_common.py` | - | Protocol planning, HCCL setup, and four-stage execution |
| `mega_precision.py`, `mega_performance.py` | A5, torchrun, 4 or 8 ranks | Bundled three-operator Mega precision and timing |
| `mega_common.py`, `mega_reference.py` | - | Mega execution and independent CPU expert reference |
| `mega_device_guard.py` | Linux, npu-smi | Reserved-card monitoring and benchmark invalidation |
| `mega_report.py` | CPU | Formal-round summaries with matching reservation evidence |
| `test_mega_harness.py` | CPU; reference needs optional torch | Mega CLI, guard, report, and reference unit checks |
| `gmm_layered_performance.py` | 1 process, 1 device | Layered W13/W2 latency under eager and ACL graph |
| `test_afd_async_{harness,performance,golden}.py` | CPU; golden needs optional torch | Harness planning, reporting, and reference numerics |
| `test_gmm_layered_performance.py` | CPU | Benchmark geometry, case selection, statistics, and reports |
| `test_afd_async_ops.py` | 910C or 950 extension, no device | 910C compact CAM dispatcher and Meta contracts, and absence of those registrations on 950 |
| `test_gmm_layered.py`, `test_gmm_swiglu_quant_v2_layered.py` | 910C extension; device cases opt-in | Layered dispatcher contracts and runtime smoke checks |
| `test_a2e_e2a_ops.py` | Ascend extension; runtime needs 2 ranks | A2E/E2A Meta contracts and opt-in HCCL execution |
| `a2e_e2a_a5.py` | A5, 2 devices | Standalone 1A1F hardware sample |
| `test_async_cam_connector.py` | pytest, 1 device, vLLM-Ascend | Fused expert selection and routing weights |
| `test_gmm_swiglu_quant_v2_layered_precision.py` | pytest, 1 device | Layered W13 numerics and SwiGLU clamp/graph checks (A8W8, A8W4, A4W4; see [precision validation](PRECISION_VALIDATION.md#layered-operator-precision)) |
| `test_gmm_layered_device_group_list.py` | pytest, 1 device | Layered W2 with a device-produced group list |
| `test_afd_async_layered_w4a8.py` | pytest, 1 device | The `AsyncCAMLayeredExecutor` chain end to end |
| `test_afd_async_layered_w8a8.py` | pytest, 1 device | W8A8 chain versus native operators and exact eager/FULL replay |
| `test_attention_gate_numerics.py` | pytest, 1 device | Gate, router, and activation components |
| `test_mega_weights.py` | pytest, 1 A5 device | Bit-exact check of the native A5 FP4 descriptor and physical storage round trip |
| `async_cam_runtime.py` | torchrun, 3 910C devices | Synthetic-weight integration of the real Async FFN runner and CAM connector |
| `standalone_cam_attention.py` | 1 device paired with FFN service | Real CAM Attention peer for validating a separately launched routed-only FFN service |
| `_gmm_native_reference.py` | child process, 1 device | Isolated CANN A8W8 reference helper without AFD/Ascend custom op-API overrides |
| `check_a2e_window.cpp`, `check_pull_layout.cpp` | host C++ compiler | Standalone C++ header self-checks for A2E window offsets and Pull MegaMoE layout math |
| `__init__.py` | - | Package marker |

The first group exercises the four routed async CAM operators added by
[PR #361](https://github.com/vllm-project/afd-plugin/pull/361):
`torch.ops.afd_ascend.afd_async_{dispatch,combine}_{send,recv}`. Harness and
hardware follow-up:
[issue #369](https://github.com/vllm-project/afd-plugin/issues/369).
They use the compact routed-only protocol and do not use the external CAM
connector, model weights, or shared-expert tensors.

The bundled A5 Mega qualification uses its own harness and model E2E matrix.
See [Mega qualification](../../docs/npu/MEGA_QUALIFICATION.md) for precision
budgets, rank layouts, timing boundaries and reservation commands. The
[950DT results](../../docs/support.md#ascend-950dt-results) apply to model
E2E runs. Standalone operator precision and timing require separate evidence.

The second group covers the layered routed-expert operators,
`gmm_swiglu_quant_v2_layered` (W13) and `grouped_matmul_layered` (W2), which
select their layer on device from a `layer_index` input. Those are the operators
`AsyncCAMLayeredExecutor` drives; their `all_*` lists hold one element per layer
rather than one per expert. See
[layered operator precision](PRECISION_VALIDATION.md#layered-operator-precision).

The async CAM harness implements the AFD schemas documented in
[routed CAM operator contract](../../docs/design/npu/cam_async_routed_ops.md). The input
values, route table, quantization result, and weighted sum are all produced
inside this repository from the raw inputs; the harness depends on no external
reference directory at runtime.

Production Python behavior remains under `tests/unit`. Checks of these harnesses
live beside them here, so maintaining a benchmark does not expand the production
unit-test suite. The three 910C dispatcher modules share the optional
`ascend_ops_runtime` fixture in `conftest.py`; requesting it loads the compiled
extension, while collection and host-only tests stay independent of torch-npu.

## Runtime contract checks

Use the pinned [Ascend stack](../../docs/installation.md#ascend-npu-installation).
From the repository root:

```bash
python3 -m pytest -q -ra tests/unit -m "not gpu and not vllm_runtime"
```

Run in the matching runtime environment to exercise NPU-dependent tests;
CPU-only skips do not establish runtime correctness. `tests/conftest.py` owns
the required vLLM-Ascend import order. A test that passes alone but fails with
the full suite may indicate leaked module or monkeypatch state.

## Native DBO contracts and device execution

Run the focused contract checks in the matching runtime environment:

```bash
python3 -m pytest -q -ra \
  tests/unit/compat/npu/test_runtime_config.py \
  tests/unit/config/test_validation.py \
  tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py \
  tests/unit/v1/worker/npu/test_attention_metadata.py \
  tests/unit/v1/worker/test_npu_model_runner_v2.py \
  tests/unit/v1/worker/test_npu_mla_graph.py
```

The single-device executor test uses real NPU streams/events with isolated
subprocesses for failure injection:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m pytest -q -ra tests/npu/test_mrv2_dbo.py
```

It checks native child handoff, stream/context restoration and peer failure
wakeup. It does not validate CAMP2P/CAM transport, checkpoint output, or model
accuracy. For broader qualification, run model comparisons at
Attention DP1 and DP > 1, plain TP and model SP, with
uneven prefill lengths and requests crossing child boundaries. Enable DBO on
Attention only. Keep two ubatches and eager execution.

For synchronous MRV2 CAMP2P, include eager two-stage execution at Attention
DP > 1, many-to-one padding, and graph+DBO. Plain MLA graph+DBO requires
`FULL_DECODE_ONLY`. Both existing Lite graph+DBO cases must report completed
joint two-stage replays during real requests on every participating A/F rank.
Dummy/profile/capture or padded-only stages do not qualify that gate.
`tests/npu/test_mrv2_graph_inputs.py` separately checks persistent input
addresses with real NPU graph reads and modeled builders; model correctness
still belongs to E2E. Record execution, response correctness, revisions and
teardown outcomes separately.

The original DSV4 Async concurrent case keeps native DBO thresholds. Its ten
short prompts can remain unsplit while satisfying its exact-answer, `stop`,
overlap and physical-cleanup checks; graceful exit failed in the recorded run.
DSV4 DSA two-stage qualification remains deferred. Qualify it separately
with an above-threshold workload, retaining native defaults and requiring
completed nonempty stages on every Attention rank.

## Python-only validation

From the repository root, no torch or Ascend installation is needed for:

```bash
python tests/npu/afd_async_precision.py --help
python tests/npu/afd_async_precision.py --dry-run
python tests/npu/afd_async_performance.py --dry-run
python tests/npu/gmm_layered_performance.py --dry-run
python -m unittest tests.npu.test_afd_async_harness \
  tests.npu.test_afd_async_performance \
  tests.npu.test_afd_async_golden \
  tests.npu.test_gmm_layered_performance
```

Dry runs validate topology, positive per-rank lengths, receive capacity,
integer-address limits, buffer requirements, and planned expert chunks.
They execute no native operators. Normal execution requires torchrun and fails
if the runtime, device, or one of the four registered operators is missing.
`gmm_layered_performance.py --dry-run` is a single-process plan instead: it
prints the derived `M` and `C`, every case on both launch paths, and any
modelling warning, and it runs under `python3 -S` so a device import fails
loudly rather than silently.

`test_afd_async_golden` runs tensor regression tests when CPU PyTorch is
installed and otherwise reports skips. It needs no torch-npu or NPU. It checks
FP16/BF16 output rounding, FP32 accumulation order, quantization budgets and
strict bit comparisons; the other three test modules need only standard Python.
`test_gmm_layered_performance` guards what the layered benchmark decides to
measure - the `M` and `C` derivations, the apportionment, the percentiles, the
case matrix, and the report rendering - because an error there produces
plausible numbers for the wrong problem, which is harder to notice than a
crash.

## Native setup

Run the compact CAM harness on Ascend 910C with matching PyTorch, torch-npu,
CANN/HCCL, and an AFD extension built with all four operators.

```bash
SOC_VERSION=910c AFD_BUILD_ASCEND_OPS=1 \
  python -m pip install -v --no-build-isolation --no-deps -e .
```

Launch one process per NPU, with Attention ranks first and MoE ranks second.
All ranks must receive identical script arguments. The default topology is
2 Attention + 2 MoE, Attention TP=2, four experts per MoE, top-k=2, and unequal
Attention lengths `7,5`. `--lengths 32` broadcasts one length to every Attention
rank. Multi-node launches use the usual torchrun rendezvous arguments;
`LOCAL_RANK` selects the local device and `RANK` is the global HCCL rank.

The harness creates a Gloo world for control traffic and a separate full-rank
HCCL group for payloads. It passes the actual HCCL communicator name to every
operator. `comm_id=0` and FP16 `comm_args` are reserved ABI placeholders.
No ordinary HCCL collective is issued on the payload group's windows.

`--window-mb` sets `HCCL_BUFFSIZE` and the HCCL group's `hccl_buffer_size`
to the same value before native initialization. AFD host tiling reads
`HCCL_BUFFSIZE` directly, keeping its window size aligned with the
harness's HCCL allocation. `--capacity`
sets `BATCH_SIZE_FACTOR=capacity/262144`; it must be a power of two and fit
every TP-aggregated single expert. Multiple experts may require multiple
receive chunks. The preflight rejects configurations outside the harness's
conservative bounds for the current kernels; these bounds are not a claim
that all accepted configurations have been qualified on hardware.

## Precision

For the standalone Async CAM numerical precision harness
(`afd_async_precision.py`, CPU golden methodology, and dynamic-quantization
contract) and the layered W4A8/W8A8 W13/W2 precision suites, see
[NPU operator precision validation](PRECISION_VALIDATION.md).

## Performance

For the standalone Async CAM communication benchmark (`afd_async_performance.py`,
`send`/`recv`/`cycle` schedules, and latency metric definitions), see
[Async CAM communication benchmark](OPERATOR_BENCHMARKS.md#async-cam-communication-benchmark).

## Layered computation operator benchmark

For the layered W13/W2 compute benchmark (`gmm_layered_performance.py`,
geometry sweeps, eager vs. ACL graph methodology, and baseline validation), see
[Layered computation operator benchmark](OPERATOR_BENCHMARKS.md#layered-computation-operator-benchmark).

## Hardware evidence still required

The local Python checks do not establish Ascend correctness, CANN compilation,
HCCL connectivity, or performance. Record the exact source revision, command,
device placement, CANN/HCCL/driver versions, PyTorch/torch-npu versions, window
sizes, and JSON/log artifacts when running on hardware. Compare performance
only with identical workload, topology, warmup, iterations, and measurement mode.

`--timeout-seconds` bounds control operations and arms a per-round watchdog.
Some native kernels poll device flags without a process-group timeout; a stuck
round terminates its worker rather than trying to synchronize it during cleanup.
The external Linux `timeout` in the examples also bounds startup and teardown.
Device cleanup after failure still requires validation on the target stack.

## check_routing_boundary_reuse.py

Device check for the opaque routing-id boundary. Requires an Ascend host with the pinned stack
(`vllm`, `vllm-ascend`). Run from the repository root:

```bash
python tests/npu/check_routing_boundary_reuse.py
```

It compiles once with the profile flag set, asserts that call produced balanced IDs, then clears the
flag and reuses the same compiled callable for two distinct non-balanced inputs (asserting a single
compilation). It then captures an ACL graph with the flag cleared and replays it twice over the same
static buffer, checking each replay's IDs outside the captured region. Expected output:

```text
eager compiled reuse: OK
acl graph reuse: OK
ALL CHECKS PASSED
```

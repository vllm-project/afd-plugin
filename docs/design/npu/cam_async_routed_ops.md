---
title: Routed-only CAM asynchronous operators
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@francisleely"
primary_code_paths: []
related_code_paths:
  - "csrc/npu/ascend_kernels/afd_async_dispatch_send/**"
  - "csrc/npu/ascend_kernels/afd_async_dispatch_recv/**"
  - "csrc/npu/ascend_kernels/afd_async_combine_send/**"
  - "csrc/npu/ascend_kernels/afd_async_combine_recv/**"
  - "csrc/npu/ascend_kernels/utils/op_kernel/afd_async_comm_args.h"
  - "csrc/npu/pybind/afd_async_bindings.cpp"
  - "afd_plugin/compat/npu/ops.py"
  - "afd_plugin/connectors/npu/async_cam.py"
depends_on:
  - "../module/execution_platforms.md"
  - "../module/connector_contracts.md"
validation_paths:
  - "tests/unit/compat/test_ascend_ops.py"
  - "tests/unit/package/test_afd_async_build.py"
  - "tests/npu/test_afd_async_ops.py"
  - "tests/npu/test_afd_async_harness.py"
  - "tests/npu/test_afd_async_golden.py"
  - "tests/npu/test_afd_async_performance.py"
  - "tests/npu/afd_async_precision.py"
  - "tests/npu/afd_async_performance.py"
upstream_refs:
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM-Ascend target 7dcdb690caf879a17ab07382880d5773f5202e20"
verified_platform_refs:
  - "Ascend A3/910C routed-only CAM operator checks in tests/npu/README.md"
related_issues:
  - "#369"
last_reviewed: 2026-12-12
---

# Routed-only CAM asynchronous operators

The AFD native package contains four experimental asynchronous communication
operators for Ascend 910C (`ascend910_93`). They use the
`cam_async_routed_only_compact_v2` protocol: only routed experts participate
in dispatch and combine; shared-expert payloads and reserved expert slots are
absent.

`CAMAsyncAFDConnector` uses these four source-built operators and their compact
metadata. The package includes the native sources, build registration,
PyTorch bindings and standalone numerical tests.

## Operator identities and ownership

| Phase | PyTorch operator under `torch.ops.afd_ascend` | CANN operator |
| --- | --- | --- |
| Dispatch send (Attention) | `afd_async_dispatch_send` | `AfdAsyncDispatchSend` |
| Dispatch receive (FFN) | `afd_async_dispatch_recv` | `AfdAsyncDispatchRecv` |
| Combine send (FFN) | `afd_async_combine_send` | `AfdAsyncCombineSend` |
| Combine receive (Attention) | `afd_async_combine_recv` | `AfdAsyncCombineRecv` |

Sources live under `csrc/npu/ascend_kernels/afd_async_*/`.
Each operator carries its host, kernel, and ACLNN wrapper. The existing
`msopgen` / `npu_op_*` build collects them through
`operator_registry.json`; no separate CAM wheel or build framework is added.

The extension remains `afd_plugin._C_ascend`, and the CANN vendor remains
`afd-plugin`. CANN registrations, ACLNN public/inner symbols, and kernel
entry points also carry the AFD prefix. PyTorch namespace isolation alone
would not isolate CANN operator types from an older external CAM package.
The AFD prefix prevents registration-name collisions; it does not make the
old and new communication protocols interoperable.

The operators are adapted from the MIT-licensed `cam_async-routed-only-candidate`
snapshot, under `src/comm_operator/ascend_kernels/`. The integration renames
operator symbols and shared headers for AFD isolation while preserving the
compact routed-only communication layout.
The complete upstream MIT copyright and permission notice is retained in
[the repository license](../../../LICENSE) and included in package license data.

## Communication window configuration

AFD host tiling reads the HCCL runtime environment variable `HCCL_BUFFSIZE`
in MiB. Set it explicitly to the intended window size on every rank. The
host helper retains its 408 MiB fallback and 32768 MiB (32 GiB) cap; these
are host-side limits, not a query of the HCCL domain's allocated memory.
For HCCL, the variable also sets the process-wide allocation fallback for
groups without a per-group override.

If the HCCL group sets `hccl_buffer_size`, configure `HCCL_BUFFSIZE` to the
same effective size. A per-group allocation override does not update the
process environment. The operators use the host-tiling size for capacity
checks and a window-tail state slot, so the values must remain aligned.
The standalone harness sets both settings together via `--window-mb`.

## Build and loading

Use a matching Ascend development environment and the normal package build:

```bash
SOC_VERSION=910c AFD_BUILD_ASCEND_OPS=1 \
  python -m pip install -v --no-build-isolation --no-deps -e .
```

The 910C build selects A2E/E2A and all four routed-only operators.
`setup.py` passes the same `SOC_VERSION` to the ACLNN build and the
extension CMake configuration (`AFD_SOC_VERSION`).

Ascend 950 uses the AFD_ASYNC registered-buffer protocol and dispatcher namespace.
See the [950 integration](ascend950_afd_async_registered.md) for its build and checks.

`AFD_SKIP_ACLNN_BUILD=1` requires an existing, matching AFD vendor package
with all four async ACLNN symbols. Rebuild the complete operator package after
changing its source or SOC. Use the dependency stack in the
[installation guide](../../installation.md#ascend-npu-installation).

Load the package using the lazy loader before accessing the
operators:

```python
import torch
import torch_npu

from afd_plugin.compat.npu import ensure_afd_ascend_ops_loaded

ensure_afd_ascend_ops_loaded()
dispatch_send = torch.ops.afd_ascend.afd_async_dispatch_send
dispatch_recv = torch.ops.afd_ascend.afd_async_dispatch_recv
combine_send = torch.ops.afd_ascend.afd_async_combine_send
combine_recv = torch.ops.afd_ascend.afd_async_combine_recv
```

The general loader checks A2E/E2A availability. Async connector initialization
and binding tests additionally verify all four async registrations. Importing
the Python plugin remains safe without the native extension.

## Compact protocol contract

Let `B` be the Attention batch size, `H` the hidden dimension, `K` top-k,
`M` the MoE rank count, `A` the Attention rank count, `R` the routed
expert count per MoE rank, and `T` the Attention TP size.

- Global routed expert IDs are in `[0, M * R)`; each MoE rank has exactly
  `R` zero-based expert slots. There is no leading shared-expert slot.
- Attention ranks occupy `[0, A)`, and MoE ranks occupy `[A, A + M)`.
  `world_size = A + M`, and `T` divides `A`.
- `B >= 1`, `1 <= K <= M * R`, and
  `B <= max_seq_len / T`. Inputs must be contiguous, on the same device,
  and not require gradients. The binding rejects invalid shapes and scalar
  configuration before executing an NPU command.
- `expert_ids` is `int32[B, K]`; combine weights are
  `float32[B, K]`. Routing values themselves must satisfy the protocol;
  shape checks do not validate every device-side expert ID.
- `group_name` selects the HCCL context. Ordinary Push keeps `comm_id=0`
  and an unused FP16 placeholder. Recovery-enabled Push operations interpret
  `comm_args` as a [cancellation word](#push-receive-cancellation).
- All participating ranks must use the same protocol, topology, quantization,
  dimensions, window configuration, and lifetime rules.

| Operator | Principal inputs | Return contract |
| --- | --- | --- |
| Dispatch send | `x[B,H]` in FP16/BF16, expert IDs, scalar topology/configuration | `int8[1]` placeholder |
| Dispatch receive | FP16/BF16 one-element anchor, topology/configuration | Four tensors: routed payload, dynamic scales, batch metadata, routed expert counts |
| Combine send | Routed expert results in FP16/BF16, compact batch metadata | `int8[1]` placeholder; no shared-expert result argument |
| Combine receive | FP16/BF16 one-element anchor, expert IDs, routing weights | Weighted routed output `[B,H]` |

The send placeholders are not received payloads and should not be passed as
the floating-point anchors of receive operations. They also do not prove that
another rank has consumed the transfer.

Dispatch receive allocates `N = floor(262144 * BATCH_SIZE_FACTOR)` rows.
The environment variable defaults to `1.0`; its parsed value must be in
`(0,1]` and produce at least one row. Its float parsing and malformed-value
fallback follow the source implementation. Keep it fixed across the entire
run and consistent with host tiling.

| Dispatch receive output | Shape and dtype |
| --- | --- |
| Routed payload | `[N,H]`, FP16/BF16 when `dynamic_quant=0`, int8 when `dynamic_quant=1` |
| Dynamic scales | float32 `[1]` without quantization, float32 `[N]` with quantization |
| Batch metadata | int64 `[5 + T + R*T]`: five header fields, `T` prefixes, then routed counts |
| Routed expert counts | int64 `[R]` |

Only the valid rows described by the returned metadata are meaningful.
Expert interval indices are zero-based. Empty expert intervals and empty MoE
participants must retain the completion-notification behavior; callers cannot
drop the corresponding combine-send step.

Some source counters and token addresses use uint16. Values must remain
representable, and each expert's TP-aggregated token count must fit in one
receive chunk. The kernels do not provide automatic recovery when an expert
cannot fit. Dispatch statistics must remain intact until the matching
combine-receive completes; a later dispatch must not overwrite them early.

The binding is inference-only. It provides PrivateUse1 and Meta implementations
with the same allocation logic, and rejects gradient-bearing inputs instead
of importing the candidate's placeholder autograd backward. Meta execution
checks registration, shapes, and allocation contracts; it performs no
communication and proves no device correctness or graph support.

## Push receive cancellation

Both Push modes use `comm_id=0`. Push tiling enables cancellation only
for a one-dimensional `float16[2]` input. Ordinary Push uses `float16[1]`
and its contents are never read. Recoverable Push sessions
reserve the two elements for a single 4-byte aligned, zero-initialized word.
The session copies integer one into that word on a separate stream. Raw
callers must reserve this shape for cancellation. Rebuild the PyTorch
extension and ACLNN package together. Older kernels ignore the signal.

DS and CS use a local workspace word per launch. AIV 0 samples cancellation
by DMA and broadcasts the decision before remote payload and again before
publishing readiness. No core takes an independent early exit. These checks
are admission decisions, not atomic with the following peer stores. A cancel
between them can suppress publication after payload or offsets were written;
one after the second check can still allow publication. Even a destination
with zero routed tokens receives a DS header on a normal publish.

Local synchronization and the retirement handshake precede destruction of
survivors' groups. Safe reuse also depends on the transport protecting the
old mapping until peer stores complete or are irrevocably revoked. This
applies to both surviving writers targeting a killed receiver and writes
issued by a writer that dies. A local MTE3 event, a completed replay or a
replacement joining the new Store alone is not evidence of that guarantee.
See the [deployment limits](../../support.md).

In recovery mode the DR leader selects a complete TP source or cancellation
for all cores. A selected transaction completes its reads; a later cancel is
handled at CS. On cancellation DR writes zero payload, unit scales, zero counts
and compact metadata with only the first valid MoE layer populated. The optional
`empty_layer_id` binding uses the reserved DR scalar in the vendor ABI.
The following layered GMMs therefore see a legal zero-work transaction even
when replaying old output buffers. CS checks cancellation independently, even
on a single-expert shard. A normal empty transaction can still publish readiness.

CR keeps its per-core polling and zero placeholders. A race with ready data
can leave mixed rows; the complete output is discarded after the native TP
sequence finishes.

The [two-device cancellation check](../../../tests/npu/README.md#push-receive-cancellation)
covers live peers only.

## Validation

CPU checks cover SOC selection and rejection, source packaging, staging
collisions, and propagation of the SOC into the extension build:

```bash
python -m pytest -q \
  tests/unit/package/test_ascend_build_files.py \
  tests/unit/package/test_afd_async_build.py \
  tests/unit/compat/test_ascend_ops.py
```

Run the dedicated Meta binding tests with the built extension and its
matching torch-npu/CANN libraries:

```bash
SOC_VERSION=910c python -m pytest -q -ra \
  tests/npu/test_afd_async_ops.py
```

With a 950 build, `SOC_VERSION=950` checks that its extension omits the four
910C compact registrations. Both checks require the matching compiled extension.

Before claiming device support, record the exact AFD revision, CANN/HCCL,
torch-npu and PyTorch versions, device IDs, topology, commands, logs, and
cleanup results. Validate all four phases together, including:

- FP16/BF16, quantization off/on, and an independent routed-only weighted-sum
  reference.
- TP greater than one, multiple receive chunks, sparse routing, empty experts
  and empty MoE ranks, plus repeated use of the same communication windows.
- Inference rejection paths, invalid metadata, timeout/abort behavior, and
  completion flags under the intended caller lifecycle.
- Rebuilding and loading alongside A2E/E2A on 910C.

The standalone device check is
`tests/npu/afd_async_precision.py`. Run it with `torchrun` using
TP1/2/4 plus two FFN ranks, both FP16/BF16, and quantization off/on. Each run
compares against an independent CPU weighted-sum/quantization reference and
covers sparse/empty ranks, multiple chunks and repeated window reuse. Model
E2E and per-layer reference checks remain separate acceptance gates.

## Routed-only connector and model contract

`CAMAsyncAFDConnector` requires these four source-built operators on every
rank. Its receive path preserves the full compact metadata for combine-send
and computes chunk length from expert counts. Shared activations and outputs
do not cross the A/F boundary.

DeepSeek-V4 Attention roles construct the pinned native shared MLP or its AFD
adapter. They load shared weights, scales and biases on
Attention, then add the shared result after restoring the routed output
layout. DeepSeek-V4 preserves its native TP-sharded or shared-DP layout through
`AFDDeepseekV4SharedExperts`. FFN ranks construct routed experts only.
Native DBO children retain separate shared results. Peer receive hooks reclaim
the single physical CAM window before another child dispatches; owner-side
layout restoration and collectives happen after resumption. Interrupted
transfers require A/F process-group teardown, not an in-place retry.

The synchronous CAMP2P and GPU paths retain their existing ownership contracts.

## Current kernel implementation notes

At the reviewed source revision, dispatch-send batches prefix writes in
aligned UB rows before copying them to the peer window. Combine-receive
reuses dispatch statistics for expert prefixes, so their lifetime extends
through the matching combine. Combine-send skips peer-window resolution for
unused cells and reuses a destination base while its TP peer remains unchanged.
These changes preserve the compact protocol and do not add concurrent windows
or remove empty-expert completion notifications.

Dispatch-send stages whole token rows in UB and writes one contiguous
peer-window store per run of consecutive tokens that share a destination, and
dispatch-receive reads the next token row while it stores the current one. Both
keep the same payload bytes, destination offsets and ready-flag ordering; they
only reduce the number of peer-window stores and the number of serialized row
waits. Staging is skipped whenever UB cannot hold at least two rows, and each
optimization degrades to the previous per-token path in that case. The receive
row buffers are sized against the per-core token-address bound
(`ceil(maxTokenNum / aivNum)`), not the whole capacity, so the overlap also
engages for the native `BATCH_SIZE_FACTOR`.

Use [the standalone precision and performance harness](../../../tests/npu/README.md)
to compare identical routing, TP width, window size, dtype, quantization and
chunk capacity before claiming a speedup. A source optimization alone is not
performance evidence; include sparse/empty peers and repeated window reuse.

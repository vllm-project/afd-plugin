---
title: Ascend 950 registered-buffer AFD transport
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@francisleely"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/connectors/npu/async_cam_runtime/registered_buffer_session.py"
  - "afd_plugin/compat/npu/afd_async_mxfp_stack.py"
  - "csrc/npu/ascend_kernels/utils/op_kernel/afd_async/**"
depends_on:
  - "../module/connector_contracts.md"
  - "../module/execution_platforms.md"
validation_paths:
  - "tests/unit/connectors/npu/async_cam_runtime/test_afd_async_session.py"
  - "tests/unit/compat/npu/test_afd_async_mxfp_stack.py"
  - "tests/npu/afd_async_roundtrip.py"
upstream_refs:
  - "AFD_ASYNC cam_feature@fee97356"
verified_platform_refs:
  - "Ascend 950: PR #687 registration attempt; see Verification for limits"
last_reviewed: 2026-12-29
---

# Ascend 950 registered-buffer AFD transport

This page covers the V1 registered-buffer transport. See the
[shared device headers](../../../csrc/npu/ascend_kernels/utils/op_kernel/afd_async/README.md)
for their provenance and the [CAM V2 guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#cam-version-and-split-pada-persistent-service)
for the separate PA/DA owners. Neither path supports A3 fixed-slot recovery.

The Ascend 950 plugin selects the four operators in
`torch.ops.afd_async_op_lib.afd_async_*_arch35`. The plugin builds and ships the four
operator directories, ACLNN headers and implementations from AFD_ASYNC
`cam_feature@fee97356`, alongside synchronous A2E/E2A. Install this same
plugin build on all A/F ranks. A separate AFD_ASYNC wheel would register the same
operator definitions twice. Ascend 910C keeps the
compact `torch.ops.afd_ascend` operators, HCCL windows and existing connector
configuration. The build target selects the 950 backend before communicator
initialization.

| Phase | Attention or FFN responsibilities |
| --- | --- |
| Initialize | All ranks agree on the A/F domain, DP and TP membership, layer IDs, lane capacities and protocol. Create a paired DeepEP `AFDBuffer` per rank, retain the registered GM storage for the session, and prepare the source return or FFN transaction buffers. |
| Dispatch | Attention retains its task, mask, INT64 expert IDs and FP32 weights until combine finishes. DispatchSend publishes into the registered remote payload and control windows. |
| Select and receive | FFN polls arrivals and schedules a frozen transaction. DispatchRecv materializes a slice in the owner's BF16 receive tensor with four routing words per physical row. A transaction can span multiple slices and model layers. |
| Compute and return | Consume complete (layer, local expert) groups. Their aligned physical row intervals include padding. Quantized models need fresh activation quantization and per-token scales for the FFN. Preserve the physical row order in the registered BF16 `combine_x`, signal compute-ready and call CombineSend. |
| Complete | Attention's CombineRecv uses the original route weights and ledger. Release a slot after its return completes. Drain outstanding device work and destroy registered resources before tearing down the HCCL group. |

The implementation baseline for the owner and the FFN poll/scheduler/compute-ready
JIT is [DeepEP-Ascend at 25b5153e](https://github.com/puxiaokun3721/DeepEP-Ascend/tree/25b5153eb2549107c13c8d462e325ac28cea8dea).
Use its matching DeepJIT submodule and CANN environment. The independent
[AFD_ASYNC caller](https://gitcode.com/openeuler/umdk/blob/fee97356e28f9945b44ceb3372bac89f9332a515/test/cam/afd_async_benchmark_runtime.py#L277)
shows the four native calls and registered-buffer lifetimes. The legacy FFN
batch descriptor carries one layer ID. AFD_ASYNC groups carry an explicit layer
slot and independent valid and physical row counts. Reusing the legacy third
receive output as routing metadata would return expert results to incorrect
tokens.

## AFD_ASYNC implementation baseline

The four Ascend 950 operators are mirrored from
[`upstream CAM@fee97356`](https://gitcode.com/openeuler/umdk/commit/fee97356e28f9945b44ceb3372bac89f9332a515).
Of the 47 pinned files, 39 retain their upstream Git blob IDs. The shared
runtime header and the two sender bodies explicitly align the 950 scalar
workers on their local stacks. DispatchSend uses natural alignment for its
private parameter object and independently aligns its UB allocation to 32 bytes.
CombineRecv uses physical UB offset zero for its preallocated reduction buffer.
The four dispatcher bindings use the plugin namespace. Their argument and return schemas, ACLNN signatures, tiling and registered wire layouts follow the pinned contract. The plugin supplies the upstream
include name `pytorch_npu_helper.hpp` through a local header that resolves
the packaged ACLNN library and retains workspace during queued submission.

AFD_ASYNC !3969 assigned separate PyTorch names to each architecture. For example,
the 950 caller uses `torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35`
and the device API is `aclnnAfdAsyncDispatchSend`. The 910C plugin caller
continues to use `torch.ops.afd_ascend.afd_async_dispatch_send`. The November
26 hardware report predates this binding rename.

The CPU package test reads the working files and checks their paths and blobs
against a [manifest from the pinned AFD_ASYNC tree](../../../tests/unit/package/fixtures/afd_async_sources.json).
Each locally changed file records both its upstream and its shipped blob.
Run it after changing the vendored sources or updating the pin.

```bash
python -m pytest -q tests/unit/package/test_afd_async_build.py -k pinned_afd_async_git_blobs
```

## Build and run

Build the A5 package in a CANN 9.3 development environment with matching
PyTorch and torch-npu. The AFD_ASYNC code is already in the source distribution.

```bash
SOC_VERSION=950 AFD_BUILD_ASCEND_OPS=1 python -m pip wheel --no-build-isolation --no-deps . -w dist
python -m pip install --no-deps dist/vllm_afd_plugin-*.whl
SOC_VERSION=950 python -m pytest -q tests/npu/test_afd_async_meta_dispatch.py tests/npu/test_afd_async_meta_combine.py tests/npu/test_afd_async_experts.py
```

The 950 wheel exposes both `import afd_async_op_lib` and the plugin-owned
`torch.ops.afd_async_op_lib` schemas. Its private `libafd_async_opapi.so`
contains the AFD_ASYNC workspace-query and execution functions. The compact 910C
build retains its original namespace and ACLNN prototypes. Load only one
provider of the four AFD_ASYNC schemas per process.

For serving, install the pinned DeepEP owner and its matching DeepJIT build
on each rank. Select `CAMAsyncAFDConnector`, eager execution and BF16 routed
transport. The W4A8/W8A8 FFN quantizes the received BF16 rows locally.
The connector negotiates the model's layer IDs, divides Attention ranks
into TP members of each DP, and enables independent communication rounds.
Each Attention rank reuses one physical slot. The native operators write to
the owner's send and receive status buffers. Both the model and direct callers
leave these outputs on device. There is no per-layer guard or step-end status
readback.

For a single round the receiving stream waits for the send event.
For multiple rounds, CombineRecv starts as soon as the inputs are ready and
returns credit to the separate send stream before joining its completion.

The model stream joins the return stream at step exit. The next dispatch
uses the same dependency across step boundaries. Shutdown drains the final
return before releasing the registered storage. These dependencies order
work without checking transfer success. A rejected send may leave CombineRecv
waiting for a ledger until the native timeout. Python does not report errors
that are signaled only through the status buffers.

FFN reads transaction headers on the host in eager mode. The owner admits capacity for
a whole expert group and its aligned rows. It enforces its own rank, shape,
memory and AIV limits.

Use the [Ascend 950 hardware procedure](../../npu/ascend950_afd_async_bringup.md)
for the container prerequisites, persistent rank logs, eight-device Flash
geometry and the pinned DeepEP CAM reference. From a tests-only directory
with this revision's installed wheel, the four-device control is

```bash
torchrun --standalone --nproc-per-node=4 tests/npu/afd_async_roundtrip.py
```

The fixture uses nonuniform top-k weights, two layer IDs, different source
lengths, a zero-row source, an empty FFN destination and repeated use of the
same slot. It checks a weighted expert transform against an independent
reference. Real model weights and kernel timings are separate device checks.

## Verification

1. Build the 950 vendor and PyTorch extension. Inspect the package for
   synchronous A2E/E2A and the eight registered-buffer ACLNN exports. Check
   all four Meta schemas and output storage aliases. Check the original
   compact 910C build selection and loader independently.
2. On four Ascend 950 devices start with eager 2A2F, BF16, nonuniform route
   weights and an identity FFN. Compare against an independent weighted sum.
   Exercise zero-route participants, repeated slot reuse, alignment padding,
   mixed layers and multiple slices.
3. Validate the target FFN quantization and real weights, TP row restoration,
   then serving latency and resource lifetime. Graph replay and overlapping
   microbatches require separate device evidence. Host compilation and
   tensor-only tests do not qualify a device run.

## Transport selection and startup

The Ascend 950 registered-buffer backend is selected by the wheel. On 910C the
connector chooses compact Push or Pull from the existing configuration.
The four operator names and the external `afd_async_op_lib` import are part of
the 950 interface. The DeepEP reference harness uses that import.

Before HCCL initialization each rank checks its extension and vendor ABI.
The Store compares the protocol version, installed plugin version, registered
lane and receive capacities and HCCL group setting across ranks. After the
owners initialize, `connector_extra_config.registration_timeout_s` bounds the
wait for peer registration (default 1800 seconds).

The registered data and control windows belong to `deep_ep.AFDBuffer`.
The pinned owner requires a compatible HCCL rank graph. In the
independent PR #687 deployment, memory registration succeeded but owner construction stopped
at the `num_layers > 1` assertion before a 2A2F roundtrip.
[Independent validation](https://github.com/vllm-project/afd-plugin/pull/687)

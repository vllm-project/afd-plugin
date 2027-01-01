---
title: Layered grouped matmul operators
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@francisleely"
primary_code_paths: []
related_code_paths:
  - "csrc/npu/ascend_kernels/grouped_matmul_swiglu_quant_v2_layered/**"
  - "csrc/npu/ascend_kernels/grouped_matmul_layered/**"
  - "csrc/npu/pybind/**"
  - "afd_plugin/compat/npu/ops.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_layered.py"
depends_on:
  - "../module/execution_platforms.md"
  - "../module/ffn_runtime.md"
validation_paths:
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py"
  - "tests/npu/test_gmm_layered.py"
  - "tests/npu/test_gmm_swiglu_quant_v2_layered.py"
  - "tests/npu/test_gmm_swiglu_quant_v2_layered_precision.py"
  - "tests/npu/test_gmm_layered_device_group_list.py"
  - "tests/npu/test_afd_async_layered_w4a8.py"
  - "tests/npu/test_afd_async_layered_w8a8.py"
  - "tests/npu/gmm_layered_performance.py"
  - "tests/npu/test_gmm_layered_performance.py"
upstream_refs:
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
verified_platform_refs:
  - "910C layered GMM precision and benchmark checks in tests/npu/PRECISION_VALIDATION.md and tests/npu/OPERATOR_BENCHMARKS.md"
related_issues:
  - "#372"
last_reviewed: 2027-01-01
---

# Layered grouped matmul operators

Operator ABI and runtime contracts for the Ascend 910C (`ascend910_93`)
layered routed-expert operators driven by `AsyncCAMLayeredExecutor`. See
[Ascend NPU custom ops build](../../../csrc/npu/README.md) for compilation
and packaging, and
[layered operator precision](../../../tests/npu/PRECISION_VALIDATION.md#layered-operator-precision)
for device checks.

## `grouped_matmul_swiglu_quant_v2_layered` (W13)

`grouped_matmul_swiglu_quant_v2_layered` is a fused
grouped-matmul + SiLU + dynamic-quantization CAM operator (A8W8 / A4W4 /
A8W4-MSD variants) built for `ascend910_93`. It is registered as
`torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered` (inference + Meta; no
autograd grad) and is excluded from `ascend950` builds. The default Async CAM
layered executor uses it for W4A8 and W8A8.

The trailing `swiglu_limit` argument defaults to `0.0` (no clipping). A finite
positive `L` computes `SiLU(min(gate, L)) * clamp(up, -L, L)` before output
quantization on A8W4 and A4W4. The gate has no lower clamp. Positive limits on
A8W8 are rejected. The layered W4A8 executor forwards the model's limit, including
DeepSeek-V4's `10.0`, in eager and graph execution. Rebuild both the native
extension and CANN package together when upgrading this interface.

A8W8 accepts an NZ weight as either an explicit five-dimensional view or the
three-dimensional logical view `npu_format_cast` produces over NZ storage; the
dimension and shape checks accept both, as the A8W4/A4W4 path already did.
`layer_index` is validated by element count at the ACLNN entry
(`GetViewShape().GetShapeSize() == 1`), not by the storage shape the tiling
context exposes - a rank-1 one-element `int64` tensor can arrive there as rank 2
`[1, 1]`.

Both `group_list_type` and `dequant_mode` reach the tiling only as data, while
the tiling cache is keyed on shape and tiling key: calls that share a shape
share the first call's tiling and its `group_list_type` / `dequant_mode`
values. Vary the shape when a process needs both values of either attribute.

For CANN 9.0.1, the layered ACLNN entry explicitly registers
`grouped_matmul_swiglu_quant_v2_layered.json` as a kernel configuration
candidate. The default runtime name conversion of `V2Layered` does not match
opbuild's filename (issue #372). No extra JSON aliases are installed.

No new NPU correctness, performance, or ACL graph support is claimed without
device validation. These operators are inference-only and do not transfer
shared-expert payloads.

## `grouped_matmul_layered` (W2) device group list

`torch.ops.afd_ascend.grouped_matmul_layered` requires a device `group_list`
tensor. It must be a nonempty 1D `int64` tensor on the same
NPU as `x[0]`, with one entry per expert in each layer's weight tensor.
`group_list_type=1` means counts and passes the tensor directly to ACLNN.
`group_list_type=0` means cumulative offsets, which are converted to counts on
the NPU. It accepts one merged 2D activation in `x`, `split_item=3`, and a
one-element device `int64` `layer_index`. Output rows come from `x[0].shape[0]`;
the caller can supply a capacity-sized activation without a group-count read.
`per_token_scale` is optional at the binding level; A8W4 MSD requires a
capacity-sized device `float32` tensor. An absent `group_list` and other split
modes are not supported by this binding.

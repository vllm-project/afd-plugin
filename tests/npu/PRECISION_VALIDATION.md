# NPU operator precision validation

Numerical precision suites, CPU golden methodology, and quantization contracts
for Ascend NPU operators under `tests/npu/`. See [NPU validation](README.md)
for the file inventory, runtime contract checks, and native setup, and
[NPU operator benchmarks](OPERATOR_BENCHMARKS.md) for latency harnesses.

## Async CAM routed precision

```bash
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_precision.py --dtype fp16 --dynamic-quant 0

# Multiple chunks, quantized BF16, and repeated use of the same HCCL windows.
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_precision.py --dtype bf16 --dynamic-quant 1 --capacity 4

# Empty experts and an entirely empty MoE participant still send completion.
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_precision.py --routing sparse --capacity 16

# Two independent Attention groups: receive order may vary by readiness.
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=6 \
  tests/npu/afd_async_precision.py --attn-ranks 4 --moe-ranks 2 --tp-size 2 \
  --lengths 7,5,3,1 --capacity 4
```

Run both dtypes with quantization 0 and 1, and both balanced/sparse routing.
The default input has distinct token/rank/layer values, distinct top-k IDs,
nonuniform FP32 weights, and a deterministic expert-dependent affine transform.

### CPU golden

The comparison baseline is a CPU golden built from the raw inputs, not from
anything the device returns. Every participating rank's `x`, `expert_ids` and
`expert_weights` are generated once on the CPU, and the golden is derived from
that same tensor that is handed to the operator, so no unrounded FP32 input can
enter the reference. Floating-point payloads, synthetic expert outputs, and the
final combine golden use the selected FP16/BF16 dtype. Device metadata is a
*compared object* and never an input to the reference: routing is rebuilt
independently from the raw `expert_ids`,
otherwise a wrong metadata field would be folded silently into the answer.

The checks answer different questions and are reported under separate labels:

| Layer | What the golden provides | Contract |
| --- | --- | --- |
| Routing and movement | Destination rank, expert and token for every logical route | Exact |
| Quantized dispatch | INT8 values and FP32 scales | Bit-identical under the versioned quantization contract |
| Weighted combine | FP32 multiply/accumulate in top-k slot order, then FP16/BF16 rounding | Compare against a golden with the same dtype as the device output |
| Quantization error | Quantized and unquantized CPU goldens in the selected FP16/BF16 dtype | Separate run-derived absolute budget |

Dispatch is validated per receive chunk: unquantized payloads, quantized INT8
values, and the FP32 dequantization scales must all be bit-identical to the
golden. Quantization is lossy; a payload or a scale that the source only copies
is not, so no tolerance is granted there. The quantization error itself is
reported separately, under its own budget — see the combine note below.

### Quantization contract

The dynamic-quantization contract is versioned in
`afd_async_common._quantize_contract()`, which is the single place allowed to
encode it. It mirrors `QuantProcess()` in
`csrc/npu/ascend_kernels/afd_async_dispatch_send/op_kernel`: per-row FP32
`amax`, multiplier `127/amax`, FP32 product rounding followed by
round-half-to-even, and the reciprocal
`1.0f/(127.0f/amax)` stored as the dequantization scale. The stored value is the
reciprocal of an already-rounded quotient, so it is *not* bit-identical to
`amax/127` in FP32 for most rows; the golden reproduces the kernel's form because
the scales are compared against the device. If the kernel's rounding, range, or
reciprocal convention changes, that function has to change with it and the
contract version must be bumped. A tolerance must never be widened to absorb a
contract change. The same scalar arithmetic is restated in plain Python (`f32`,
`quant_dynamic_scale`, `quant_stored_scale`, `quantize_row`) so CPU tests can pin
it without a tensor library.

Combine uses one CPU golden in the selected FP16/BF16 dtype. The CPU follows the
native arithmetic: multiply and accumulate in FP32 in top-k slot order, then
round once to the output dtype. FP32 is an intermediate arithmetic dtype; the
acceptance baseline is the rounded FP16/BF16 result.

With quantization enabled, a separate CPU golden applies the same expert
transform and weighted combination to the unquantized inputs. Both goldens have
the selected FP16/BF16 dtype. Their difference is checked against an explicit,
run-derived absolute error budget with `rtol=0`, independently of the device
comparison. Quantization error is reported separately from the combine tolerance.

Final combine uses `atol=rtol=0.001` for FP16 and `atol=rtol=0.008` for BF16,
with nonfinite mismatches rejected. Mismatch reports include the number of
bitwise-differing elements, `max_abs_error`, `relative_l2`, the count outside
tolerance, and the first differing index. FP64 is used only to calculate error
diagnostics, never as the golden acceptance dtype. Zero-tolerance checks compare
bit patterns, including the sign of zero.

Only valid payload/scale rows are inspected; unused capacity is uninitialized.
The receive anchor is FP16/BF16 and is separate from INT8 send placeholders.
Inputs deliberately have nonzero row maxima for dynamic quantization; zero-row
quantization, duplicate expert IDs, invalid device metadata injection, graph
execution, and concurrent layers require separate hardware qualification.

## Layered operator precision

The W4A8/W8A8 executor chains and the W13/W2 precision suites each use one
device and no collective. Run the CPU contracts first, then rebuild the matching
extension/vendor library and run the device checks:

```bash
pytest -q tests/unit/test_envs.py tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py
SOC_VERSION=910c pytest -q tests/npu/test_gmm_layered.py \
  tests/npu/test_gmm_swiglu_quant_v2_layered.py
```

```bash
SOC_VERSION=910c AFD_RUN_ASCEND_OP_RUNTIME=1 LOCAL_RANK=0 \
  pytest -o addopts= -v -ra -s \
  tests/npu/test_afd_async_layered_w4a8.py \
  tests/npu/test_afd_async_layered_w8a8.py \
  tests/npu/test_gmm_swiglu_quant_v2_layered_precision.py \
  tests/npu/test_gmm_layered_device_group_list.py
```

The W4A8 chain compares valid rows with an FP32 reference across distinct
nonzero weights/compensation, per-channel/per-group scales, interleaved layer
IDs, empty/uneven/full expert counts and poisoned capacity tails. Positive
clipping limits use exactly representable matmuls to avoid FP16 cancellation;
zero-limit cases retain the random reference, with the same tolerance.
The W8A8 chain compares native operators and exact eager/FULL replay.
These operator checks do not establish distributed completion or checkpoint
accuracy; use the [model E2E guide](../e2e/README.md) for those gates.

Checkpoint comparisons must hold the checkpoint and deployment settings fixed.
Record parameter shapes/dtypes/formats, versions, startup path, accuracy, peak
memory and traces. Cover empty ranks, multi-chunk layers, interleaved DP work
and async ubatching. Check for layer-ID/count metadata D2H between receive and
send; measure group synchronization separately. Performance claims require a
controlled A/B comparison. A skipped device check establishes no qualification.

`test_gmm_swiglu_quant_v2_layered_precision.py` collects 27 cases against W13:
11 base cases covering `a8w8` and `a8w4` (plus layer distinction and pure-Python
shape-uniqueness checks) and 16 clipped-SwiGLU cases (8 eager clamp checks and
8 ACL-graph device `layer_index` checks across `a8w4` and `a4w4` for both
`dequant_mode` and `group_list_type` values). The base suite uses two reference
strategies because only `a8w8` has a usable built-in counterpart:

| Scenario | Reference | Why |
| --- | --- | --- |
| `a8w8` | built-in `npu_grouped_matmul_swiglu_quant_v2` | Same operator family on the selected layer, so a differential comparison holds |
| `a8w4` | CPU golden in the module | The built-in derives its output width from the weight's own last dimension, which for an `[E, K, N // 8]` int32 weight is `N // 8` while the kernel unpacks int4 and expects `N`, so it allocates an output eight times too narrow |

It also checks that the two layers produce different output, so a wrong
`layer_index` cannot pass unnoticed, and that both `group_list_type` values are
correct in either call order.

**Each attribute combination gets its own activation row count, deliberately.**
The tiling is cached per shape and tiling key, and neither `group_list_type` nor
`dequant_mode` is part of that key - both reach the tiling only as data, and the
A8W8 fusion path pins a constant key. Two combinations sharing a shape in one
process therefore reuse whichever tiling ran first, *along with its attribute
values*. That is not hypothetical: it made this suite report a failure while the
operator was correct. `test_variant_shapes_are_distinct` asserts the invariant
in pure Python, so it also runs in the unopted-in collection.

`test_gmm_layered_device_group_list.py` collects 4 cases against W2, over both
scenarios and both `group_list_type` values, and is the regression for a
device-produced group list (the interface merged in PR #384). Set
`AFD_GMM_PROFILE_TRACE=/path/to/trace` to export one Chrome trace per group-list
representation; only the layered invocation is profiled.

Both suites are A8W4 MSD on one side or the other, and that path may rewrite the
activation buffer it was handed. Every invocation therefore gets its own clone;
without it, whichever op runs first changes what the second sees.

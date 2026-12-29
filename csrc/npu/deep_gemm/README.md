# Ascend 950 asynchronous MegaMoE

This directory builds the three 4A4F operators in `afd_deep_gemm` independently
of vLLM. The framework connector is pending. The comparison scripts use
the image's `deep_gemm` installation as the synchronous reference.

## Build with CP1 merging

Run from the repository root in an Ascend 950 development container.
The build compiles the C++ extension and nine device kernels (three operators
for each CP width). It verifies the ELF metadata and a second JIT cache lookup
without initializing an NPU.

```bash
export AFD_DG_COMBINE_TRANSPORT=urma
export AFD_DG_SOURCE_ORDER=interleaved
export AFD_DG_FFN_PROFILE=0
AFD_MAX_MBT=65536 bash csrc/npu/deep_gemm/build_merged.sh
```

Load the extension and the matching JIT cache in the process that will use it.
Run the following check from the repository root in a fresh shell.

```bash
source csrc/npu/deep_gemm/env.sh
DG_ROOT=$(readlink -f csrc/npu/deep_gemm/build/merged-current)
export PYTHONPATH="$DG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export DG_JIT_CACHE_DIR=$(sed -n 's/^OFFLINE_CACHE=//p' "$DG_ROOT/offline.log")
export AFD_DG_MERGE_LIMIT=8
python3 - <<'PY'
import afd_deep_gemm as dg
assert dg._C._async_max_mbt == 65536
assert dg._C._async_merge_capacity == 8
assert dg._C._async_return_on_idle
print(dg.__file__, dg._C._async_dims)
PY
```

| Setting | Merged build | Behavior |
| --- | --- | --- |
| `AFD_MAX_MBT` | 8192 by default | Build-time budget across the two slots on one A rank. 65536 yields 32768 rows per slot. Check `_async_dims[3]` for physical capacity. |
| `AFD_DG_MERGE_LIMIT` | 4 by default | CP1 can claim 1 to 8 ready slots of the same layer. Use 1 for one slot per claim. |
| `AFD_DG_SOURCE_ORDER` | `interleaved` | Choose interleaved or `contiguous` source reads. |
| `AFD_DG_COMBINE_TRANSPORT` | `urma` | Use URMA WRITE or `mte` to return routed rows to the source A rank. |
| `AFD_DG_FFN_PROFILE` | 0 | Enable FFN diagnostics with 1 and supply an int64 tensor of 32 words per launch. |

All ranks must agree on the runtime settings before buffer registration.
The two fixed-count builds below default to MTE and contiguous reads.
Their receipt size differs from the merged CP1 build. Keep each extension
with its own cache and launch protocol.

## Operator contract

Use one HCCL group ordered A0–A3 then F0–F3. Each A owns two slots and one
shared FP8 expert. Each F owns 96 consecutive routed FP4 experts. The model
uses 5120 hidden channels, 2304 intermediate channels and six routes per token.

1. Create `AsyncMegaBuffer(group, attn_ranks_per_dp=cp)` on all ranks.
   Use `transform_weights_for_mega_moe` and bind 1 to 40 layers in the same
   order with `bind_weights`. Separate A and F process groups may use a common
   `union_store` during initialization.
2. Each A calls `acquire(slot, rows)`, fills FP8 activations, packed scales,
   expert IDs and route weights, then calls `async_attn_send(buffer, slot, layer)`
   on the producer stream. Send publishes routing metadata. The activations
   stay on their source A rank until the matching receive completes.
3. Each F preposts `async_mega_ffn(buffer, receipt)` on one ordered stream.
   The kernel claims ready work, reads the selected A slots, computes routed
   experts and writes BF16 rows directly to their originating slots.
   With URMA, completion of the writes precedes the per-slot done flag.
4. Each A passes the original ticket to `async_attn_recv(buffer, ticket)`.
   Recv computes the shared expert, waits for all four owners, reduces in FP32
   and returns BF16. The next acquire waits for the previous Recv on that slot.
5. Pair every Send with a Recv and call `finish()` collectively. Maintain
   sufficient FFN submissions until all A ranks have drained their tickets.
   Keep the group and buffers alive until shutdown completes.

| Topology | A groups | Claim and contiguous int32 receipt |
| --- | --- | --- |
| DP4 CP1 | 0, 1, 2, 3 separately | Merged build selects up to eight physical slots, shape `[8, 5]` even at limit 1. Fixed-count build uses `[5]`. |
| DP2 CP2 | (0, 1), (2, 3) | A whole group at one slot, shape `[5]`. |
| DP1 CP4 | (0, 1, 2, 3) | A whole group at one slot, shape `[5]`. |

The CP1 merged kernel selects the first ready slot in round-robin order and
scans the remaining slots once for ready tickets of the same layer. Two slots
can belong to the same DP. Each F chooses independently. Receipt fields are
generation, lane, layer, rows and local routes. A zero first generation with
lane -1 indicates idle and requires another submission. A zero first generation
with a nonnegative lane indicates close.

CP2 and CP4 use fixed groups. Publish each participating slot on every member,
including empty members with zero rows. Skip a completely empty group on all
members together. Issue the same slot and layer sequence within each group.

## Single-layer tests

The test scripts use fixed-count kernels. Start in a fresh shell at the
repository root with the image's synchronous `deep_gemm` package installed.
Reserve all eight cards before running any measurement. The two build commands
below can run without an NPU context.

```bash
dg=csrc/npu/deep_gemm
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved
bash "$dg/build_async.sh"
bash "$dg/compare_cp.sh"
```

The CP test runs the image's EP4 reference and checks CP1, CP2 and CP4 against
it, including BF16 outputs, weights, route counts, receipts, unequal rows,
empty inputs and shutdown. Inspect `cp_metrics.zip` in the printed `RUN_DIR`.

| Entry point | Scope | Output in the run directory |
| --- | --- | --- |
| [compare_equal.sh](compare_equal.sh) | Equal-length CP1 check for one and two slots | `equal_metrics.zip` |
| [compare_cp.sh](compare_cp.sh) | All CP widths, including empty and unequal inputs | `cp_metrics.zip` |
| [measure_ready.sh](measure_ready.sh) | CP4 continuous and delayed service times | `ready_metrics.zip` |
| [sweep_bs.sh](sweep_bs.sh) | Separate 64K build, image EP4/EP8 and asynchronous CP1/2/4 | `raw.zip` |

For the sweep, set `BS_BUILD` to the directory printed by the first command
and `RUN_DIR` to the directory printed by the second.

```bash
bash "$dg/build_sweep.sh"
BS_BUILD=/path/to/bs.build bash "$dg/sweep_bs.sh" --rows 128 4096 32768 65536
python3 "$dg/sweep_report.py" "$RUN_DIR/raw.zip" --out "$RUN_DIR/stats"
```

The denominator counts valid routed expert assignments. The shared expert
contributes time only. Inputs are already quantized. For T rows per input
rank, the split operators and EP4 each handle 24T routes, and EP8 handles
48T routes. Compare split T with EP8 T/2 for equal total work. The optional
[FFN diagnostics](ffn_profile.py) use overlapping per-core intervals and
cannot be summed as wall time. These tests do not qualify dynamic merging
or end-to-end inference.

## Sources

- [DeepGEMM-Ascend fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) supplies the shared layout, scheduler, SIMD primitives, weight transforms and communication helpers. See the [MIT license](LICENSE).
- DeepJIT `18fe520b0473fc45d32d2f0e86923da707de19ab` supplies the Ascend JIT backend. See its [MIT license](third-party/deep-jit/LICENSE).

---
title: Mega multi-source FFN plan host contract
kind: design
status: draft
owners:
  - "@Pingzii"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/connectors/npu/async_mega/mega_runtime.py"
  - "csrc/npu/ascend_kernels/mega_utils/mega_pair_plan_contract.h"
  - "csrc/npu/pybind/afd_async_mega/mega_ffn.cpp"
  - "csrc/npu/ascend_kernels/afd_async_mega_ffn_arch35/op_host/op_tiling/arch35/mega_ffn_tiling.cpp"
  - "csrc/npu/ascend_kernels/afd_async_mega_ffn_arch35/op_kernel/afd_async_mega_ffn_tiling.h"
depends_on:
  - "../module/connector_contracts.md"
  - "../module/execution_platforms.md"
validation_paths:
  - "tests/unit/connectors/npu/test_mega_pair_plan_contract.py"
  - "tests/unit/connectors/npu/async_mega/test_mega_runtime.py"
upstream_refs:
  - "AFD submission base: main 925550553e8f0f3e51dad41c7fa15877803f0cbe"
  - "Host contract source: 5757e00f87b92c5aefc4b6dbf44109b43d0f44f5 and 16a252bfabe90d5910f1e7b70673dd71aa81b5d5"
  - "Target runtime: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM-Ascend target: 7dcdb690caf879a17ab07382880d5773f5202e20"
verified_platform_refs:
  - "Host-only contract; CANN and multi-source device execution remain unqualified"
related_issues:
  - "#778"
last_reviewed: 2026-12-26
---

# Mega multi-source plan host contract

This document describes a host-only foundation for the F-side ready-task
batching in [RFC #778](https://github.com/vllm-project/afd-plugin/issues/778).
It does not describe an implemented multi-source device protocol.

## Configuration forms

The existing 17-value configuration remains the production form. F selects one
Attention DP source through the existing device protocol.

The test-only 22-value form appends five signed integer values:

| Index | Meaning |
| --- | --- |
| 17 | Source count: 1 or 2 |
| 18 | First source DP index |
| 19 | First source sequence |
| 20 | Second source DP index, or -1 when unused |
| 21 | Second source sequence, or 0 when unused |

DP values are DP indices, not Attention rank offsets. A DP comprises the
existing contiguous Attention TP × PCP members; its width is the
connector-negotiated `attn_ranks_per_dp` and remains configuration index 11.
Adding a second source does not change that width. Sources must use distinct
DP indices. Each active sequence is in `[1, SPLIT_SEQUENCE_MAX]`; different
sources may use different sequences. A source DP `d` starts at rank
`d * dp_width` and includes `dp_width` members.

The host contract validates geometry, source count, DP/sequence ranges,
duplicate DPs, unused sentinels, and capacity overflow. It does not prove that
the named generations are published or available on a device. Those readiness
and lifecycle checks belong to the future device protocol.

## Capacity

For the existing geometry, the parser derives:

```text
local_experts = num_experts / moe_ranks
source_factor = 1 for legacy; source_count for an explicit plan
max_output = capacity * source_factor * dp_width * min(top_k, local_experts)
```

Overflow beyond the supported signed 32-bit tiling range is rejected.
Unused explicit-plan fields are initialized to safe defaults for the legacy
configuration. This host calculation is not evidence that device workspace
allocation and dispatch/combine support a larger batch.

## Execution guard

`Parse()` accepts valid explicit plans for host tests. `CheckExecution()` returns
`ExplicitPlanUnsupported` for **every** explicit plan. Both the binding and
host tiling apply this guard before device execution, including for an
explicit single-source plan.

There is no production 22-value caller. `pair_configuration()` and
`mega_ffn_pair()` are test-only helpers. Removing the guard is not a way to
enable batching: the selector, multi-source claim, dispatch, expert aggregation,
combine, per-source return, and completion/recycling protocol must first be
implemented and qualified.

## GLM ownership

This generic host contract preserves existing Mega configuration fields. It
does not change model ownership. In RFC #778's GLM asynchronous path, A owns
the router/shared experts and F owns routed experts; GLM uses
`shared_experts=0` on F. Future GLM F-side batching aggregates routed rows for
compatible physical weight banks. Shared-expert computation stays on A.

## Host checks and qualification boundary

- `tests/unit/connectors/npu/test_mega_pair_plan_contract.py` compiles and
  exercises the shared production C++ header when a supported host compiler
  is available. A compiler-related skip must be reported as a skip.
- `tests/unit/connectors/npu/async_mega/test_mega_runtime.py` checks the Python
  configuration/helper behavior.
- Binding/tiling CANN compilation, legacy NPU regression, multi-source device
  correctness, model integration, and performance are separate gates.

Report all results against the final submission SHA. The earlier unmodified
T0 result is not a result for this interface.

---
title: AFD module design index
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/**"
  - "csrc/**"
  - "setup.py"
  - "MANIFEST.in"
  - "pyproject.toml"
depends_on: []
validation_paths:
  - "tests/unit/**"
  - "tests/e2e/**"
upstream_refs:
  - "GPU target vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM-Ascend target 7dcdb690caf879a17ab07382880d5773f5202e20"
verified_platform_refs:
  - "CUDA: tests/e2e marked e2e with AFD_E2E_BACKEND=gpu; no canonical image is recorded"
  - "Ascend: current target in docs/installation.md; V2-Lite and DSV4 Flash W4A8 evidence in docs/support.md; older environments remain historical"
related_issues:
  - "#129"
last_reviewed: 2026-11-09
---

# AFD module design

This directory is the routing and ownership layer for AFD module design. Each
document declares its own status. A document remains `draft` until its owners
verify boundaries, invariants, and validation evidence. The documents record
plugin, role runtime, connector, model, platform, compatibility, and E2E
testing contracts; open interfaces remain explicitly draft.

`last_reviewed` records documentation review, not hardware qualification.
For installation, deployment and validation, use the [documentation index](../../README.md).

## Reading order

1. [Plugin boundary](plugin_boundary.md) for registration, configuration, and
   supported upstream boundaries.
2. [Attention runtime](attention_runtime.md) or
   [FFN runtime](ffn_runtime.md) for role lifecycle and execution flow.
3. [Connector contracts](connector_contracts.md) and
   [model integration](model_integration.md) for the handoff between roles.
4. [Execution platforms](execution_platforms.md) for CUDA/NPU mechanisms.
5. [Compatibility and patches](compatibility_and_patches.md) before modifying
   upstream compatibility behavior.
6. [E2E testing](e2e_testing.md) after the production modules, for hardware
   gate structure, pass criteria, and rules for adding cases.

For the NPU implementations, see the [compact CAM operators](../npu/cam_async_routed_ops.md),
[Async FFN runtime](../npu/async_ffn_runtime.md),
[Ascend 950 registered buffers](../npu/ascend950_afd_async_registered.md)
and [V4.1 Attention execution](../npu/v41_afd_execution.md).

## Dependency direction

Dependencies flow from role and integration modules toward shared boundaries;
platform and compatibility modules adapt those boundaries to upstream
runtimes. A lower-level document must not depend on a role implementation.

```mermaid
flowchart LR
    ATT["Attention runtime"] --> CONN["Connector contracts"]
    FFN["FFN runtime"] --> CONN
    MODEL["Model integration"] --> CONN
    ATT --> MODEL
    FFN --> MODEL
    ATT --> PLAT["Execution platforms"]
    FFN --> PLAT
    MODEL --> PLAT
    CONN --> PLAT
    ATT --> COMPAT["Compatibility and patches"]
    FFN --> COMPAT
    CONN --> BOUNDARY["Plugin boundary"]
    PLAT --> BOUNDARY
    COMPAT --> BOUNDARY
```

## Production path routing

Every shipped Python path, native build path, and packaging file has one
primary document. Related documents may discuss a path but do not own its
contract. File-level entries deliberately resolve mixed directories.

| Primary document | Production paths |
| --- | --- |
| [Plugin boundary](plugin_boundary.md) | `afd_plugin/__init__.py`, `afd_plugin/config.py`, `afd_plugin/config_utils.py`, `afd_plugin/envs.py`, `afd_plugin/entrypoints/**/*.py`, `afd_plugin/validation.py`, `afd_plugin/py.typed`, `afd_plugin/v1/__init__.py`, `afd_plugin/v1/fault_tolerance/**/*.py` (including [topology management](plugin_boundary.md#recovery-endpoint-lifecycle) and [EngineCore recovery](plugin_boundary.md#engine-recovery-control)), `afd_plugin/v1/worker/__init__.py`, `afd_plugin/v1/worker/npu/__init__.py`, `pyproject.toml` |
| [Attention runtime](attention_runtime.md) | `afd_plugin/v1/worker/attention_metadata.py`, `afd_plugin/v1/worker/attention_model_runner_v2.py`, `afd_plugin/v1/worker/attention_worker.py`, `afd_plugin/v1/worker/npu/attention_metadata.py`, `afd_plugin/v1/worker/npu/attention_model_runner_v2.py`, `afd_plugin/v1/worker/npu/attention_worker.py`, `afd_plugin/v1/worker/npu/dspark_speculator.py` |
| [FFN runtime](ffn_runtime.md) | `afd_plugin/ffn_faas/**`, `afd_plugin/v1/worker/ffn_metadata.py`, `afd_plugin/v1/worker/ffn_model_runner.py`, `afd_plugin/v1/worker/ffn_routed_experts_model_runner.py`, `afd_plugin/v1/worker/ffn_worker.py`, `afd_plugin/v1/worker/npu/ffn_model_runner.py`, `afd_plugin/v1/worker/npu/async_ffn_model_runner.py`, `afd_plugin/v1/worker/npu/async_mega_ffn_model_runner.py`, `afd_plugin/v1/worker/npu/ffn_compute_backend.py`, `afd_plugin/v1/worker/npu/ffn_worker.py` |
| [Connector contracts](connector_contracts.md) | `afd_plugin/connectors/**/*.py` (including [CAM session recovery](connector_contracts.md#cam-session-recovery)), `afd_plugin/connectors/npu/bin/**`, `afd_plugin/distributed/**/*.py` |
| [Model integration](model_integration.md) | `afd_plugin/model_executor/**/*.py` (including [CAM FFN shard placement](../../../afd_plugin/model_executor/models/npu/deepseek_v4_cam_shard.py)), `afd_plugin/forward_context.py` |
| [Execution platforms](execution_platforms.md) | `afd_plugin/_cam_v2_topology.py`, `afd_plugin/compat/profiler.py`, `afd_plugin/compat/npu/forward_context.py`, `afd_plugin/compat/npu/ops.py`, `afd_plugin/compat/npu/profiler.py`, `afd_plugin/execution_plan.py`, `afd_plugin/v1/worker/cuda_graph.py`, `afd_plugin/v1/worker/dbo.py`, `afd_plugin/v1/worker/npu/mla_graph.py`, `afd_plugin/v1/worker/npu/recovery.py`, `afd_plugin/v1/worker/npu/recovery_streams.py`, `afd_plugin/v1/worker/npu/ubatch_runner.py`, `csrc/**` (including [Push receive cancellation](../npu/cam_async_routed_ops.md#push-receive-cancellation)), `setup.py`, `MANIFEST.in` |
| [Compatibility and patches](compatibility_and_patches.md) | `afd_plugin/compat/__init__.py`, `afd_plugin/compat/vllm.py`, `afd_plugin/compat/npu/__init__.py`, `afd_plugin/compat/npu/afd_async_mxfp_stack.py`, `afd_plugin/compat/npu/feature_validation.py`, `afd_plugin/compat/npu/routing_ids.py`, `afd_plugin/compat/npu/runtime.py`, `afd_plugin/compat/npu/runtime_config.py`, `afd_plugin/compat/patches/**/*.py` |

The routing inventory covers runtime and package code under `afd_plugin/**`,
native sources under `csrc/**`, and packaging files that affect shipped
artifacts. Tests, development tools, recipes, generated files, user guides,
and design documents are outside the production ownership inventory.
The repository-level test contract is owned separately by
[E2E testing](e2e_testing.md).

## Document status

| Status | Meaning |
| --- | --- |
| `draft` | Boundaries or evidence still require owner review. Statements describe current intent and are not stable contracts. |
| `normative` | Owners have approved the boundary, invariants, upstream references, and enforcement evidence. |

Only identified invariant blocks in a `normative` document may use `MUST`,
`MUST NOT`, or `SHOULD` as contract terms.

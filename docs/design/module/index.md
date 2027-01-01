---
title: AFD module design index
kind: module
status: normative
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
  - "GPU target vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
verified_platform_refs:
  - "CUDA: tests/e2e marked e2e with AFD_E2E_BACKEND=gpu; no canonical image is recorded"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
related_issues:
  - "#129"
last_reviewed: 2027-01-01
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
| [Plugin boundary](plugin_boundary.md) | `afd_plugin/__init__.py`, `afd_plugin/config.py`, `afd_plugin/config_utils.py`, `afd_plugin/envs.py`, `afd_plugin/validation.py`, `afd_plugin/py.typed`, `afd_plugin/v1/__init__.py`, `afd_plugin/v1/worker/__init__.py`, `afd_plugin/v1/worker/npu/__init__.py`, `pyproject.toml` |
| [Attention runtime](attention_runtime.md) | `afd_plugin/v1/worker/attention_metadata.py`, `afd_plugin/v1/worker/attention_model_runner_v2.py`, `afd_plugin/v1/worker/attention_worker.py`, `afd_plugin/v1/worker/npu/attention_metadata.py`, `afd_plugin/v1/worker/npu/attention_model_runner_v2.py`, `afd_plugin/v1/worker/npu/attention_worker.py`, `afd_plugin/v1/worker/npu/dspark_speculator.py` |
| [FFN runtime](ffn_runtime.md) | `afd_plugin/ffn_faas/**`, `afd_plugin/v1/worker/ffn_metadata.py`, `afd_plugin/v1/worker/ffn_model_runner.py`, `afd_plugin/v1/worker/ffn_routed_experts_model_runner.py`, `afd_plugin/v1/worker/ffn_worker.py`, `afd_plugin/v1/worker/npu/ffn_model_runner.py`, `afd_plugin/v1/worker/npu/async_ffn_model_runner.py`, `afd_plugin/v1/worker/npu/async_mega_ffn_model_runner.py`, `afd_plugin/v1/worker/npu/ffn_worker.py` |
| [Connector contracts](connector_contracts.md) | `afd_plugin/connectors/**/*.py`, `afd_plugin/distributed/**/*.py` |
| [Model integration](model_integration.md) | `afd_plugin/model_executor/**/*.py`, `afd_plugin/forward_context.py` |
| [Execution platforms](execution_platforms.md) | `afd_plugin/compat/profiler.py`, `afd_plugin/compat/npu/forward_context.py`, `afd_plugin/compat/npu/ops.py`, `afd_plugin/compat/npu/profiler.py`, `afd_plugin/v1/worker/cuda_graph.py`, `afd_plugin/v1/worker/dbo.py`, `afd_plugin/v1/worker/npu/mla_graph.py`, `afd_plugin/v1/worker/npu/ubatch_runner.py`, `csrc/**`, `setup.py`, `MANIFEST.in` |
| [Compatibility and patches](compatibility_and_patches.md) | `afd_plugin/compat/__init__.py`, `afd_plugin/compat/vllm.py`, `afd_plugin/compat/vllm_backport.py`, `afd_plugin/compat/npu/__init__.py`, `afd_plugin/compat/npu/feature_validation.py`, `afd_plugin/compat/npu/routing_ids.py`, `afd_plugin/compat/npu/runtime.py`, `afd_plugin/compat/npu/runtime_config.py`, `afd_plugin/compat/patches/**/*.py` |

The routing inventory covers runtime and package code under `afd_plugin/**`,
native sources under `csrc/**`, and packaging files that affect shipped
artifacts. Tests, development tools, recipes, generated files, user guides,
and design documents are outside the production ownership inventory.
The repository-level test contract is owned separately by
[E2E testing](e2e_testing.md).

## Backend design deep dives

Backend-specific design documents under `docs/design/<backend>/` use
`kind: design` and `primary_code_paths: []`. They deepen contracts owned by a
module document without duplicating primary production ownership:

| Document | Supplements | Scope |
| --- | --- | --- |
| [CUDA model adapters](../gpu/model_adapters.md) | [Model integration](model_integration.md), [FFN runtime](ffn_runtime.md) | Per-model CUDA role boundaries (GLM-5.x, DeepSeek V4/V4.1, Qwen3/3.5/3.6, Gemma 4) |
| [GPU FFN service migration baseline](../gpu/ffn_service_migration.md) | [FFN runtime](ffn_runtime.md), [E2E testing](e2e_testing.md) | RFC #641 Phase 0.1 recipe/E2E crosswalk, native baselines, and coverage gaps |
| [Ascend model adapters](../npu/model_adapters.md) | [Model integration](model_integration.md), [FFN runtime](ffn_runtime.md) | Per-model Ascend NPU role boundaries (DeepSeek V4, DeepSeek V4.1) |
| [Async FFN runtime](../npu/async_ffn_runtime.md) | [FFN runtime](ffn_runtime.md), [Connector contracts](connector_contracts.md) | MRV2 Async CAM FFN eager/FULL capture, Push/Pull sessions, and shutdown |
| [Routed CAM operators](../npu/cam_async_routed_ops.md) | [Execution platforms](execution_platforms.md), [Connector contracts](connector_contracts.md) | Ascend 910C routed-only CAM compact protocol and native operator contract |
| [Layered GMM operators](../npu/layered_gmm_ops.md) | [Execution platforms](execution_platforms.md), [FFN runtime](ffn_runtime.md) | Ascend 910C layered W13/W2 grouped matmul operator ABI and tiling contracts |

## Document status

| Status | Meaning |
| --- | --- |
| `draft` | Boundaries or evidence still require owner review. Statements describe current intent and are not stable contracts. |
| `normative` | Owners have approved the boundary, invariants, upstream references, and enforcement evidence. |

To promote a `draft` module document to `normative`, its owners verify that:
(1) `primary_code_paths`, `validation_paths`, and `owners` match the live tree
and `.github/CODEOWNERS`; (2) `upstream_refs` reflect the current pinned
runtime; and (3) every enforceable requirement is written as a numbered
invariant block with matching test evidence.

## Governance invariants

The following invariants are normative and enforced automatically by
`tools/pre_commit/check_docs.py` and `tests/unit/package/test_docs_contracts.py`:

- `INDEX-INV-001`: Every shipped production file (`afd_plugin/**/*.py`,
  `csrc/**`, `setup.py`, `MANIFEST.in`, `pyproject.toml`) MUST be owned by
  exactly one `docs/design/module/*.md` document via `primary_code_paths`, and
  the production path routing table in this index MUST match those frontmatter
  declarations.
- `INDEX-INV-002`: Every `validation_paths` pattern in `docs/design/` MUST
  resolve to at least one existing file with no duplicates per document, and
  every unit test file under `tests/unit/**/test_*.py` MUST fall under at least
  one non-index module document's `validation_paths`.
- `INDEX-INV-003`: Every owner listed in `.github/CODEOWNERS` for a file
  matched by a module document's `primary_code_paths` MUST appear in that
  document's `owners` frontmatter list.
- `INDEX-INV-004`: Only identified invariant blocks in a `normative` document
  may use `MUST`, `MUST NOT`, or `SHOULD` as contract terms; `draft` design
  documents MUST NOT use standalone RFC contract keywords outside code spans.

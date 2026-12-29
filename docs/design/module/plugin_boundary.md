---
title: Plugin boundary
kind: module
status: normative
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths:
  - "afd_plugin/__init__.py"
  - "afd_plugin/config.py"
  - "afd_plugin/config_utils.py"
  - "afd_plugin/envs.py"
  - "afd_plugin/validation.py"
  - "afd_plugin/py.typed"
  - "afd_plugin/v1/__init__.py"
  - "afd_plugin/v1/worker/__init__.py"
  - "afd_plugin/v1/worker/npu/__init__.py"
  - "pyproject.toml"
related_code_paths:
  - "afd_plugin/compat/**"
  - "afd_plugin/v1/worker/**"
depends_on: []
validation_paths:
  - "tests/unit/config/**"
  - "tests/unit/package/test_docs_contracts.py"
  - "tests/unit/package/test_package.py"
  - "tests/unit/test_envs.py"
  - "tests/unit/test_sync_attention_gate_validation.py"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_runtime_classpaths.py"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "vLLM vllm.general_plugins entry-point group"
  - "vLLM vllm.config.VllmConfig"
verified_platform_refs:
  - "CPU-only import and configuration tests in tests/unit"
  - "CUDA launch paths in tests/e2e"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
related_issues:
  - "#89"
  - "#129"
last_reviewed: 2026-12-28
---

# Plugin boundary

## Purpose and boundary

This document owns plugin registration, public class-path routing, common AFD
configuration and validation, CPU-safe imports, and the supported upstream
environment. Packaging of native platform artifacts belongs to
[execution platforms](execution_platforms.md).

## Ownership and dependency direction

The plugin boundary is the lowest shared AFD layer. Runtime, connector, model,
platform, and compatibility modules may consume it; it must not import their
device runtime dependencies during CPU-safe package, configuration, or
validation imports.

## Implementation evidence

This specification records current behavior and links to the source and tests
that enforce it. RFC #89 settled the current activation and connector
configuration shape; this document does not make the remaining factory or
runtime extension surfaces stable.

| Area | Source | Focused validation |
| --- | --- | --- |
| Package import and registration | [`afd_plugin/__init__.py`](../../../afd_plugin/__init__.py), [`pyproject.toml`](../../../pyproject.toml) | [`test_package.py`](../../../tests/unit/package/test_package.py) |
| Configuration schema and parsing | [`afd_plugin/config.py`](../../../afd_plugin/config.py), [`afd_plugin/config_utils.py`](../../../afd_plugin/config_utils.py) | [`test_config.py`](../../../tests/unit/config/test_config.py) |
| Runtime wiring validation | [`afd_plugin/validation.py`](../../../afd_plugin/validation.py) | [`test_validation.py`](../../../tests/unit/config/test_validation.py), [`test_runtime_classpaths.py`](../../../tests/unit/v1/worker/test_runtime_classpaths.py) |
| Environment switches | [`afd_plugin/envs.py`](../../../afd_plugin/envs.py) | [`test_envs.py`](../../../tests/unit/test_envs.py) |
| Lazy runtime exports | [`afd_plugin/v1/worker/__init__.py`](../../../afd_plugin/v1/worker/__init__.py), [`afd_plugin/v1/worker/npu/__init__.py`](../../../afd_plugin/v1/worker/npu/__init__.py) | [`test_runtime_classpaths.py`](../../../tests/unit/v1/worker/test_runtime_classpaths.py) |

## Import and packaging boundary

The main vLLM entry point is `afd = "afd_plugin:register_afd"` in the
`vllm.general_plugins` group. The package has no mandatory runtime dependency;
the `vllm` extra pins the supported vLLM release, and the supported Python
range is declared in `pyproject.toml`.

For native A3 Prefill, explicitly listing `afd_ascend_ops` in `VLLM_PLUGINS`
without `afd` runs only the Ascend vendor setup. This keeps the native model
and worker registrations intact. Discovering or selecting `afd` alone
preserves the native A3 vendor order.

Importing `afd_plugin`, `afd_plugin.config`, or `afd_plugin.validation` is
CPU-safe. The package root uses standard-library/package metadata helpers and
AFD configuration without importing a device runtime. CUDA, Ascend, vLLM
worker, and model modules are loaded lazily through `__getattr__`, connector
factory loaders, or `register_afd()`. This separation supports package and
configuration inspection on development hosts without vLLM or a device
backend.

## Registration lifecycle

`register_afd()` is process-local and guarded by `_registered`. Its current
order and failure behavior are:

| Step | Behavior | Failure policy |
| --- | --- | --- |
| 1 | Return if registration already completed. | No-op. |
| 2 | Apply the opt-in spawn policy and detect vLLM. If absent, mark registration complete. | CPU-only use remains available. |
| 3 | Publish the A5 vendor after native vendors when its private API is present, then resolve `current_platform.device_type`. | Before CANN operator lookup. Errors propagate. |
| 4 | Check the installed vLLM version with `strict=False`. | A mismatch warns. Check failures are logged at debug level. |
| 5 | On NPU, import both async DP patches. On all platforms, import config validation and engine core patches. | Best effort in one `try` block. An early failure skips later imports. |
| 6 | Register the plugin-owned `afd_balanced` routing strategy. | Required. Errors propagate. |
| 7 | Register the DBO yield custom op. | Best effort. Failures are logged at debug level. |
| 8 | On NPU, install the Ascend config factory before schedulers can construct native config. | Required on NPU. Errors propagate. |
| 9 | Register the AFD model architecture mappings with `ModelRegistry`. | Required. Errors propagate. |
| 10 | Mark registration complete. | Subsequent calls return immediately. A propagated error leaves `_registered` false. |

```mermaid
flowchart TD
    CALL["register_afd()"] --> DONE{"Already registered?"}
    DONE -- Yes --> RETURN["Return"]
    DONE -- No --> SPAWN["Apply opt-in spawn policy"]
    SPAWN --> FOUND{"vLLM discoverable?"}
    FOUND -- No --> COMPLETE["Mark registration complete"]
    FOUND -- Yes --> PLATFORM["Publish available A5 vendor, resolve platform"]
    PLATFORM --> VERSION["Non-strict version check"]
    VERSION --> CORE["Best effort, async DP on NPU then shared patches"]
    CORE --> ROUTING["Required afd_balanced routing strategy"]
    ROUTING --> DBO["Best-effort DBO yield op"]
    DBO --> NPU{"Ascend?"}
    NPU -- Yes --> FACTORY["Required Ascend config factory"]
    NPU -- No --> MODEL["Required ModelRegistry mappings"]
    FACTORY --> MODEL
    MODEL --> COMPLETE
    PLATFORM -->|Failure| ERROR["Propagate error, leave _registered false"]
    FACTORY -->|Failure| ERROR
    ROUTING -->|Failure| ERROR
    MODEL -->|Failure| ERROR
```

Patch details and the risks of best-effort application are owned by
[compatibility and patches](compatibility_and_patches.md). Model mappings are
owned by [model integration](model_integration.md).

## Configuration channel

The canonical input is `VllmConfig.additional_config["afd"]`. Namespace
presence is the activation signal: `parse_optional_afd_config()` returns
`None` when it is absent, while role runtimes call `parse_afd_config()` and
raise if the required namespace is missing. Unknown top-level AFD keys are rejected and connector-specific values
must be placed under `connector_extra_config`.

On A3, the AFD NPU config preflight runs before upstream engine configuration
and child config validation. It lets Ascend import its kernels, then puts the
active vLLM-Ascend vendor and AFD first. The private `_AFD_A3_VENDOR` marker
identifies this installation to spawned children. During plugin discovery, a
child with a matching marker restores that order before vLLM registers platform
kernels and resolves the worker class. A native launch without the marker keeps
its inherited priority.

Public fields, defaults and aliases are defined in the
[configuration reference](../../configuration.md). Parsing normalizes
boolean-like strings and integer-like values; invalid types fail.

Role rank is runtime state derived from the global DP rank and local PCP/TP
coordinates. It is resolved once by the connector factory and is not an
`AFDConfig` field.

Connector construction parses `connector_extra_config` through the selected
connector class. P2P accepts only an empty mapping; the other connectors
define closed, typed schemas and reject unknown fields. The detailed schemas
belong to [connector contracts](connector_contracts.md) and the operational
connector guides.

`AFDConfig.compute_hash()` includes connector, async mode, role, both role
counts, and connector-specific configuration. It is used by graph-affecting
configuration paths, not as a complete serialization or public identity.

## Validation and worker selection

Common configuration validation is CPU-safe and checks role, optional expected
role, supported connector name, async/connector pairing, P2P topology,
endpoint and positive role counts. Actual role-rank resolution is a separate
runtime boundary. The factory uses the selected connector's schema; NPU
feature validation follows deployment admission.
When `worker_cls="auto"`, config normalization selects the AFD worker from the
active platform and configured role after upstream platform normalization.
Role mismatches, unsupported platforms, non-standard Ascend workers, and
incorrect explicit worker paths fail before device execution. CAM async and
CAM async Mega always use the NPU worker family.

CUDA and Ascend require ModelRunnerV2. Role workers apply an additional
CPU-safe deployment validator before
communication resources are created. Both roles require PP and DCP size 1,
role ranks equal to DP x TP x PCP, static EP, and a registered AFD model.
PCP greater than 1 is supported only on text-only DeepSeek V4.1 Async Mega
Attention. Elastic EP and EPLB are rejected. CUDA V2 accepts `P2pNcclAFDConnector` and
`DeepEPM2NAFDConnector`, with connector-specific gate and topology rules. When
DBO or ubatching is enabled, it requires exactly two microbatches.
See the [runtime matrix](../../support.md#tested-runtime-matrix) for
tested configurations and known DeepSeek-V2-Lite DBO shutdown failures.
Ascend V2 accepts synchronous `CAMP2pAFDConnector`, `CAMAsyncAFDConnector`,
or experimental Ascend A5 `CAMAsyncMegaAFDConnector`.
Async CAM and Async Mega require `async_dp=true` and Attention-side gating;
the supported sync Attention-side gate has additional feature restrictions.
Async Mega is eager-only on both roles and admits Attention-only native DBO;
see the [CAM async Mega guide](../../npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md).
Both platforms require the `dispatch-combine-overlap` schedule when DBO
or explicit ubatching is enabled. The AFD handoff occurs between send and
receive. Ascend native DBO requires exactly two microbatches and no speculative decoding. CAMP2P DBO
requires Attention DP > 1 and supports eager/graph execution; plain MLA graph
DBO requires `FULL_DECODE_ONLY`. Async CAM supports eager Attention DBO at DP1
or DP > 1, including when FFN uses FULL. Its DSV4 Attention graph path has
separate graph and DBO restrictions. FFN remains outside Attention's native
DBO thread schedule.
Sequence parallelism follows model policy; synchronous DeepSeek-V2/V3 SP is
rejected, while Async CAM and Async Mega permit Attention-local model SP.
Graph-mode details belong to [execution platforms](execution_platforms.md).

The following internal paths remain loadable for compatibility with existing
commands:

| Platform | Attention | FFN | Related runtime path |
| --- | --- | --- | --- |
| CUDA | `afd_plugin.v1.worker.AFDAttentionWorker` | `afd_plugin.v1.worker.AFDFFNWorker` | `AFDAttentionModelRunnerV2` and connector-driven `GPUFFNModelRunner` are lazy exports; no GPU V1 fallback exists |
| NPU | `afd_plugin.v1.worker.npu.AFDNPUAttentionWorker` | `afd_plugin.v1.worker.npu.AFDNPUFFNWorker` | Native `AFDNPUAttentionModelRunnerV2`; independent `AFDNPUFFNModelRunner` (sync), `AsyncNPUFFNModelRunner`, or `MegaNPUFFNModelRunner` selected by connector; no MRV1 fallback |

New commands should omit `--worker-cls`. These paths may change with the pinned
runtime integration and are not stable third-party extension interfaces.

### Validation ownership

Validation follows configuration construction, Worker/device initialization,
model loading, peer negotiation, execution and shutdown. Each Worker admits its
effective child configuration after the required normalization and before native
device initialization. ModelRunner constructors and the NPU FFN selection
factory consume that admission; they do not repeat the deployment checklist.
Standalone runtime harnesses explicitly perform the same applicable admission.

`validation.py` owns common MRV2, PP/CP, role DP x TP x PCP, static EP, execution mode
and DBO constraints. NPU Attention normalizes Async CAM DBO; both NPU Workers
apply the all2all backend correction before common admission and the rules in
`compat/npu/feature_validation.py`. That module keeps DSV4/DSpark restrictions,
connector extras, Attention replica width, expert divisibility and Push/Pull
envelopes. After checking DSpark, Async CAM identifies model-based draft
configurations by their native `DraftModelSpeculatorConfig` base so the
draft rejection does not exclude model-free n-gram speculation. DBO's
threshold guard stays at the mutation point. A model alias or
DBO normalization does not justify running the entire checklist again when
the inputs to those rules remain unchanged.

`cam_receive_capacity()` applies native float32 rounding and requires at least
one row. Raw connector parsing retains unknown-key/type checks and Mega's
quantization implication. The connector factory also validates explicitly
supplied `AFDConfig` values; directly constructing a dataclass does not validate
it. These input contracts remain separate from runtime admission.

Async CAM checks its operator package on both roles and the FFN's A3
device family before calling `NPUWorker.init_device()`. Native device
initialization selects the worker device before FLA registration.
Loaded-tensor validation belongs to compute construction; signature formatting
consumes that same admitted table. Startup compares remote plans/signatures
and layer tables, then checks the additional FULL-only uint16 source-row bound.
It retains error publication and phase barriers. Current payload/FIFO/Pull
status, graph completion and resource-release conditions stay at their use sites.

#### Adding or moving a check

Place each rule at the earliest owner with the facts and failure handling it
needs. Reuse an existing admission check instead of repeating it in a Runner,
factory or Connector only when all of the following hold:

1. Every relevant entry path passes the earlier check in the same process,
   including standalone services and test harnesses that bypass a Worker.
2. The earlier condition covers the same role, backend, connector and mode.
3. The checked configuration, environment and loaded objects cannot change
   between the two boundaries in that lifecycle. Parent and child config
   reconstruction and model reloads are separate boundaries; a previous
   success does not establish validity after a mutation.
4. The earlier failure preserves the required publication and resource
   ownership semantics. Local admission cannot replace a peer handshake,
   per-transaction status check, device-completion fence or release guard.

If any condition is not established, retain the boundary-specific check or
update the entry path and its coverage. For example, a Worker checks the
deployment before device initialization, but cannot validate weights before
they are loaded or prove that another rank announced a compatible plan.
Review affected callers and exercise the admitted and rejected cases at the
owning boundary; include direct-entry, mutation and failure-publication cases
when they are relevant. Avoid adding a cache, flag or wrapper solely to avoid
repeating a checklist.

## Environment boundary

`afd_plugin.envs` exports a boolean helper for `AFD_FORCE_BALANCED_TOPK_IDS`.
Profiling and connector diagnostics are read
by their owning modules. Environment switches do not replace `additional_config["afd"]` as the
activation or topology channel. See the
[runtime matrix](../../support.md#tested-runtime-matrix) for hardware
validation scope.

`AFD_FORCE_SPAWN_MULTIPROCESSING=1` is an opt-in package-import adaptation for
the affected A3 Python 3.12 environment. It sets the default multiprocessing
method to `spawn` and redirects explicit `forkserver` contexts as well, so
spawned model workers apply the workaround before Ascend TE Fusion startup.
Without this switch, package import leaves multiprocessing selection alone.

vLLM runs MRV2 directly. Leave `VLLM_USE_V2_MODEL_RUNNER` unset. Upstream
accepts the redundant value `1` and rejects other values. AFD validates
the deployment without reading the removed configuration selector.

## Failure and ownership rules

- Common configuration and Worker deployment admission errors are
  caller-visible before device initialization. Connector-specific construction,
  loaded data, peer and runtime-state errors remain visible at their respective
  boundaries.
- Optional backend discovery must not make CPU-safe imports fail.
- The plugin entry point owns registration state, but does not own connector,
  worker, process-group, or graph lifetime.
- Worker class resolution imports device modules only when the executor
  resolves the normalized class path.
- Model registration is the required end of vLLM registration; compatibility
  bootstrap is currently best effort and therefore must be verified by the
  affected runtime tests.

## Invariants

The following invariants are normative:

- `ENTRY-INV-001`: Top-level package, configuration, and validation imports
  MUST remain safe without vLLM or a device backend installed.
- `CFG-INV-001`: `additional_config["afd"]` MUST remain the canonical
  configuration channel; aliases MUST be accepted as compatibility inputs only
  and MUST NOT be combined with their canonical keys.
- `ENTRY-INV-002`: Registration MUST be idempotent within one process, and
  model registration MUST NOT be reported complete after a required
  registration error.
- `CFG-INV-002`: Invalid role, topology, connector, endpoint, or worker-class
  wiring MUST fail before communication resources are initialized.

## Upstream relationship and validation requirements

Changes must preserve the supported vLLM entry-point contract and run the
package, configuration, environment, and class-path tests listed in the
metadata. Changes to a public launch path require a migration note and both
resolution and runtime tests. Device claims require existing GPU or NPU E2E
evidence.

## Limitations and open issues

RFC [#89](https://github.com/vllm-project/afd-plugin/issues/89) established the
current namespace-presence activation rule and connector-owned typed extra
configuration. The hard-coded connector allow-list, factory extension surface,
and optional registration failures are still not declared public extension
contracts; see [#129](https://github.com/vllm-project/afd-plugin/issues/129).

The factory name allow-list and best-effort patch policy remain explicitly
**draft** even though their current behavior is test-backed. Making this
document normative does not make them public extension contracts.

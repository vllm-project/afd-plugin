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
  - "afd_plugin/entrypoints/**/*.py"
  - "afd_plugin/validation.py"
  - "afd_plugin/py.typed"
  - "afd_plugin/v1/__init__.py"
  - "afd_plugin/v1/fault_tolerance/**/*.py"
  - "afd_plugin/v1/worker/__init__.py"
  - "afd_plugin/v1/worker/npu/__init__.py"
  - "pyproject.toml"
related_code_paths:
  - "afd_plugin/compat/**"
  - "afd_plugin/v1/worker/**"
depends_on: []
validation_paths:
  - "tests/unit/config/**"
  - "tests/unit/entrypoints/serve/fault_tolerance/**"
  - "tests/unit/package/test_package.py"
  - "tests/unit/test_envs.py"
  - "tests/unit/test_sync_attention_gate_validation.py"
  - "tests/unit/v1/fault_tolerance/**"
  - "tests/unit/v1/worker/test_model_runner_v2.py"
  - "tests/unit/v1/worker/test_runtime_classpaths.py"
upstream_refs:
  - "GPU: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM vllm.general_plugins entry-point group"
  - "vLLM vllm.endpoint_plugins entry-point group"
  - "vLLM vllm.config.VllmConfig"
verified_platform_refs:
  - "CPU-only import and configuration tests in tests/unit"
  - "CUDA and Ascend E2E launch paths in tests/e2e"
related_issues:
  - "#89"
  - "#129"
last_reviewed: 2026-12-15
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
| Recovery HTTP routes | [`api_router.py`](../../../afd_plugin/entrypoints/serve/fault_tolerance/api_router.py) | [`test_api_router.py`](../../../tests/unit/entrypoints/serve/fault_tolerance/test_api_router.py) |
| Topology and local EngineCore commands | [`manager.py`](../../../afd_plugin/v1/fault_tolerance/manager.py), [`topology.py`](../../../afd_plugin/v1/fault_tolerance/topology.py) | [`test_manager.py`](../../../tests/unit/v1/fault_tolerance/test_manager.py) |
| Engine recovery control | [EngineCore sentinel](../../../afd_plugin/v1/fault_tolerance/engine_core_sentinel.py) | [EngineCore tests](../../../tests/unit/v1/fault_tolerance/test_engine_core_sentinel.py) |
| Worker cancellation and Attention output ordering | [Worker control channel](../../../afd_plugin/v1/fault_tolerance/worker_control_channel.py), [Attention output queue](../../../afd_plugin/v1/fault_tolerance/attention_output_queue.py) | [Channel tests](../../../tests/unit/v1/fault_tolerance/test_worker_control_channel.py), [output tests](../../../tests/unit/v1/fault_tolerance/test_attention_output_queue.py) |
| Runtime wiring validation | [`afd_plugin/validation.py`](../../../afd_plugin/validation.py) | [`test_validation.py`](../../../tests/unit/config/test_validation.py), [`test_runtime_classpaths.py`](../../../tests/unit/v1/worker/test_runtime_classpaths.py) |
| Environment switches | [`afd_plugin/envs.py`](../../../afd_plugin/envs.py) | [`test_envs.py`](../../../tests/unit/test_envs.py) |
| Lazy runtime exports | [`afd_plugin/v1/worker/__init__.py`](../../../afd_plugin/v1/worker/__init__.py), [`afd_plugin/v1/worker/npu/__init__.py`](../../../afd_plugin/v1/worker/npu/__init__.py) | [`test_runtime_classpaths.py`](../../../tests/unit/v1/worker/test_runtime_classpaths.py) |

## Import and packaging boundary

The general vLLM entry point is `afd = "afd_plugin:register_afd"` in the
`vllm.general_plugins` group. The package has no mandatory runtime dependency;
the `vllm` extra pins the supported vLLM release, and the supported Python
range is declared in `pyproject.toml`.

Importing `afd_plugin`, `afd_plugin.config`, or `afd_plugin.validation` is
CPU-safe. The package root uses standard-library/package metadata helpers and
AFD configuration without importing a device runtime. CUDA, Ascend, vLLM
worker, and model modules are loaded lazily through `__getattr__`, connector
factory loaders, or `register_afd()`. This separation supports package and
configuration inspection on development hosts without vLLM or a device
backend.

## Recovery endpoint lifecycle

The opt-in `afd_recovery` plugin attaches `AFDTopologyEndpoints` to the
existing vLLM HTTP server. [Recovery configuration](../../configuration.md#fixed-slot-recovery)
defines deployment, requests, idempotency, conflicts and access controls.
Motor owns group assignments, process exit checks, routing and retries.

One `AFDTopologyManager` per API event loop serializes local changes and
retains targets, results and Store addresses for the frontend lifetime.
It separates admission from change status: deferred cancellation keeps the
old service open until candidate consensus. Only unanimous pre-group plan
rejection preserves the prior admission state and permits a fresh attempt.
An already fenced retry reuses the completed fence without advancing the
generation. Ambiguous failures and expiry close admission, even if a pending
RPC cannot be cancelled. During online preparation the EngineCore may never
receive RECOVER. On terminal failure the Attention frontend therefore fences
late registrations and uses its local OutputProcessor to abort outstanding
requests, including parallel samples. This runs on the API event loop without
waiting for another RPC. Late engine outputs find no live collector. This
does not prove device drain or permit old CAM resources to be released.

Once an online candidate reaches the EngineCore, the original deadline also
limits old execution. If RECOVER never arrives, the next Attention step
boundary rejects new requests and aborts outstanding scheduler work. Native
steps still consume finished IDs and queued outputs so shutdown can reach
idle. A successful local candidate is not group consensus; only a clean
plan rejection leaves the old scheduler open past that deadline.

All phases share one monotonic deadline.
Each replacement Worker writes an exclusive [local record](../../../afd_plugin/v1/fault_tolerance/replacement.py)
before CAM rendezvous, keyed by change UUID, role, slot and rank. The existing
plan exchange precedes reading the minimum across local DP and TP Workers.
After engine startup the frontend consumes the same records before probing.
Missing, duplicate or invalid records reject startup. No remote clock is read.

### Engine recovery control

With `afd_recovery` enabled, both spawned engine entry points load the
general plugins before constructing EngineCore. A constructor patch loaded
inside the native constructor would miss that first instance.

The [EngineCore adapter](compatibility_and_patches.md#monkey-patch-inventory)
binds the local uni or mp executor after model initialization and before
the socket threads start. An opted-in NPU worker binds its
[recovery state](execution_platforms.md#npu-worker-recovery) during the setup
RPC and rejects connectors lacking cancellation support. A failed Worker
binding stops startup.

The frontend probes every local engine before sending any reserved fault
tolerance instruction. Only cold startup gets a fresh probe budget.
Replacements verify their startup session without rebuilding. Native vLLM
fault tolerance stays off. The startup probe and each successful rebuild
return the negotiated online capability with the EngineCore rank. Workers
must agree within each engine, and the manager checks the ordered local
ranks and capability before resume. After resume, survivors use the new
value for the next change, just like replacements.

The ordinary `afd_prepare_candidate` utility sends the plan over the existing
control pipes for both uni and mp. Each worker starts a background task and
immediately resumes listening for cancellation. Only its terminal result
crosses the pipe. A single reader matches replies by type, command and PID;
all local workers have to agree on one epoch (zero for pre-group rejection).
The engine returns its local Future through native deferred utility handling.
Candidate commands do not consume the cancellation generation. While awaiting
RECOVER for an online candidate, the existing Worker control thread waits on
the same pipe with the remaining budget. It can interrupt old CAM waits on
expiry even if candidate rendezvous and the model step are both blocked.
When cancellation is due, the frontend broadcasts a
`recover_afd` instruction with the change ID,
local generation and original deadline. On Attention, `AFDAttentionInputQueue`
tracks new requests and client cancellations in `AFDAttentionOutputQueue`.
The input thread closes the output queue to new inference results under
the same lock that orders inference batches. It appends native ABORT outputs
for unfinished requests after any queued results. The same socket thread can
reject an ADD during preprocessing, before it reaches the input queue. Its
request-scoped ERROR is the only terminal for that request and still passes
through with the original error details. Until resume, the queue remembers
which IDs already received a terminal and drops late engine-loop results,
including errors. Control messages continue to flow. The FFN daemon retains
its ordinary queues.

Each `EngineCoreProc` stores its `AFDEngineCoreSentinel` in `ft_sentinel`.
The sentinel owns one duplex pipe per local Worker. One setup RPC transfers
the endpoint directly for uni, or broadcasts a tuple of serialized one-use
descriptors for mp. Each Worker opens only its executor rank's descriptor.
The sentinel checks the ordered PID list against the executor at startup
and closes all pipes before executor shutdown.

For ordered Attention (multi-TP, graphs, DBO, SP, async scheduling or DSpark)
the sentinel stops new steps at the native step entry,
never between forward and sampling. The channel sends the same command to
all Workers before waiting on any of them. It matches the entire command
and PID on each pipe, reports ACCEPTED after all old CAM submissions are
fenced, and completes the utility after every Worker reports CANCEL_ISSUED.
Other Attention Workers and all FFN Workers complete preparation on their
control threads and report PREPARED.
Neither path waits on the blocked inference RPC to deliver cancellation.

The engine loop pauses the scheduler after the admitted step and drains
queued outputs oldest first under the original deadline. MP polls the
native FIFO; UniProc can discard lazy copies after cancellation. A missing
sample exposes its execute error and leaves the batch fenced. For ordered
execution, the barrier broadcasts `finish_afd_execution` behind all admitted
execute/sample RPCs, including on non-output ranks. All Workers synchronize
their devices before rebuild consumes the fence. Executor replies must
identify the local DP rank for TP1 or the ordered TP ranks otherwise.
Partial retirement is never retried.

## Registration lifecycle

`register_afd()` is process-local and guarded by `_registered`. Its current
order and failure behavior are:

| Step | Behavior | Failure policy |
| --- | --- | --- |
| 1 | Return if registration already completed. | No-op. |
| 2 | Detect vLLM without importing it. If absent, mark registration complete. | CPU-only use remains available. |
| 3 | Check the installed vLLM version with `strict=False`. | Warning/check failures are logged at debug level and registration continues. |
| 4 | Import the four core compatibility patch modules. | Best effort. They share one `try` block, so an early import failure can leave a partial patch set and skip later imports. |
| 5 | Register the plugin-owned `afd_balanced` routing-simulator strategy. | Required when vLLM is installed. An error propagates and `_registered` remains false. |
| 6 | Register the DBO yield custom op. | Best effort; failure is logged at debug level. |
| 7 | Register the AFD model architecture mappings with vLLM `ModelRegistry`. | Required when vLLM is installed. An error propagates and `_registered` remains false. |
| 8 | Mark registration complete. | Later calls are no-ops. Ascend compatibility remains deferred to NPU configuration/worker startup. |

```mermaid
flowchart TD
    CALL["register_afd()"] --> DONE{"Already registered?"}
    DONE -- Yes --> RETURN["Return"]
    DONE -- No --> FOUND{"vLLM discoverable?"}
    FOUND -- No --> CPU["Mark complete; keep CPU-only use available"]
    FOUND -- Yes --> VERSION["Non-strict version check"]
    VERSION --> CORE["Best-effort core compatibility patches"]
    CORE --> ROUTING["Required afd_balanced routing strategy"]
    ROUTING --> DBO["Best-effort DBO yield op"]
    DBO --> MODEL["Required ModelRegistry mappings"]
    MODEL -->|Success| COMPLETE["Mark registration complete"]
    MODEL -->|Failure| ERROR["Propagate error; leave _registered false"]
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

Public fields, defaults and aliases are defined in the
[configuration reference](../../configuration.md). Parsing normalizes
boolean-like strings and integer-like values; invalid types fail.

Role rank is runtime state derived from native DP and local PCP/TP
coordinates. The resolver applies either the CAM V2 placement or a compact
CAM service offset, never both. The resolved rank is not an `AFDConfig` field.

Connector construction parses `connector_extra_config` through the selected
connector class. P2P accepts only an empty mapping; the other connectors
define closed, typed schemas and reject unknown fields. The detailed schemas
belong to [connector contracts](connector_contracts.md) and the operational
connector guides.

`AFDConfig.compute_hash()` includes connector and compute selection, async mode,
role, both role counts, gate placement, an explicit role offset when present,
and connector-specific configuration. It is used by graph-affecting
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
communication resources are created. Both roles require static EP and a
registered AFD model; elastic EP and EPLB are rejected. The default layout
uses PP=PCP=DCP=1 and role counts equal to DP × TP. Compact A3 service
offsets instead validate a complete local DP group within its global role
interval. [CAM V2 placement](../../../afd_plugin/distributed/cam_v2_pd.py)
validates each role separately, including the V4.1 PA-only PCP exception.
CUDA V2 accepts `P2pNcclAFDConnector` and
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
Ascend native DBO uses two microbatches. V4.1 has
[model-specific admission](../../../afd_plugin/compat/patches/npu/v41_dbo.py);
other models exclude speculative decoding with DBO. CAMP2P DBO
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

`validation.py` owns common MRV2, PP/CP, role DP x TP, static EP, execution mode
and DBO constraints. NPU Attention normalizes Async CAM DBO; both NPU Workers
apply the all2all backend correction before common admission and the rules in
`compat/npu/feature_validation.py`. That module keeps DSV4/DSpark restrictions,
connector extras, Attention TP matching, expert divisibility and Push/Pull
envelopes. DBO's threshold guard stays at the mutation point. A model alias or
DBO normalization does not justify running the entire checklist again when
the inputs to those rules remain unchanged.

`cam_receive_capacity()` applies native float32 rounding and requires at least
one row. Raw connector parsing retains unknown-key/type checks and Mega's
quantization implication. The connector factory also validates explicitly
supplied `AFDConfig` values; directly constructing a dataclass does not validate
it. These input contracts remain separate from runtime admission.

Device capability is checked after device selection and before weights.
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

`VLLM_USE_V2_MODEL_RUNNER` belongs to the upstream runtime. CUDA and Ascend
launches require `1` on both roles; neither backend retains V1 selection. The
switch does not activate AFD or relax AFD validation.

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

- `ENTRY-INV-001`: top-level package, configuration, and validation imports are
  safe without vLLM or a device backend installed.
- `CFG-INV-001`: `additional_config["afd"]` is the canonical configuration
  channel; aliases are compatibility inputs only.
- `ENTRY-INV-002`: registration is idempotent within one process and model
  registration is not reported complete after a required registration error.
- `CFG-INV-002`: invalid role, topology, connector, endpoint, or worker-class
  wiring fails before communication resources are initialized.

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

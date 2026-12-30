---
title: E2E testing
kind: module
status: normative
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@ronenkat"
  - "@yujuancao07"
primary_code_paths:
  - "tests/e2e/case.py"
  - "tests/e2e/presets.py"
  - "tests/e2e/deployment.py"
  - "tests/e2e/checks/**"
  - "tests/e2e/runner.py"
  - "tests/e2e/cancellation.py"
  - "tests/e2e/multi_pod/**"
  - "tests/e2e/process_utils.py"
  - "tests/e2e/environment.py"
  - "tests/e2e/accuracy/**"
  - "tests/e2e/models/**"
related_code_paths:
  - "tests/e2e/README.md"
  - ".agents/skills/run-e2e/SKILL.md"
  - ".agents/skills/deploy-dsv4-flash-async/**"
depends_on:
  - "plugin_boundary.md"
  - "attention_runtime.md"
  - "ffn_runtime.md"
  - "connector_contracts.md"
  - "model_integration.md"
  - "execution_platforms.md"
  - "compatibility_and_patches.md"
validation_paths:
  - "tests/e2e/models/deepseek_v4_flash/test_mega_npu.py"
  - "tests/e2e/models/deepseek_v4_flash/mega_cases.py"
  - "tests/e2e/test_runner.py"
  - "tests/e2e/test_deploy_dsv4_flash_async_skill.py"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite_multi_pod.py"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_dspark_npu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_dspark_core_checker.py"
  - "tests/e2e/models/deepseek_v4_flash/test_dspark_graph_checker.py"
  - "tests/e2e/models/deepseek_v4_flash/test_deepseek_v4_flash_multi_pod.py"
  - "tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py"
  - "tests/e2e/models/glm_5_4/config.py"
  - "tests/e2e/models/glm_5_4/test_sync_camp2p_multi_pod.py"
  - "tests/e2e/test_glm54_sync_config.py"
  - "tests/e2e/models/deepseek_v41_flash/test_sync_camp2p_npu.py"
  - "tests/e2e/models/deepseek_v41_flash/test_gpu.py"
  - "tests/e2e/models/deepseek_v41_flash/gpu_config.py"
  - "tests/e2e/models/deepseek_v4_flash/test_gpu.py"
  - "tests/e2e/models/deepseek_v4_flash/gpu_config.py"
  - "tests/e2e/environment.py"
  - "tests/e2e/models/deepseek_v4_flash/config.py"
  - "tests/e2e/models/deepseek_v4_flash/completions.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py"
  - "tests/e2e/models/qwen3_6/test_qwen3_6.py"
  - "tests/e2e/models/gemma4/test_gemma4.py"
upstream_refs:
  - "vLLM 0.36.0 CUDA serving, MRV2 execution and shutdown interfaces"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "lm-evaluation-harness GSM8K task and local-completions API"
  - "pytest parameterized test IDs"
verified_platform_refs:
  - "CUDA DeepSeek-V2-Lite"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
  - "CUDA Qwen3 MoE"
  - "CUDA Qwen3.6 MoE"
related_issues: []
last_reviewed: 2026-12-28
---

# E2E testing

## Scope

An E2E case starts real vLLM services, runs a real workload, validates the
result, and cleans up every process it started.

This contract is independent of GitHub Actions and Buildkite. CI selects pytest
node IDs and supplies hardware paths; it does not redefine a case. Unit tests,
operator tests, benchmarks, and performance tests are outside this scope.

## Structure

Single-deployment pytest entries use model-local `cases.py` builders for all
101 definitions across 81 CUDA and 20 NPU cases. The 21 existing CI
selections stay unchanged. Collection reads IDs only. Builders
resolve checkpoint-dependent profile settings inside the runner subprocess;
the common `case_main` receives each model builder explicitly.

`case.py` defines the common types; `presets.py` provides reusable synchronous
eager/decode-graph deployment construction across models and backends. V2 on
GPU/NPU, Qwen3 MoE and Qwen3.6 compose these presets with model-owned DP/TP
layouts, connector, capture size and DBO settings. V2 retains its explicit
comparison sequence-budget override. Presets select neither model IDs nor
scenarios and own no workload, threshold, evidence or cleanup requirements.
DSV4's specialized deployment configuration remains model-local. Shared
configuration does not generate a common scenario matrix across all models.
The DSV4.1 manual watch uses the same Case path for the 4A4F synchronous
CAMP2P deployment: three rounds of four chat requests exercise repeated
generation, with Engram only on Attention. It is a liveness/plumbing and
lifecycle gate, not an accuracy or graph-replay qualification, and CI does not
select it.

`deployment.py` owns topology/resource binding, commands, connector launch
order, readiness, pre/post-evaluation liveness and cleanup. `runner.run_case`
executes declared phases through the serializable Task interface and writes
`run.json` after cleanup; `run.json.ffn_service` records each FFN service rank's
experts kernel and wire format. GSM8K is shared; DSV4's concurrent answer/plumbing
semantics remain model-local. Its two concurrent rounds and GSM8K are phases,
including their existing sample, repetition and concurrency requirements.

`checks/mrv2.py` prepares one worker probe and validates graph, DBO and Hash
inputs. The runner drives one reset/start/end per phase; checks consume a
shared immutable snapshot. Hash freshness compares declared windows. Every
required rank must report even in observation-only windows. Cases without
execution checks do not install the probe.

The shared capabilities needed by existing DSV4 profiles are explicit:
per-role arguments/additional configuration and native DBO, connector extra
configuration, a pinned Attention rendezvous address, exact compilation
configuration, and `cleanup_profile`. Sync connectors start FFN then Attention;
Async CAM and Async Mega start Attention then FFN. Only the legacy Async CAM
profile keeps its scoped FFN process-ownership cleanup exception. The A5
Mega pytest profiles require graceful shutdown.
`Deployment.ffn_service` replaces the FFN role's `vllm serve` with the
standalone FFN service, one `torchrun` node per host or pod holding FFN ranks.
On one host, readiness adds every rank's `/ready`; multi-pod relies on the
Attention leader's `/health`, as for `vllm serve`. A passing case ends with
`/stop` on every rank, then Attention, and requires a clean launcher exit and
released resources per rank.
Its torchrun workers sit outside the launcher's process group, so cleanup also
sweeps FFN processes by run environment.
`Deployment.dbo` supplies a default, and an explicit `Role.dbo` overrides it.
`Role.dbo=None` inherits the default; `DboConfig()` keeps native thresholds.
`Deployment.dbo_for_role()` resolves this rule for commands, probe validation
and role logging. A DBO check requires it on every named role, so Attention-only
native DBO does not imply FFN DBO.
NPU Async CAM and the A5 Mega pytest cases declare 60-second worker,
90-second service and 120-second runner
shutdown budgets. The worker budget is an environment default, independent of
the service CLI timeout. Existing worker environment overrides are retained and
recorded in the effective configuration. Other profiles keep their declared
shutdown budgets and do not gain this worker default.

The 16 GPU multi-pod entries use model-local distributed Cases.
`multi_pod` derives local RoleSlots and coordinates addresses, launch barriers,
verdict and departure; `deployment.py` builds commands and owns local processes.
The original distributed workload, liveness and cleanup checks are retained;
no cross-pod MRV2/Hash evidence is added. Unsupported execution checks fail
before launch rather than being silently dropped. Every pod records the actual
evaluator configuration/results, its local outcome and cleanup. Qualification
requires every pod's acceptance entry to pass. With the standalone FFN service,
each pod holding FFN ranks runs one `torchrun` node, and every pod stops its
service ranks before any pod stops Attention, as on one host.

The original two NPU multi-pod entries, the GLM-5.4 two-node entry and older
dedicated FFN/DSpark callers retain their legacy path. Remaining legacy CLI
scenario configuration is NPU-only;
GPU-specific tables and evaluation/Hash branches have been removed. Three opt-in
DSpark core Cases add same-topology eager, graph and PD+graph comparisons. Their
model-owned orchestration runs each reference and target as a separate
deployment through the shared executor;
PD additionally uses native prefill and the existing proxy. Their workload
keeps four cancellable concurrent requests and records per-rank request-time
evidence. Ordinary graph execution and the separate instrumented per-layer
comparison are distinct deployments. Each attempt has its own artifact
directory, so earlier rank evidence cannot qualify a later attempt.

An optional eager reference is reused only when its recorded identity matches
the current source, runtime and deployment inputs. Its actual A/F worker
interpreter and package identities must also match the graph deployment;
ordinary graph checks require FULL mode and request-window replay on every FFN
rank. Implementation/collection does not establish device qualification: report
host, same-host distributed and cross-node/device execution separately.

On migrated Case paths (single-deployment entries, DSpark core Cases and 16 GPU
multi-pod entries), an existing-capability combination changes model
declarations and IDs only.
Changing Case fields, task/check behavior or deployment protocols is a shared
capability extension. A new connector must define launch order in deployment;
Cases do not override that order independently. Configuration conflicts in
deployment-owned flags fail before service startup.
Changing a preset affects its existing consumers and requires configuration
and command comparison plus affected integration checks. A new combination
using existing presets must leave the presets unchanged.
Retained NPU multi-pod and dedicated executors are outside this extension
contract until migrated. Case execution uses deployment-owned cleanup;
retained legacy execution uses its existing cleanup, never both for one run.

Each Case run records canonical and effective settings, documented overrides,
resource bindings, role commands, phase results, evidence and cleanup outcome.
Configuration eligibility and execution success are independent. Weakened
sample counts or accuracy thresholds produce a debug run and cannot qualify a
fixed scenario. Permitted larger workloads preserve the model's existing
threshold rule. The model-module CLI can execute debug runs; the stable pytest
acceptance node additionally requires `acceptance_passed=true`.

The GSM8K schema records the existing small-workload threshold separately:
V2 comparison debug runs still floor at 24 samples and use the declared smoke
threshold, while their canonical acceptance remains 128 samples at 0.27.
The host CLI integration covers this policy and rejects its qualification;
this field preserves an existing override rule rather than adding coverage.

For migrated entries, the operator keeps CPU harness integration results,
actual device results, skipped and unexecuted entries separate. `--describe`,
collection and command comparisons do not establish device acceptance. A
retained old entry exits only after its workload, evidence, cleanup and active
callers have a validated replacement.

```text
tests/e2e/
├── models/<model>/test_*.py  # Stable pytest entries; launch a child
├── models/<model>/cases.py  # Model-local declarations for migrated entries
├── case.py                  # Immutable scenario and deployment types
├── presets.py               # Shared execution configuration; no scenario selection
├── runner.py                # Case phase execution; remaining legacy entries
├── deployment.py            # Case commands, service startup and cleanup
├── checks/mrv2.py           # Host probe preparation and phase windows
├── checks/speculative.py    # Per-engine drafted and accepted token counters
├── mrv2_evidence.py         # Worker-side probe
├── ffn_service_evidence.py  # Same probe for the standalone FFN service
├── accuracy/<task>.py       # Shared workload and result validation
├── environment.py          # Resource bindings and CLI environment
├── multi_pod/              # Peer coordination and placement; NPU legacy entry
└── process_utils.py        # Process-group termination and reaping
```

New model files do not copy service startup, lm-eval, signal handling, or
cleanup. Production code does not depend on the E2E harness.

## Normative invariants

- `E2E-INV-001` — A case **MUST** have a stable lower-kebab-case ID and cover
  behavior not already covered by an existing case.
- `E2E-INV-002` — A PR case **MUST NOT** use more than four unique devices.
  AFD gate topology **MUST** match the selected suite: DeepSeek-V2-Lite
  defaults use 2A2F; Qwen3 MoE and Qwen3.6 MoE use 2A1F; Gemma 4 MoE, DeepEP
  M2N only, uses 2A2F. Weekly CI also
  selects the existing DeepSeek-V2-Lite 2A1F Graph + DBO case and the Qwen3
  MoE DeepEP M2N 2A2F Graph + DBO case, with the FFN role on `vllm serve` and
  on the standalone FFN service.
- `E2E-INV-003` — Cases sharing devices or ports **MUST** run sequentially,
  remain order-independent, and release owned process groups before the next
  case.
- `E2E-INV-004` — Gate cases **MUST** fail on missing setup, service failure,
  incomplete results, failed validation, or failed cleanup. They **MUST NOT**
  use `skip`, `xfail`, or success-on-empty behavior.
- `E2E-INV-005` — The harness **MUST** check service liveness before and after
  evaluation. Accuracy cases **MUST** also check evaluator exit status, sample
  count, `NaN`, and accuracy.
- `E2E-INV-006` — Child processes **MUST** use owned process groups.
  Cancellation **MUST** send `SIGTERM`, use a bounded grace period, then reap
  every leader. A harness `SIGKILL` escalation **MUST** fail the case.
- `E2E-INV-007` — CI **MUST NOT** lower the sample count, accuracy threshold,
  or required case set. It **MUST** select cases by pytest node ID.
- `E2E-INV-008` — A shared case **MUST** pass without skips on every platform
  where CI selects it. New harness behavior **MUST** have affected integration
  and real hardware evidence.

## Required coverage

| Case | Runtime | Devices | Purpose |
| --- | --- | ---: | --- |
| `afd-eager-2a2f` | Ascend NPU AFD eager, 2A2F | 4 | NPU lifecycle and eager smoke test. |
| `afd-graph-2a2f` | Ascend NPU AFD graph, 2A2F | 4 | NPU graph path. |
| `afd-graph-dbo-2a2f` | Ascend NPU AFD graph + DBO, 2A2F | 4 | NPU graph path with DBO. |
| `baseline-graph` | Native vLLM graph, DP4/TP1/EP4 | 4 | Non-AFD control. |
| `afd-v2-eager-dp2` | CUDA ModelRunnerV2 eager, Attention DP2 + FFN DP2 | 4 | V2 data-parallel lifecycle and accuracy. |
| `afd-v2-graph-dp2` | CUDA ModelRunnerV2 graph, Attention DP2 + FFN DP2 | 4 | V2 data-parallel full-decode graph path. |
| `afd-v2-eager-tp2` | CUDA ModelRunnerV2 eager, Attention TP2 + FFN TP2 | 4 | V2 tensor-parallel lifecycle and accuracy. |
| `afd-v2-graph-tp2` | CUDA ModelRunnerV2 graph, Attention TP2 + FFN TP2 | 4 | V2 tensor-parallel full-decode graph path. |
| `afd-v2-eager-dbo-dp2` | CUDA ModelRunnerV2 eager DBO, Attention DP2 + FFN DP2 | 4 | Accuracy and lifecycle with eager DBO enabled. |
| `afd-v2-graph-dbo-dp2` | CUDA ModelRunnerV2 graph DBO, Attention DP2 + FFN DP2 | 4 | Accuracy and lifecycle with graph DBO enabled. |
| `afd-deepep-m2n-nccl-eager-2a2f` | CUDA DeepEP M2N over NCCL, eager, Attention DP2 + FFN DP2 | 4 | Data-parallel lifecycle and accuracy. |
| `afd-deepep-m2n-nccl-graph-2a2f` | CUDA DeepEP M2N over NCCL, graph, Attention DP2 + FFN DP2 | 4 | Data-parallel full-decode graph path. |
| `afd-deepep-m2n-nccl-graph-dbo-2a2f` | CUDA DeepEP M2N over NCCL, graph DBO, Attention DP2 + FFN DP2 | 4 | Accuracy and lifecycle with graph DBO enabled. |
| `afd-deepep-m2n-nccl-graph-tp2-2a2f` | CUDA DeepEP M2N over NCCL, graph, Attention TP2 + FFN DP2 | 4 | Attention tensor-parallel full-decode graph path. |

CUDA ready/merge CI selects eleven DeepSeek-V2-Lite cases: the native baseline,
the six DP2/TP2/DBO V2 cases, and the four DeepEP M2N NCCL-transport cases
above. The V2 DP2 cases replace the three duplicate GPU 2A2F cases; the
eager/DBO comparison and the NCCL eager and Graph + DBO cases use 128 samples,
concurrency 12 and the 0.27 accuracy threshold. The backend-neutral 2A2F IDs remain available
for NPU. The `test_deepseek_v2_lite` entry collects 13 GPU cases, including
1A1F, 2A1F and the local-only `afd-v2-graph-dbo-tp2`; its NPU selection
collects seven. The P2P entries across DeepSeek, Qwen3 MoE and Qwen3.6 MoE
contain 20 CUDA cases (13 + 4 + 3). Separate DeepEP M2N entries add five GPU-only
cases each for DeepSeek and Qwen3 MoE, and standalone FFN service entries add
five each. The DeepEP M2N NCCL-transport entries add four GPU-only cases for
DeepSeek and three for Qwen3 MoE. Unfiltered DeepSeek module collection includes its fourteen DeepEP,
FFN service and NCCL-transport IDs even on NPU; NPU runs select the P2P entry or
explicit node IDs. The local-only TP2 Graph + DBO case is outside the eleven-case
ready/merge CI gate. Qwen3.6 MoE's DeepEP M2N and standalone FFN service entries
add three GPU-only cases each. Gemma 4 MoE adds native eager and graph
controls and two GPU-only standalone FFN service cases, with no `vllm serve`
M2N case. Every DeepEP M2N case has a standalone FFN
service twin (`afd-deepep-m2n-faas-*`); the `vllm serve` M2N cases remain for
comparison until the GPU FFN Worker path is removed
([RFC #641](https://github.com/vllm-project/afd-plugin/issues/641)). The
GLM-5.3 entry (`tests/e2e/models/glm_5_3`, 8 GPUs, outside CI) runs its AFD
cases on the FFN service only
(`afd-deepep-m2n-faas-{eager,graph,graph-dbo,graph-mtp,graph-mtp-dbo}-4a4f`;
DBO micro-batches decode only, MTP runs on Attention), with no `vllm serve`
twin, next to a native DP8 baseline. vLLM's `auto` picks the experts kernel.
Its MTP cases also wrap GSM8K in `SpeculativeTask` (`checks/speculative.py`),
which reads `/metrics` before and after the task: every Attention engine must
draft and accept tokens, and accept no more than it drafted. They set no
acceptance-rate or throughput threshold.

GPU cases gate accuracy, service liveness and cleanup. AFD GPU graph/DBO
cases additionally use a test-only worker extension to collect bounded per-rank
execution summaries after evaluation. The summaries must prove actual replay
or two-stage execution; dummy/profile/capture work does not qualify. Pure
eager and native baseline cases, and performance comparisons, omit the probe.
The NPU V2-Lite graph and DBO profiles also use the worker extension on
both roles. The Mega DBO check covers Attention because the FFN executor
uses a single lane.
CUDA ready/merge CI runs the seven P2P and baseline cases in one 80-minute job
and the four NCCL-transport cases in a 40-minute job. Put slower coverage in a
scheduled job.

Prefer graph coverage. Keep one eager smoke test unless a feature cannot run in
graph mode.

The DeepSeek-V4 Async CAM profile is a separate NPU-only test.
The NPU async CAM cases may require SIGKILL escalation because a pending CAM
receive cannot be interrupted cleanly. For these scenarios, the runner
adds a unique run id and role marker to each launched process environment.
After normal process-group cleanup, it finds every FFN process carrying those
markers through `/proc/*/environ` and sends SIGKILL to each matching PID. This
also finds workers that changed process groups or were reparented after their
launcher exited, without selecting another concurrent E2E run. NPU workers can
stay blocked in uninterruptible driver teardown for tens of seconds after
SIGKILL (measured up to ~45s on A3), so this path waits up to 120s before
reporting survivors. Marker-scan signal-delivery and survivor failures, plus
normal process-reaping failures, remain fatal. This test-scoped exception
should be removed when the runtime supports graceful cancellation.

`afd-dsv4-flash-async-cam-dp2tp4-ep8` is a separate local-only DSV4 Flash
W4A8 case using 16 Ascend NPUs: Attention DP2/TP4 and FFN DP8/TP1/EP8.
It uses eager async CAM and MBT=8192. Its Attention-side `--enable-dbo` flag
enables native DBO when its threshold is met; the recorded short prompts do
not establish two-stage execution. It validates
ten simultaneous chat requests, records their outputs and overlapping
request intervals, and checks service liveness and cleanup. Its cancellable
async HTTP client saves per-request responses/errors even on failure or
interruption, before the runner tears down services. Model-specific fixed
settings live alongside the model entrypoint. It does not run
GSM8K or claim general accuracy coverage. It uses the same scoped async NPU
FFN cleanup exception above and is not selected by the four-device PR gate.

`afd-dsv4-flash-sync-camp2p-2a2f` (A5) and `afd-dsv4-flash-sync-camp2p-8a8f`
(A3) are local synchronous DSV4 Flash profiles using `CAMP2pAFDConnector` and
FFN-side gating. A5 uses four devices, Attention/FFN DP2/TP1, ACL graph, and
4096 context; A3 uses sixteen devices, Attention DP2/TP4, FFN DP8/TP1, eager
execution, and the 8192/1024 budget. Plugin a2e/e2a operators transfer
activations and Hash-layer token IDs without a CAM vendor package. These
profiles check ten concurrent, nonempty, finished responses and service
liveness. Earlier A5 failures with DBO disabled are recorded in the
[profile limits](../../../tests/e2e/README.md#dsv4-flash-sync-camp2p-concurrent-requests-local-4-or-16-npus).
These profiles do not gate answer correctness. The async concurrent completion
tests check exact answers. The synchronous MXFP8 profile is excluded from
pytest and both CLI lists pending [issue #802](https://github.com/vllm-project/afd-plugin/issues/802).

The GLM-5.4 retained NPU multi-pod entry is the two-node 8A8F deployment:
Attention DP8/TP1 and FFN DP8/TP1 with synchronous CAMP2P, gate on FFN, eager
or `FULL_DECODE_ONLY` ACL Graph. Each node runs the same in-pod runner with
layout `8A0F,0A8F`; FFN starts first and the runner checks only FFN process
liveness before starting Attention, whose endpoint provides readiness. The
Attention leader executes the small GSM8K request gate and the runner owns
startup, readiness and cleanup. The Graph profile uses the recipe capture sizes
`[8,16,32,64,128]`. The retained runner disables cross-node MRV2 execution
evidence, so the Graph E2E does not by itself prove Graph replay; device
qualification retains both A-role and F-role capture/replay logs separately.
The host-only [configuration check](../../../tests/e2e/test_glm54_sync_config.py)
covers scenario and runner argv only and is not device evidence. Full GSM8K
remains additional accuracy evidence. The current-head device qualification is
tracked in the [two-node recipe](../../../recipe/npu/CAMP2pAFDConnector/glm_5_4/README.md);
the historical results in `docs/support.md` retain their earlier head.

The [four-card 950DT selection](../../../tests/e2e/README.md#four-card-ascend-950dt)
adds local coverage beyond the four-case NPU gate. It runs seven V2-Lite
pytest IDs, one V4-Flash sync graph ID and two Mega TP1 IDs. The standalone
V2-Lite eager DBO and V4-Flash eager Mega CLI scenarios are additional
runs. On NPU, split V2-Lite graph cases reserve MLA prefill headroom by
setting Attention memory utilization to `0.85`. V4-Flash 2A2F uses 512 MiB
global HCCL buffers and the A5 FP8 indexer cache.

For A5 Mega, the reservation guard verifies device ownership and cleanup.
Each pytest case checks 1 + 32 + 32 decode answers, GSM8K at the default
300 questions with a 0.85 threshold and a 64-request prefill phase.
DBO requires live two-stage execution on every Attention rank in both
concurrent decode rounds and prefill. The CLI checks ten simultaneous
answers. The [support record](../../support.md#ascend-950dt-results)
distinguishes command cleanup from graceful internal worker termination.

`afd-dsv41-flash-sync-camp2p-4a4f-watch` is a manual/periodic DeepSeek-V4.1
watch over eight devices: Attention DP4/TP1, FFN DP4/TP1, synchronous CAMP2P,
Engram only on Attention, and a full-decode graph launch. The [watch launch](../../../tests/e2e/README.md#deepseek-v41-sync-camp2p-watch-local-a5-8-npus)
reserves space for the FFN MoE communicator by limiting the HCCL buffer
on both roles. It sends three rounds
of four chat requests and verifies repeated non-empty answers, service liveness,
and strict cleanup. It does not check answer correctness or qualify graph
replay, and it is outside the four-device PR gate and the CI selections.

CUDA DSV4 Flash has a separate suite in
`tests/e2e/models/deepseek_v4_flash/test_gpu.py`. Its four basic cells pair
native MRV2
eager/graph (DP2/TP2/EP4) with synchronous AFD eager/graph (2A2F, DP2/TP1 per
role), using at most four devices. Four independent DBO cells pair the same
native and AFD eager/graph modes. Native DBO runs on the `deepep_low_latency`
backend, since vLLM rejects its default one. Both native DBO cells are strict
expected failures on vLLM 0.36, whose V4 compressor rejects the misaligned
second stage; AFD aligns it. The native
probe observes request-time microbatch slices and counts only successful
parent execution with real tokens in both children; AFD probes observe both
roles. Graph+DBO requires consecutive matching-layout replays.

Each CUDA V4 case checks two rounds of ten distinct concurrent arithmetic
requests, with the answer repeated eight times to exercise live decode, and
then evaluates GSM8K. The fixed graph bucket is 8; the second round changes
input IDs while keeping request shape. This stresses freshness of Hash-router
IDs rather than replaying one identical prompt. Its checkpoint, quantization,
seed, tokenizer, and per-role parallelism match the native control. It reuses
the shared HTTP oracle, lm-eval, liveness, probes and owned-process cleanup;
Ascend profiles and their smoke limits are unchanged. GPU full accuracy
requires `AFD_GSM8K_LIMIT=all`, including for these new profiles. See the
[CUDA qualification commands](../../../tests/e2e/README.md#dsv4-flash-cuda-qualification).

Each concurrent round and GSM8K has an independent named reset/report window,
including FFN re-arming. Graph/DBO evidence is checked on every participating
rank immediately after that window. The concurrent AFD CUDA windows additionally
pair native Attention InputBatch IDs with the actual input Tensor passed to the
first local FFN Hash layer. Capture only retains references; after selected
successful live execution it reads at most 16 small transactions per concurrent
window, 8 IDs per stage/peer. Pairing uses the existing control order and subgroup
peer order; native real token counts exclude padding. Both concurrent windows
must independently match A/F, and samples must change across rounds at the
same padded bucket and real size before GSM8K starts. This observation does
not alter the production control payload or data plane.
GSM8K does not require bounded Hash coverage. FFN health reporting defers while
native execution or evidence submission is in flight; the publication lock
never waits for GPU execution or the sampled ID copies.

Two DeepEP M2N cells, `afd-dsv4-flash-deepep-m2n-faas-{eager,graph}-2a2f`,
run the same three phases with the gate on Attention and the FFN on the
standalone FFN service. Over M2N the FFN receives routes, not token IDs, so
there is no A/F Hash input to pair. Each concurrent round instead records
the top candidates' logprobs of every generated token and compares them with
the native control `baseline-dsv4-flash-eager-dp4`, which the pytest entry
runs once before the cells. The control and the FFN both run the experts
kernel vLLM picks for the device; the control uses DP4/EP4 to fit 80 GB devices.
Both runs pass the exact-answer check, so their tokens align. The phase
fails when the cell lists too few of the control's candidates, or when the
mean logprob gap over the candidates both list is too large; both limits are
model-local. A cell run without a control
(`AFD_GPU_DSV4_E2E_NATIVE_REFERENCE`) is a debug run and cannot qualify.

CUDA DeepSeek-V4.1-Flash has its own suite in
`tests/e2e/models/deepseek_v41_flash/test_gpu.py`, on six devices: a native
DP6/EP6 eager control, AFD 2A4F eager/graph over DeepEP M2N with the FFN on
the standalone service, and the graph case with DSpark on Attention. All run
the experts kernel vLLM picks, text only and without SWA bounded replay.
Each case runs the CUDA V4 concurrent rounds and GSM8K; the AFD cases
also check graph execution on both roles. As for the V4 DeepEP M2N cells, the
pytest entry runs the native control once, and the AFD eager and graph cases
compare their token logprobs with it, with V4.1's own limits. The DSpark case
wraps GSM8K in `SpeculativeTask` with a minimum acceptance: every Attention
engine must accept at least 20% of its draft tokens.
V4.1 has no Hash layers, so there is no Hash-input pairing. See the
[commands](../../../tests/e2e/README.md#dsv41-flash-cuda-qualification).

The 2A1F cases use three of the four devices (two Attention ranks and one
FFN rank). DeepSeek-V2-Lite eager/graph remain local-only; its graph+DBO
case and all Qwen3/Qwen3.6 suite scenarios run in weekly CI.

The `afd-v2-*` scenario names are CUDA-only in the current E2E harness. Its local
1A1F cases are `afd-v2-eager-1a1f` and `afd-v2-graph-1a1f`; CI selects the four
DP2/TP2 and two DBO cases by exact node ID on `l4_4`. Ascend ModelRunnerV2
has [950DT evidence](../../support.md#ascend-950dt-results) and historical V2-Lite results in [PR #425](https://github.com/vllm-project/afd-plugin/pull/425#issuecomment-6063910923);
the generic V2 scenario entry points remain CUDA-only.

The Qwen3.5/3.6 adapter-family suite uses `Qwen/Qwen3.6-35B-A3B`, the native
Qwen3.5/3.6 model boundary, and `--language-model-only`. All current GPU
scenarios select native ModelRunnerV2; earlier V1 hardware records retain
their original scope. Its default suite uses native DP4/TP1/EP4 for
`baseline-graph`, and synchronous AFD 2A1F for `afd-eager` and `afd-graph`.
Qwen3.5/3.6 GDN DBO is temporarily withdrawn. Native hybrid/multimodal
validation applies; its graph+DBO node
is removed from the suite and weekly CI. Earlier H20
Graph + DBO and six-cell recurrent-state/CUDA Graph parity results describe
the removed adapter and are historical evidence only. Earlier evidence also
recorded an FFN CUDA illegal memory access during a live two-ubatch decode
split before v0.30. Neither historical record qualifies current GDN DBO support.
Qwen3 MoE retains its graph+DBO case in
[weekly E2E](../../../tests/e2e/README.md#weekly-gsm8k).
Separate local-only DeepEP M2N entries run `compute_gate_on_attention=true` on
2A2F: eager, graph and Attention TP2 graph, each also with the FFN side on the
standalone FFN service. Multimodal, NPU, pipeline-parallel, asynchronous, and
multi-node execution are outside this case; quantization is unverified.
`AFD_DEEPEP_M2N_TRANSPORT` (local only; CI leaves it unset) sets the connector
transport of the Qwen3 MoE DeepEP M2N entries other than the `nccl` ones,
which always run `nccl`; with `nixl_afd`, the FP8-experts
entries (Humming, Marlin) skip until they have run on it.

## Accuracy gate

| Setting | PR | Weekly |
| --- | ---: | ---: |
| Task | GSM8K | GSM8K |
| Few-shot examples | 8 | 8 |
| Generated-token limit | 512 | 512 |
| Samples | first 7 for ordinary cases; default DBO floors at 24; V2 DP2 eager/DBO comparison and NCCL eager/graph-DBO cases default to 128 | first 7; all DBO cases floor at 24 |
| Metric | GSM8K exact match | GSM8K exact match |
| Minimum accuracy | DeepSeek-V2-Lite smoke (up to 24 samples): 0.25; otherwise 0.27 | DeepSeek-V2-Lite smoke (up to 24 samples): 0.25; otherwise 0.27 |
| Cases | eleven CUDA DeepSeek-V2-Lite cases; four existing NPU DeepSeek-V2-Lite cases | seven Qwen3 MoE / Qwen3.6 MoE cases plus DeepSeek-V2-Lite `afd-graph-dbo-2a1f`, and Qwen3 MoE `afd-deepep-m2n-graph-dbo-2a2f` and `afd-deepep-m2n-faas-graph-dbo-2a2f` |

An accuracy of `0.27` requires at least 2 correct answers out of 7, 7 out of
24, or 35 out of 128. The DeepSeek smoke threshold of `0.25` requires 6 out
of 24; the lower threshold applies only at sample counts up to 24.

`afd-v2-eager-dp2`, `afd-v2-eager-dbo-dp2`, and
`afd-v2-graph-dbo-dp2` form the baseline/eager-DBO/graph-DBO comparison.
`V2_DBO_SAMPLE_LIMIT=128` and 12 concurrent requests are selected by
`runner.py`; the explicit local sample override still floors at 24.

- PR and weekly CI leave `AFD_GSM8K_LIMIT` unset.
- Set `AFD_GSM8K_LIMIT=all` locally for a full 1319-sample run.
- Other limits are for local debugging, not CI gates.
- V2-Lite DBO scenarios (`--enable-dbo`) run GSM8K with 12 concurrent requests and
  floor the sample count at 24: a sequential client never satisfies the
  DP-wide split agreement, so live requests would never run as two ubatches
  and only warmup/capture would exercise the split path. The NPU gate asserts
  that at least one live two-ubatch step was recorded. GPU AFD graph/DBO cases
  use a test-only worker extension. After readiness, native collective RPC resets
  Attention counters and a shared marker arms FFN at its next call entry.
  Attention emits its summary through RPC after evaluation; a completion marker
  requests FFN summaries through its existing periodic worker health RPC. The
  harness waits up to 30 seconds for every rank while checking service liveness
  before teardown. It removes the markers after process cleanup; FFN does not
  service HTTP utilities. Every
  Attention/FFN rank must execute the requested feature. DBO requires matching
  two-stage A/F layouts; graph+DBO requires consecutive completed replays of
  the same layout.
  Dummy/profile/capture work and empty second microbatches do not qualify.
  Pure eager and native baseline cases do not load the extension;
  performance comparisons omit it. There is no per-step execution logging.
  `AFD_GSM8K_LIMIT=all` still bypasses the floor. The runner sets the DBO decode
  token threshold to 2 and the prefill threshold to 8. `AFD_E2E_API_PORT_BASE`
  (default `8000`) offsets the API server ports on shared machines.
  Default and dedicated GPU V2 scenarios preserve the upstream
  chunked-prefill default and explicit caller choices. The MRV2 B/E/G
  comparison retains the native token budget.
- CI leaves `AFD_GSM8K_THRESHOLD` unset or raises it.
- Use the official GSM8K task, `HF_HOME`, and `results_*.json`. Do not commit a
  seven-row dataset or custom task YAML.

## Adding a case

1. State the coverage gap and why an existing case cannot catch it.
2. Choose one stable case ID and one fixed configuration.
3. Confirm platforms, devices, ports, CI tier, and runtime budget.
4. Reuse `runner.py`; add a task adapter only for a new evaluation task.
5. Do not add unit tests for harness code under `tests/e2e`; running the case
   validates commands, topology, flags, and result checks.
6. Run the case on every selected platform. Record versions, duration, result.
7. Update `tests/e2e/README.md`. Update the `run-e2e` skill only when commands,
   variables, prerequisites, or the default suite change.

Model entrypoints reuse the subprocess and download helpers in
`tests/conftest.py`.

## Host integration checks

Run host-only process/signal integration coverage explicitly with
`pytest tests/e2e/test_runner.py`; it launches local processes and sockets
without model weights or accelerators.

The DSV4 deployment skill also has host-only shell integration coverage. Run
`python -m unittest discover -s tests/e2e -p 'test_deploy_dsv4_flash_async_skill.py'`
to check its CLI/environment contract, benchmark result handling, and frozen
workload with local subprocesses. It uses a CLI double and synthetic benchmark
results; it provides no device, model accuracy, or performance evidence.

### Pull Mega execution capability

`PullMegaCheck` adds an eager Ascend A3 Async CAM acceptance capability for
issue #576. It uses the existing phase markers, rank collection, and artifact
format with a dedicated model-owned worker extension. It requires native Pull
completion on every A/F rank during the workload. Process cleanup is recorded
separately and does not determine this case's pytest result.
It cannot be combined with Graph/DBO/Hash checks in the same deployment. `Mrv2Check` and `HashInputCheck` retain their
existing probes and acceptance. Host-only harness tests validate configuration,
evidence rejection and cleanup; only the registered A3 hardware case qualifies
native execution; its cleanup record must be assessed separately.

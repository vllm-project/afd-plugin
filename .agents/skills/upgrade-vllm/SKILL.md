---
name: upgrade-vllm
description: Upgrade and align the AFD Plugin GPU (CUDA) or NPU (Ascend) backend across exact pinned vLLM (and vLLM-Ascend) revisions. Use when planning, auditing, implementing, reviewing, or finally validating a vLLM or vLLM-Ascend runtime upgrade; rebasing compatibility patches; adapting models, workers, model runners, connectors, CUDA/ACL Graph, DBO/uBatch, TP/DP/EP/PCP, profiling, packaging, or isolation contracts; or resolving version-driven regressions. Do not use for model-only adaptation (use adapt-model), rolling vLLM-main tracking (use maintain-vllm-main), ordinary bugs unrelated to an upstream upgrade, or E2E-only runs (use run-e2e).
---

# Upgrade AFD Across Pinned vLLM Revisions

Run this workflow as a gated, version-neutral state machine for either the
**GPU** (`cuda`) or **NPU** (`ascend`) backend. Resolve exact current and
target upstream revisions, inventory AFD contracts, and pass the architecture
gate before editing production code. Preserve supported AFD behavior on the
target upstream architecture rather than carrying obsolete implementation shapes.

Read before acting:

1. Repository [`AGENTS.md`](../../../AGENTS.md).
2. Backend delta for the requested platform:
   - GPU: [`references/gpu-backend.md`](references/gpu-backend.md)
   - NPU: [`references/npu-backend.md`](references/npu-backend.md)
3. [`references/upgrade-workbook.md`](references/upgrade-workbook.md) for
   ledgers, diff commands, handoff records, and report templates.
4. [`references/lessons-distilled.md`](references/lessons-distilled.md) as
   historical failure patterns to check — never as target-version instructions;
   re-derive every fact from the exact current and target sources.
5. [`references/documentation-refresh.md`](references/documentation-refresh.md)
   only after required hardware validation gates pass and before updating
   public support claims.

## Select backend and task mode

Choose one `backend` (`gpu` or `npu` — if both are requested, keep separate
backend-scoped ledgers and never infer one backend's support from the other)
and one `mode`:

- `planning-audit`: read-only identity, inventory, upstream diff, architecture
  gate, and staged plan. Do not edit AFD or allocate accelerators.
- `implementation`: implement approved adaptations in bounded commits, add
  focused tests, and pass static/unit gates. Proceed to hardware validation
  only when requested and the target environment is available.
- `final-validation`: freeze a selected AFD revision and run read-only native
  and AFD hardware gates. Do not edit production code unless mode changes.

If backend or mode is ambiguous and affects writes or hardware allocation, ask
once before proceeding.

## Hard boundaries

- **Immutable revisions:** resolve every current and target ref (2 refs for
  GPU: vLLM; 4 refs for NPU: vLLM + vLLM-Ascend) to full commit SHAs before
  diffing or editing. Require target ref(s) and local upstream repo path(s)
  from the user; never infer a target from an installed package or unpinned
  branch. If any required ref/tree is missing or authoritative sources clash,
  mark `FREEZE_IDENTITY` `BLOCKED` and all later phases `SKIPPED`.
- **Read-only upstream trees:** never edit, switch, or check out refs inside
  user-provided upstream checkouts. Reuse a checkout only if its `HEAD` equals
  the required SHA; otherwise read via `git show` (in read-only audits) or
  create a separate detached worktree. Never modify vLLM or vLLM-Ascend source
  to make AFD pass.
- **Architecture gate before edits:** stop without production edits on major
  architecture shifts; never silently drop a supported feature or build a broad
  compatibility layer around it.
- **Workspace hygiene:** record branch, `HEAD`, and dirty status upfront; stop
  if user changes overlap planned files; never reset, discard, stage, or commit
  unrelated paths.
- **AFD code rules (`AGENTS.md`):** prefer native extension points,
  inheritance, and composition. Do not add new public connector, runner, or
  protocol abstractions unless the architecture gate proves existing seams
  insufficient. Access upstream attributes directly (no broad `getattr`,
  `hasattr`, `Any`, exception swallowing, or version probing). Every retained
  patch verifies its copy or delegation against the exact target upstream
  function with identical signature and return type, source/reason/functionality
  comments, narrow `# ### PATCH START/END:` markers, AFD-on/AFD-off tests, and
  a removal or upstream plan.
- **Atomic commits & no unsolicited publish:** keep one coherent upstream cause
  and its focused regression tests per local signed-off commit when commits are
  in scope; never push, publish, merge, or open a PR unless separately asked.
- **Qualification order:** run all required non-accuracy E2E cases before full
  accuracy. Never treat a limited accuracy run as final qualification, and
  never hard-code test counts in this skill.

## Evidence authority

When sources conflict, trust them in this order:

1. Exact current and target upstream source revisions;
2. Current AFD source, tests, package pins, and normative repository contracts;
3. Results from the frozen target validation cell;
4. `references/lessons-distilled.md` (hypotheses to verify, never facts).

## Subagent orchestration

When subagents are available, separate analysis, implementation, testing, and
review. The primary agent owns phase state, architecture decisions, diff
integration, commits, and final reporting.

- **Analysis (read-only):** split by upstream repo or AFD surface; return exact
  SHAs, paths, symbols, classifications, invariants, and proposed tests.
- **Implementation (post-architecture-gate):** assign one root cause and
  non-overlapping AFD files per agent; forbid staging, commits, branch changes,
  and upstream edits. Serialize in one checkout or integrate diffs one by one
  from primary-created fixed-base worktrees.
- **Testing (read-only for tracked files):** delegate E2E execution to
  [`../run-e2e/SKILL.md`](../run-e2e/SKILL.md). Serialize accelerator jobs
  unless devices, ports, caches, logs, processes, and cleanup ownership are
  explicitly isolated.
- **Review (independent, read-only):** check simplicity/minimality and
  `AGENTS.md` compliance first, then exact upstream signatures, patch markers,
  state ownership, call order, isolation, and tests.

Record handoffs using the workbook. Never test or review a worktree while an
implementation agent writes it. Use this per-adaptation loop:

```text
ANALYZE -> PRIMARY GATE -> IMPLEMENT -> FOCUSED TEST
        -> INDEPENDENT REVIEW -> PRIMARY COMMIT -> REGRESSION GATE
```

## Phase state machine

Record at every phase boundary:

```text
phase: <name>
status: PASS | FAIL | BLOCKED | STOPPED | SKIPPED
evidence: <SHAs, files, commands, tests, logs, or reports>
blocker: <none or exact blocker>
next_allowed_action: <one action>
```

Never enter a later required phase if an earlier phase is `FAIL`, `BLOCKED`, or
`STOPPED`.

```text
0. FREEZE_IDENTITY
1. INVENTORY_AFD_CONTRACTS
2. DIFF_UPSTREAMS
3. ARCHITECTURE_GATE
4. PRODUCE_STAGED_PLAN
5. IMPLEMENT_ATOMIC_ADAPTATIONS
6. STATIC_AND_UNIT_GATE
7. TARGET_NATIVE_CONTROL
8. BASIC_E2E_GATE
9. ACCURACY_GATE
10. DOCUMENTATION_REFRESH_GATE
11. FINAL_AUDIT_AND_LESSONS
```

### Phase 0 — Freeze identity

Record mode, backend, AFD checkout/branch/`HEAD`/pre-upgrade base/dirty paths,
upstream repo path(s)/`HEAD`/dirty status, resolved current & target full SHAs,
detached worktrees (if any), and the complete backend software/hardware tuple
defined in [`references/gpu-backend.md`](references/gpu-backend.md) or
[`references/npu-backend.md`](references/npu-backend.md). Stop if the target
stack/pair is incompatible or authoritative version sources conflict.

### Phase 1 — Inventory AFD contracts

Before reading upstream diffs, build the patch/copied-method inventory using
source search as authority (include copied methods outside `compat/patches/`)
and follow the
[patch source audit](../../../docs/design/module/compatibility_and_patches.md#verify-patch-sources-during-upgrades).
Freeze the supported feature matrix using the backend's surface checklist. An
omitted feature is `UNKNOWN`, not out of scope. In `planning-audit`, if a bound
leaves an affected surface `UNKNOWN`, block the architecture gate.

### Phase 2 — Diff upstreams

Diff each upstream independently (`old-sha..new-sha`) with rename-aware stats,
first-parent logs, and function-context diffs. Classify every relevant change:

- `MECHANICAL`: import move, rename, or signature change with equivalent
  ownership/behavior;
- `BEHAVIORAL`: defaults, metadata schema, state lifetime, call order, device
  mapping, or graph behavior changed while the AFD invariant still maps;
- `ARCHITECTURAL`: an execution generation, stable seam, lifecycle owner,
  feature, or cross-component protocol was removed or replaced.

Reconstruct copied upstream logic **method by method** (target upstream
function as new skeleton + current AFD markers/tests as delta ledger -> replay
only still-required deltas; check whether upstream added a seam that retires
the patch). Never mechanically apply an old-to-new patch onto an AFD copy.

### Phase 3 — Architecture gate

Stop without production edits and emit the workbook's architecture stop report
if any of these holds:

- target upstream ref(s) and software/hardware stack cannot form one supported
  executable environment;
- worker/model-runner generation or lifecycle is replaced and needs redesign;
- a required patch seam disappears with no stable target, or cannot stay as
  target upstream logic plus small marked AFD deltas;
- upstream removes/disables an AFD-supported feature and continuing requires
  silent deletion, validation bypass, or owning a new execution engine;
- cross-subsystem ownership (model split, routing/experts, connector payload,
  topology, scheduler/KV/output, cleanup) loses a 1-to-1 invariant mapping;
- preserving behavior requires a new public protocol, broad rewrite, heavy
  copying, or reflection-based compatibility.

A moved implementation passes only when inputs, outputs, ordering, ownership,
and lifetime map cleanly and the adaptation stays narrow.

### Phase 4 — Produce staged plan

Build the upstream-to-AFD impact matrix and staged plan, classifying each seam
as `remove`, `delegate/inherit`, `exact adapter`, `propose upstream`, or `stop`.
In `planning-audit` mode, emit the plan, inventories, exclusions, and gaps,
mark later phases `SKIPPED`, and stop without writes (if an earlier gate was
blocked, emit only a blocker-resolution plan).

### Phase 5 — Implement atomic adaptations

Implement in dependency order (1. version pins & CPU-safe imports; 2. compat
patches & init order; 3. models & weight policy; 4. workers/runners/EngineCore;
5. connectors & topology; 6. graph/DBO/parallelism/profiling/cleanup; 7.
focused tests & E2E scenarios). Defer repo-wide docs/recipes to Phase 10.
Do not change shared code to hide an incomplete backend adaptation; check
cross-backend impact. Create one signed-off local commit per coherent root
cause after focused checks and independent review pass.

### Phase 6 — Static and unit gate

Run the repo's actual static/lint/compile/import checks, package & native build
checks per backend guide, the
[patch source audit](../../../docs/design/module/compatibility_and_patches.md#verify-patch-sources-during-upgrades)
(including `tests/unit/compat/patches/test_signatures.py`), affected focused
tests, the full CPU unit suite, `python tools/pre_commit/check_docs.py` +
`tests/unit/package/test_docs_contracts.py` (when docs/paths/owners change),
and `python -m pip check` in the target runtime. Treat import/collection
failure as an identity/environment failure until proven otherwise. If hardware
validation was not requested in `implementation` mode, mark Phases 7–10
`SKIPPED` and report `implemented, <backend>-unverified`.

### Phase 7 — Target native control

Obtain an explicit accelerator/scheduler reservation first — never treat an
idle-looking GPU or NPU as authorization. Prove the exact target runtime (AFD
disabled) loads the checkpoint, passes any required backend native
kernel/extension smoke on the reserved device, and serves a real eager request
with clean teardown. Keep model, checkpoint, runner generation, quantization,
prompt, sampling, and comparable parallelism aligned with the first AFD cell.
If native control fails, preserve the root traceback and stop AFD parity
testing — never silently substitute a fallback mode.

### Phase 8 — Basic E2E gate

Follow [`../run-e2e/SKILL.md`](../run-e2e/SKILL.md) and the backend delta's
collection rules for hardware detection, selection, live output, and cleanup.
Run the complete applicable non-accuracy suite for the target backend (features,
models/connectors, and standalone CLI scenarios) with enough devices to avoid
capacity skips. Verify real execution (confirm AFD loaded in logs, real graph
replay, DBO stages, collectives, traces) and clean teardown of PIDs, ports,
devices, IPC, and scheduler reservations. On failure, preserve logs and
classify the root cause (`environment`, `native runtime`, `AFD
patch/model/runtime`, `connector/topology`, `accuracy`, or `unknown`) before
editing. Never commit environment-only changes as AFD compatibility fixes, and
never change multiple runtime knobs and code in one retry. In `implementation`
mode, fix one AFD root cause with a focused regression test, commit, and rerun
the failed case plus the full basic gate.

### Phase 9 — Accuracy gate

Enter only after the complete basic E2E gate passes. Run all repository-owned
accuracy cases for the backend via `run-e2e` with **full dataset coverage**
(see backend delta for the exact flag/limit control). Never lower thresholds or
widen tolerances unless the user explicitly approves a separate policy change.
After any code fix, rerun Phase 8 before Phase 9.

### Phase 10 — Documentation refresh gate

Enter only after Phases 8–9 pass. Follow
[`references/documentation-refresh.md`](references/documentation-refresh.md) to
reconcile pins, user guides, recipes, design/patch inventories, templates, and
metadata from the validation ledger, and pass `check_docs.py` +
`test_docs_contracts.py`. Keep GPU and NPU claims strictly separate and
preserve intentionally historical records. In `final-validation` without
doc-write scope, audit and report required doc updates instead of editing.

### Phase 11 — Final audit, lessons, and completion report

Audit all version pins, source annotations, patch inventories, support
matrices, recipes, CI, and historical labels. Confirm every retained patch has
AFD-on/off tests and a removal/upstream plan.

After a completed `implementation` upgrade, update
[`references/lessons-distilled.md`](references/lessons-distilled.md) **only**
with net-new reusable principles or recurring traps (keep it concise, link the
upgrade PR/commit for version-specific logs, and retire obsolete items rather
than appending unbounded per-version files). Review the frozen lesson diff
before committing. In `planning-audit` or `final-validation`, include proposed
lesson updates in the completion report without writing files.

Deliver the workbook's completion report separating hardware-validated,
CPU/shared-code, and unverified/excluded claims. Declare full upgrade readiness
only when every required phase passes with clean resource teardown.

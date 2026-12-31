# vLLM Upgrade Workbook

Use these templates during GPU or NPU upgrades. Keep filled working ledgers and
completion reports in task notes or external evidence storage; do not commit
generated reports to the repository unless explicitly requested.

## 1. Identity ledger

```text
Task:
  backend: gpu | npu
  mode: planning-audit | implementation | final-validation
  active RFC / issue:
  requested stopping point:

AFD:
  path / branch / HEAD:
  immutable pre-upgrade base commit & evidence:
  dirty paths:
  target published package/compat version (or NOT_APPLICABLE):

Upstreams (omit vLLM-Ascend rows for GPU-only upgrades):
  vllm_repo: path, HEAD, branch, dirty status
  current_vllm: ref, resolved full SHA, evidence
  target_vllm: ref, resolved full SHA, reused checkout or detached worktree
  vllm_ascend_repo: path, HEAD, branch, dirty status
  current_vllm_ascend: ref, resolved full SHA, evidence
  target_vllm_ascend: ref, resolved full SHA, reused checkout or detached worktree

Target software & hardware stack:
  Python / PyTorch (+ build CUDA & C++11 ABI for GPU):
  CUDA / driver / nvcc / host compiler / NCCL / afdep-comm / NIXL (GPU):
  torch_npu / CANN / Triton Ascend / CAM & OPP packages (NPU):
  container image / host / scheduler reservation requirement:
  accelerator model, compute capability or SoC, count, topology:
  native build / kernel smoke status (or NOT_APPLICABLE):
  model / checkpoint / quantization & runner generation:
```

Package pins and exact source revisions outrank installed-package guesses.

## 2. Source resolution and diff commands

Never check out or edit refs in user-provided upstream repositories. Prefer
`git show` in read-only audits; add a detached worktree only when writes are in
scope and the checkout is not already at the target SHA.

```bash
git -C <repo> rev-parse --verify '<ref>^{commit}'
git -C <repo> rev-parse HEAD
git -C <repo> status --short --branch
git -C <repo> worktree add --detach <worktree-path> <target-sha>
git -C <repo> show '<sha>:<path>'
git -C <repo> diff --find-renames --name-status <old-sha>..<new-sha>
git -C <repo> diff --find-renames --stat <old-sha>..<new-sha>
git -C <repo> log --first-parent --reverse --oneline <old-sha>..<new-sha>
git -C <repo> diff --function-context <old-sha>..<new-sha> -- <paths>
```

For every copied/patched method, inspect full current AFD code plus both old
and target upstream definitions: decorators, method type, parameters, defaults,
return annotation, body order, state owner, resource lifetime, and marker
blocks.

## 3. Subagent handoff template

Record before dispatch. Never assign overlapping AFD files to concurrent
implementation agents, and never test or review a worktree while an agent is
modifying it.

```text
Role: analysis | implementation | test | review
Objective / root cause:
Backend & mode:
Current & target upstream refs/full SHAs + worktree paths:
AFD checkout/worktree, fixed base HEAD, starting diff:
Allowed AFD files & allowed commands:
Required invariants, focused tests, and review checks:
Prohibited actions: stage/commit/push, branch switch, upstream edits, reset dirty files
Dependencies:
Exclusive resources (devices, port range, caches/temp/logs, process/cleanup owner):
Required output:
```

## 4. Patch and feature inventories

### Patch inventory (include copies outside `compat/patches/`)

| AFD file/symbol | Upstream repo/path/symbol | Current SHA/sig | Target SHA/sig | Invariant & markers | Owner/lifetime | Tests | Disposition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | `remove` / `delegate-inherit` / `exact adapter` / `propose upstream` / `stop` |

- `remove`: prove target upstream absorbed the behavior before deleting.
- `delegate-inherit`: prove target seam preserves ownership, ordering,
  performance, and AFD-off behavior.
- `exact adapter`: copy exact target skeleton, replay narrow marked deltas, and
  record a removal/upstream trigger.
- `propose upstream`: keep smallest temporary adapter and specify the needed
  upstream hook.
- `stop`: no narrow invariant-preserving adaptation exists.

### Feature inventory

Expand from repository source, tests, recipes, and docs (omitted = `UNKNOWN`):

| Feature cell | Current evidence | Target impact | Adaptation | Required test/evidence | Status |
| --- | --- | --- | --- | --- | --- |
| package/version/plugin isolation | | | | | |
| runner generation & Attention/FFN workers | | | | | |
| model construction, weights, gate/expert ownership | | | | | |
| connectors, payloads, ordering, topology (TP/DP/EP/PCP) | | | | | |
| eager / CUDA or ACL Graph / DBO / uBatch | | | | | |
| quantization / EPLB / speculative / DSpark / profiling | | | | | |
| accuracy, startup, failure propagation, shutdown, cleanup | | | | | |
| cross-backend shared-code impact | | | | | |

## 5. Upstream-to-AFD impact matrix

| Upstream SHA/path/symbol | Old contract | Target contract | Class | AFD consumers | Invariant | Adaptation | Test | Risk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | mechanical / behavioral / architectural | | | | | |

## 6. Architecture stop report

```text
Decision: STOPPED — major architecture change

Identity:
- backend / AFD HEAD & base:
- current & target upstream refs/full SHAs:
- target software/hardware stack:

Change:
- old vs target architecture/interface & exact upstream evidence:

AFD impact:
- affected files/features & invariant that no longer maps:
- why target-upstream-plus-small-AFD-diff is impossible:
- why feature deletion, bypass, reflection, or broad copying is unsafe:

Decision required:
- smallest maintainer choice & candidate directions (no implementation):

Worktree:
- production edits made: none; unrelated dirty paths preserved
```

## 7. Staged upgrade plan

Populate only after `ARCHITECTURE_GATE` passes (otherwise emit a short
blocker-resolution plan naming missing evidence and next allowed actions).

| Stage | Upstream cause | Expected AFD files | Invariant | Patch disposition | Tests | Perf/distributed risk | Docs/removal plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |

## 8. Commit discipline

Stage explicit paths and inspect the staged diff before creating a signed-off
local commit. Keep one root cause and its focused tests together; never amend
unrelated earlier commits to hide failures.

```bash
git commit -s -m 'fix(<gpu|npu>-upgrade): adapt <component> to <target>' \
  -m 'Upgrade requirement or failure:
- <contract change or symptom>

Upstream cause:
- vLLM <old-sha>..<target-sha>: <change or none>
- vLLM-Ascend <old-sha>..<target-sha>: <change or N/A>

Why this change:
- <adaptation layer, preserved invariant, minimal scope>

Validation:
- <focused command & result>
- <regression command & result>'
```

## 9. Validation ledger

```text
Validation cell:
  purpose / backend / AFD commit:
  upstream ref(s), full SHA(s), and runtime stack:
  hardware, topology, scheduler reservation, native kernel/op smoke:
  model / checkpoint / quantization / connector / runner:
  mode (eager/graph/DBO/uBatch/profiling) & parallelism (TP/DP/EP/PCP):
  command & relevant environment:

Result:
  status: PASS | FAIL | BLOCKED | SKIPPED
  collected / passed / failed / error / skipped counts & skip reasons:
  metrics / oracle:
  first useful root traceback & log/artifact paths:
  cleanup (PIDs, ports, devices, IPC, scheduler):
```

Run in strict order: (1) static/lint/compile/import/native build, patch source
audit & signature checks -> (2) focused + full CPU unit suite -> (3) native
control -> (4) basic E2E (features, models/connectors, CLI cases) -> (5) full
accuracy -> (6) doc refresh & `check_docs.py` -> (7) final audit & distilled
lesson update. Preserve failed logs; rerun earlier gates after any code fix.

## 10. Completion report

```text
Backend, mode, and requested stopping point:
Runtime identity (AFD base/HEAD, upstream refs/full SHAs, target stack):
Architecture gate & impact/patch/feature summary:
Changes & commits (<sha> <title> — <root cause>):
CPU-safe & native build/ABI validation:
Hardware validation (native control, basic E2E, full accuracy, counts, skips, metrics, logs, cleanup):
Documentation refresh, preserved history, and final audit:
Distilled lesson update (or proposed notes):
Unsupported / unvalidated / excluded cells & remaining private seams:
Readiness: <backend>-validated | implemented-<backend>-unverified | planning-only | blocked
Cross-backend claim status & local branch/publish status:
```

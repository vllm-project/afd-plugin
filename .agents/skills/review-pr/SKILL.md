---
name: review-pr
description: Independently review pull requests and local branches for vllm-project/afd-plugin against frozen snapshots, branch-local docs/design/module/ contracts, AGENTS.md patch, test, and doc rules, and targeted verification, returning a clear verdict and concise evidence-backed findings. Use for default, detailed, or repeat reviews and optional code-owner suggestions. Use run-e2e instead to execute E2E suites.
---

# Review AFD Plugin Pull Requests

Review like a maintainer: direct, selective, and focused on issues CI does not
prove. Prefer a few high-confidence findings over exhaustive commentary. Zero
findings is a valid result.

## Quality contract and severity

Every finding must be:

- **Correct:** prove a reachable failure or contract breach, not a suspicion.
- **Prioritized:** lead with merge blockers and high-impact defects.
- **Actionable:** state the smallest safe fix direction.
- **Evidence-based:** cite `path:line`, call paths, tests, docs, CI, or measurements.
- **Concise:** no praise sandwich, audit templates, or repeated summaries.

Do not report unrelated backlog, style pre-commit already enforces (ruff,
format, mypy, typos, SPDX, markdownlint, shellcheck, `check-docs`, DCO), or
missing tests that would not protect changed behavior.

| Tier | Criteria | Merge effect |
| --- | --- | --- |
| **P0** | Security exposure, data corruption, unusable plugin/engine start, patch silently changing non-AFD upstream behavior. | Block merge. |
| **P1** | Reachable runtime failure, wrong output, unproved GPU/NPU twin divergence, patch-contract violation breaking upgrade comparability, broken `normative` design invariant (`INDEX-INV-*`, `ENTRY-INV-*`, `CFG-INV-*`, `E2E-INV-*`), missing or relabeled blocking evidence (perf, NPU, or hardware-qualification claim; required model-addition piece). | Block merge until fixed or waived by an owner. |
| **P2** | Concrete future failure mode, unenforced contract drift, missing or stale test/doc update for changed behavior (including SSOT duplication or uncleaned obsolete docs), stale `.agents/skills/**` instructions. | Non-blocking; do not inflate. |

Everything else is a question for the author, not a finding. Deduplicate by root
cause even when it surfaces at several `path:line` sites.

## Canonical sources (read from the frozen head)

Do not rely on memory or duplicate repo facts here. Always read the authoritative
files from the reviewed snapshot:

| Topic | Authoritative source in reviewed head |
| --- | --- |
| Module ownership, path routing, `status` (`normative` vs `draft`), `validation_paths`, `upstream_refs` | [`docs/design/module/index.md`](../../../docs/design/module/index.md) and matched `docs/design/module/*.md` / `docs/design/npu/*.md` |
| Code style, patch contract, test conventions, doc-update rules | [`AGENTS.md`](../../../AGENTS.md) |
| Test quality, seams, fakes, and lifecycle | [`docs/UT_MAINTENANCE.md`](../../../docs/UT_MAINTENANCE.md) |
| Pins, supported matrix, config/env, recipes | [`docs/README.md#source-of-truth`](../../../docs/README.md#source-of-truth) |
| Version pin coherence | `afd_plugin/compat/vllm.py` (`TARGET_VLLM_VERSION`), `pyproject.toml`, `docker/Dockerfile.ci` (`VLLM_BASE_TAG` + assertion), [`docs/installation.md`](../../../docs/installation.md), design `upstream_refs` |
| Code owners | [`.github/CODEOWNERS`](../../../.github/CODEOWNERS) and matched design-page `owners` |
| CI coverage and skip rules | `.buildkite/` pipelines and `.buildkite/common/scripts/skip_ci.py` |

## References

- [`references/execution-and-safety.md`](references/execution-and-safety.md) —
  read on every review: snapshot freezing, fork trust/sandbox boundary,
  validation ladder, and re-review delta rules.
- [`references/evidence-checks.md`](references/evidence-checks.md) — read
  conditionally when a PR makes performance/accuracy claims, adds a model
  family, or asks to identify/request code-owner reviewers.

## Workflow

### 1. Freeze the snapshot and report status

Accept `vllm-project/afd-plugin`, its forks, and local checkouts; use another
skill for unrelated repositories. Pin base and head SHAs (or full local
worktree state) per
[`references/execution-and-safety.md`](references/execution-and-safety.md).
Within 60 seconds, send the host-only status update (pinned head, base, CI,
mergeability, preliminary findings) before deep source inspection. Never run
untrusted fork code, imports, tests, builds, or hooks on the reviewer host.

### 2. Build the diff census and route via frozen design docs

Group changed files into production code, tests, docs, config/recipes, build/CI,
`.agents/skills/**`, and vendored artifacts (`afd_plugin/connectors/npu/bin/**`).
Compare PR title/body claims against the live diff; flag unrelated scope or
unexplained generated files.

Route every changed production path through the frozen head's
[`docs/design/module/index.md#production-path-routing`](../../../docs/design/module/index.md#production-path-routing)
and read the owning module design page plus any linked `docs/design/npu/*.md`
deep dive:

- Check `status`, `owners`, `primary_code_paths`, `depends_on`,
  `validation_paths`, and `upstream_refs` on the frozen head (never import a
  newer branch's design page onto an older release branch).
- Enforce `normative` invariants (`INDEX-INV-*`, `ENTRY-INV-*`, `CFG-INV-*`,
  `E2E-INV-*`) as blockers. Treat `draft` module rules as questions unless
  current code, tests, or `AGENTS.md` enforce them.
- Flag a new shipped production file with no design-doc owner, a shared boundary
  importing back into a role implementation, or live code/doc drift in the
  touched area.

### 3. Trace live behavior and check AFD redlines

Trace changed behavior from ingress to teardown across live callers and sibling
implementations:

```text
--additional-config {"afd": ...} -> parse/validate AFDConfig
  -> platform/worker selection -> role worker/runner startup
  -> connector handshake -> attention<->FFN transfer
  -> role-split forward -> output -> shutdown/teardown
```

Check these AFD-specific failure classes whenever applicable:

- **ModelRunnerV2-only:** Attention runs native MRV2 and FFN stays
  connector-driven. The upstream selector was removed. Check that neither
  role reads it or requires `VLLM_USE_V2_MODEL_RUNNER=1`.
- **AFD-off transparency & patch contract:** non-AFD requests must preserve
  pinned upstream behavior unchanged. Every patch — under `afd_plugin/compat/**`
  and patched methods under `afd_plugin/v1/worker/**` — must follow
  [`AGENTS.md#patching-requirement`](../../../AGENTS.md#patching-requirement)
  (upstream copy with `# ### PATCH START/END` markers, identical signature,
  `# Upstream source:`, `Patch reason:`, `Patch functionality:`, documented
  `_original_*` exceptions) and carry a row in
  `tests/unit/compat/patches/test_signatures.py`.
- **Pin coherence:** moving `TARGET_VLLM_VERSION` or upstream refs requires
  updating the version gate, `pyproject.toml`, `docker/Dockerfile.ci`
  (`VLLM_BASE_TAG` + assertion), installation/support docs, and design
  `upstream_refs` together.
- **Platform & sibling parity:** check GPU vs NPU twins and sync vs
  async/standalone FFN (`ffn_faas`) paths unless the change is provably
  platform-neutral.
- **CPU-safe imports:** importing `afd_plugin` or collecting CPU unit tests must
  not import `torch`, `torch_npu`, or vLLM runtime at module top level; keep
  runtime exports lazy and guard test imports with `pytest.importorskip` before
  importing the guarded module.
- **Direct upstream access & minimal state:** access vLLM / vLLM-Ascend
  attributes directly (avoid `getattr`/`hasattr` guards that mask upstream
  breakage), avoid new mutable globals or `Any`/`object` parameters, and fail
  fast on unsupported config/weight/mode combinations instead of silent
  fallbacks.
- **Graph, concurrency, and teardown safety:** preserve capture/replay parity
  (do not weaken capture-drift assertions), bounded ubatch/async state machines
  on abort/timeout, and cross-role shutdown without hangs. Treat documented
  pre-existing limitations (for example NPU Async CAM cleanup) as context, never
  as license to hide regressions.
- **E2E gate integrity & CI blind spots:** never weaken or skip a blocking E2E
  gate ([`docs/design/module/e2e_testing.md`](../../../docs/design/module/e2e_testing.md)
  is `normative`). Check `.buildkite/common/scripts/skip_ci.py` before treating
  green CI as code evidence (docs-only and skip-mark-only diffs suppress default
  CI). NPU has no in-repo CI: require author/manual evidence per
  [`tests/npu/README.md`](../../../tests/npu/README.md) and never simulate
  device evidence.
- **Vendored binaries & skill drift:** additions under
  `afd_plugin/connectors/npu/bin/**` are pre-commit-excluded and require source,
  version, and CANN justification. Changes affecting commands, pins, paths, or
  gates must keep `.agents/skills/**` accurate.
- **Subtraction pass:** when a diff adds helpers, fallbacks, compatibility
  branches, or abstractions, check whether each can be deleted, merged, moved,
  or inlined.

### 4. Review tests, docs, and special claims

- **Tests** ([`AGENTS.md#test-conventions`](../../../AGENTS.md#test-conventions),
  [`docs/UT_MAINTENANCE.md`](../../../docs/UT_MAINTENANCE.md)): assert seams
  rather than private internals, keep shared fakes in `tests/unit/fakes/`, and
  forbid substring assertions against `afd_plugin/**/*.py`.
- **Documentation**
  ([`AGENTS.md#documentation-conventions`](../../../AGENTS.md#documentation-conventions),
  [`docs/README.md#source-of-truth`](../../../docs/README.md#source-of-truth)):
  focus on semantic doc contracts that `check_docs.py` does not catch:
  - **Same-PR coverage:** user-facing changes (config keys, env vars,
    connectors, models, execution modes, recipes) and E2E gate changes update
    the owning canonical docs (`docs/configuration.md`, `docs/support.md`,
    connector/service guides, `recipe/` READMEs,
    `docs/design/module/e2e_testing.md`, `tests/e2e/README.md`) in the same PR.
  - **SSOT, no duplication:** new or edited guides link to canonical owners
    instead of duplicating overlapping support matrices, version pins, or
    env-var defaults.
  - **Obsolete & stale cleanup:** removing a feature, flag, or backend deletes
    its obsolete docs and temporary migration notes in the same PR; code
    changes that invalidate prose, examples, file paths, symbol names, limits,
    or skills fix or delete stale references across `docs/`, `recipe/`,
    `tests/`, `csrc/`, `README.md`, and `.agents/skills/` rather than deferring
    drift.
  - **Qualification honesty:** keep configuration acceptance separate from
    hardware qualification — never treat CPU unit tests as GPU/NPU hardware
    support, and never relabel historical validation records (version, commit,
    or hardware scope) for a newer target.

Load [`references/evidence-checks.md`](references/evidence-checks.md) when the
PR makes performance/accuracy claims or adds a model family.

### 5. Verify within the trust boundary

Run the narrowest meaningful validation on a trusted frozen snapshot per
[`references/execution-and-safety.md`](references/execution-and-safety.md)
(import preflight → targeted CPU unit tests / `check_docs.py` → targeted device
tests only when hardware and trust allow). Stop once every changed semantic path
has a supported finding or explicit no-issue conclusion. Re-verify the head SHA
and snapshot fingerprint before delivery; if either moved, mark the review stale
and restart from the new snapshot.

### 6. Deliver read-only findings

Start with one clear verdict line, reviewed revisions, and material validation
gaps:

```text
PR review verdict — PASS (or DO NOT PASS)
Reviewed base <base_sha> and head <head_sha>.
Validation: <checks run or CI/manual evidence verified; explicit GPU/NPU gaps>.
```

List findings first, ordered `P0` → `P1` → `P2`:

```text
[P1] Short imperative title — path/to/file.py:<line>
<Trigger or call path>. <Current behavior and impact>. <Smallest fix direction>.
```

Calibrate to roughly 1–5 short findings (calibration, not a quota). Zero
findings is valid — state that directly and name remaining validation gaps.

Keep the review **read-only by default**: do not submit GitHub `APPROVE`,
`COMMENT`, or `REQUEST_CHANGES`, add labels, request reviewers, edit code, or
push commits unless the user explicitly authorizes that write action. When the
user asks to identify or request owner reviewers, follow
[`references/evidence-checks.md#reviewer-requests`](references/evidence-checks.md#reviewer-requests).

## Related skills

- `run-e2e` — run GPU/NPU E2E gates when active hardware evidence is needed.
- `adapt-model` — author workflow for adding a new model family.
- `upgrade-gpu-version` / `upgrade-npu` / `maintain-vllm-main` — pinned-ref and
  rolling upstream upgrade workflows.
- `upgrade-layered-gmm-ops` — replaying A3 layered GMM changes onto ops-transformer.
- `deploy-afd-k8s` / `run-vllm-bench-k8s` / `deploy-dsv4-flash-async` — recipe
  deployment and benchmark workflows.

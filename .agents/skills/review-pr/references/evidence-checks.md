# Conditional Evidence Checks and Reviewer Requests

Load this reference only when the PR makes performance or accuracy claims, adds
a model family, or asks to identify/request code-owner reviewers.

## Performance and accuracy claims

Apply to `[PERF]` PRs and changes claiming latency, throughput, memory, or
accuracy improvements (including kernel, graph, DBO/ubatching, scheduling, and
routing changes).

### Comparable A/B bar

Accept a claim only when base and head runs hold constant:

- Hardware pool and placement (GPU CI presets or documented NPU environment per
  [`tests/npu/README.md`](../../../../tests/npu/README.md)).
- Container image and pinned runtime revisions (vLLM / vLLM-Ascend commits).
- Workload, dataset, batch mix, and concurrency (for example
  `tools/benchmarks/decode_bench.py`, `tools/benchmarks/request_generator.sh`,
  or the named E2E/GSM8K scenario).
- Execution mode and topology (graph/eager, DBO on/off, ubatching, FFN path,
  rank layout, colocation vs disaggregation).
- Warmup, repetitions, and metric definition (mean vs median, percentiles; do
  not pool or interpolate samples where the harness preserves raw runs).

### Attribution and evidence checks

- **One claim, one comparison:** PRs combining multiple optimizations need
  per-mechanism measurements or staged ablations.
- **No stale-pin carryover:** numbers measured on an older vLLM / vLLM-Ascend
  pin do not validate a change on the current pin.
- **No CPU substitution:** unit tests never substantiate device performance or
  NPU behavior claims.
- An unproven performance claim on a hot path is a **P1** finding (missing
  blocking evidence) naming the exact comparison owed.

## Model-family additions

Apply when adding a new model family, role wrapper, registration, or NPU/GPU
model variant. The author-side workflow is the `adapt-model` skill; this is the
reviewer's completeness bar.

### Required code and contracts

- **Role wrappers:** Attention and FFN role classes (or an explicit rationale
  when one side uses a remote proxy only), constructing only role-required
  components.
- **Registration:** explicit entries in `register_afd()` frozen maps, resolving
  GPU vs NPU variant at registration time (not inside forward); non-AFD workers
  must still resolve to the native vLLM model class.
- **Weight-role filtering:** `_checkpoint_weight_roles` verified against the
  full checkpoint weight list (gates, experts, embeddings, LM head) so no role
  loads unused weights or drops needed ones.
- **Patch and config fidelity:** copied upstream model code follows
  [`AGENTS.md#patching-requirement`](../../../../AGENTS.md#patching-requirement);
  upstream model config attributes are accessed directly without `getattr`/
  `hasattr` masks.
- **Explicit support boundaries:** document supported connectors, quantization,
  graph/DBO modes, and topologies; unsupported combinations must fail fast at
  startup instead of silently degrading.

### Required PR evidence

- CPU-safe unit tests under `tests/unit/model_executor/` covering role
  construction, proxy fidelity, and weight filtering (and registered under
  `validation_paths` in
  [`docs/design/module/model_integration.md`](../../../../docs/design/module/model_integration.md)).
- E2E suite/cases under `tests/e2e/models/<family>/` satisfying the normative
  invariants in
  [`docs/design/module/e2e_testing.md`](../../../../docs/design/module/e2e_testing.md)
  (including device-count bounds and no-skip rules).
- Working launch recipe under `recipe/` consistent with the user guides.
- Documentation updates in
  [`docs/design/module/model_integration.md`](../../../../docs/design/module/model_integration.md)
  and [`docs/support.md`](../../../../docs/support.md) (plus manual NPU evidence
  per [`tests/npu/README.md`](../../../../tests/npu/README.md) if NPU support is
  claimed).

A new model family missing any required piece is a **P1** finding naming the
exact missing item and smallest way to complete it.

## Reviewer requests

Use only when the user asks to identify, suggest, request, or ping reviewers.

1. Read [`.github/CODEOWNERS`](../../../../.github/CODEOWNERS) and the matched
   `docs/design/module/*.md` `owners` frontmatter on the **frozen head** (never
   rely on memorized handles). Prefer design-page `owners` for contract
   ownership and `CODEOWNERS` for path ownership; report any disagreement.
2. Propose 1–3 focused reviewers with an explicit contract rationale (never a
   bare "PTAL").
3. Check existing PR reviews and pending requests first to avoid duplicates.
4. **Authorization gate:** identifying or suggesting reviewers is read-only.
   Running `gh pr edit --add-reviewer` or posting an `@mention` comment changes
   external state and requires explicit user authorization; when authorized,
   recheck `head_sha`, prefer the reviewer-request UI over a comment, and post
   at most one consolidated comment if mentioning.

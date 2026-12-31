# Upgrade Documentation Refresh

Use this guide only after required hardware validation gates pass. Every
support claim must match the frozen validation ledger; never document intended
or CPU-only support as hardware-validated. Keep GPU and NPU claims strictly
independent, and follow the ownership map in
[`docs/README.md#source-of-truth`](../../../../docs/README.md#source-of-truth).

## 1. Evidence ledger & claim levels

Freeze one ledger before editing docs: AFD revision/version; current and target
upstream full SHAs; full software/hardware stack and native-build/ABI smoke
status; validated cells (model, quantization, connector, topology, eager/graph,
DBO/uBatch, profiling, commands, counts, accuracy metrics, skips, cleanup).
Mark any unverified field `not verified`.

Use explicit claim levels:

- **hardware validated:** exact documented cell passed on target GPU or NPU;
- **target-native control validated:** target runtime ran without AFD;
- **CPU / unit validated:** static, import, packaging, or unit tests only;
- **implemented, validation pending:** code exists without target hardware runs;
- **shared-code only:** common code changed, this backend was not exercised;
- **unsupported / not evaluated:** deliberately excluded or outside the matrix.

Command-line acceptance alone is not validation; confirm logs, counters, or
traces prove the path executed.

## 2. Public runtime, connector, and recipe docs

Review and keep consistent:

- **`docs/installation.md`, `docs/support.md`, `docs/configuration.md`,
  `README.md`, `docs/README.md`:** exact target pins/commits, stack
  prerequisites, build flags (`SOC_VERSION`, `AFD_BUILD_ASCEND_OPS`,
  `AFD_BUILD_GPU_ASYNC_OPS`), package extras (`vllm`, `afdep`),
  connector/model/graph/DBO/parallelism matrix, known validation/shutdown
  limits, and working links.
- **`afd_plugin/connectors/README.md`:** keep connector inventory and status
  aligned with `docs/support.md` and backend guides.
- **Backend user guides** (see [`gpu-backend.md`](gpu-backend.md) /
  [`npu-backend.md`](npu-backend.md) for the exact list): verify topology,
  config schema, `connector_extra_config`, graph/DBO, launch order, health
  checks, teardown, and limitations. Do not leave an unvalidated warning
  contradicting a verified claim in the same guide.
- **`recipe/README.md` and target `recipe/<gpu|npu>/**`:** inspect both READMEs
  and shell/Python scripts for removed flags, env vars, topology, and actual
  run status. Label shortened snippets as fragments. Never silently modernize a
  historical recipe while keeping old benchmark numbers attached.

## 3. Design, native-build, and contributor docs

Rebuild the patch inventory from source search and exact target source, then
audit **all** module design docs and matching NPU design docs:

| Document | Required review |
| --- | --- |
| `docs/design/module/index.md` | `upstream_refs`, `verified_platform_refs`, ownership table, links |
| `docs/design/module/plugin_boundary.md` | Registration/patch order, worker selection, config/aliases, env vars |
| `docs/design/module/attention_runtime.md` | Attention lifecycle, MRV2 boundary, KV/scheduler, graph, ubatching |
| `docs/design/module/ffn_runtime.md` | FFN worker/runner/faas lifecycle, connector loops, graph, shutdown |
| `docs/design/module/connector_contracts.md` | Configuration, transports, payloads, topology, lifecycle, teardown |
| `docs/design/module/model_integration.md` | Registrations, role wrappers, gate/expert ownership, weights |
| `docs/design/module/execution_platforms.md` | Platform setup, CUDA/ACL Graph, DBO/uBatch, profiling, `csrc/` builds |
| `docs/design/module/compatibility_and_patches.md` | Exact patch symbols/signatures, reasons, tests, removal/upstream plans |
| `docs/design/module/e2e_testing.md` | Gate matrix, case IDs, sample/device bounds, accuracy/probe contracts |
| `docs/design/npu/*.md` (NPU) | Async FFN and routed CAM operator design contracts |

Update `upstream_refs`, `verified_platform_refs`, `validation_paths`, and
`last_reviewed` only after verifying each document's body.

Also audit:

- **Native builds & packaging:** `csrc/gpu/README.md`, `csrc/npu/README.md`,
  `setup.py`, `pyproject.toml`, `uv.lock`, `MANIFEST.in`, `docker/Dockerfile.ci`,
  and `.buildkite/cuda/*.yml`.
- **Contributor templates:** `.github/ISSUE_TEMPLATE/{100-bug-report,200-feature-request}.yml`
  and `.github/PULL_REQUEST_TEMPLATE.md` (exact pin / backend-scoped evidence
  requirements).
- **Agent skills:** `.agents/skills/**` (ensure no stale pin, case list, or
  obsolete flag remains).
- **Generated/visual artifacts:** regenerate any tracked generated output via
  its documented generator; update architecture/DBO diagrams only if flow or
  ownership changed.

## 4. Historical artifacts

Preserve old RFCs, release-branch notes, and older benchmark results in their
original version context. Add a clear historical label and link to
`docs/support.md` rather than rewriting old measurements onto the new target.
Mark obsolete active proposals `superseded`.

## 5. Consistency audit

Search the whole repo for the previous version, removed symbols/flags, and
conflicting support language, classify every hit (`current`, `historical`,
`stale`, `generated`, or `other-backend`), and run the automated doc checks:

```bash
rg -n '<old-vllm-version>|<old-ascend-or-cuda-ref>|<removed-symbol>' \
  README.md docs recipe tests .github .agents afd_plugin csrc docker pyproject.toml setup.py
rg -n 'validated|verified|supported|unsupported|unvalidated|experimental' \
  README.md docs recipe afd_plugin/connectors/README.md
python tools/pre_commit/check_docs.py
python -m pytest -q tests/unit/package/test_docs_contracts.py
git diff --check
```

## 6. Completion record

Record in the final report: files reviewed/changed, exact evidence per updated
claim, intentionally preserved historical files, regenerated artifacts,
consistency-search and `check_docs.py` outcomes, and focused signed-off doc
commit SHA(s). The gate passes only when pins, support claims, runnable
examples, design docs, and CI/package metadata all agree.

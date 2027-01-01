# NPU Backend Upgrade Delta (Ascend)

Read alongside [`../SKILL.md`](../SKILL.md) whenever upgrading the AFD
**NPU / Ascend** backend.

## Phase 0 — Identity and four-revision pairing

- **Immutable revisions (4):** `current_vllm`, `current_vllm_ascend`,
  `target_vllm`, and `target_vllm_ascend` (all resolved to full SHAs). Require
  both target refs and both local source repositories from the user.
- **Current-ref discovery order:**
  1. `pyproject.toml`, `uv.lock`, and package pins in AFD;
  2. `afd_plugin/compat/vllm.py`, patch annotations, `docs/installation.md`,
     `docs/support.md`, NPU guides, recipes, and `docs/design/module/index.md`;
  3. current vLLM-Ascend's `.github/vllm-main-verified.commit` or
     `.github/vllm-release-tag.commit` (or `VLLM_TAG` / `VLLM_COMMIT` in its
     `Dockerfile` / `Dockerfile.a5` for older or A5 builds);
  4. installed packages / adjacent checkouts (corroboration only — Ascend
     distribution labels can lag behind the actual commit pair).
- **Pairing check:** verify the target vLLM + vLLM-Ascend pair against
  vLLM-Ascend's commit locks/Dockerfile and full stack tuple before any edits:

```bash
git -C <vllm-ascend> show <ascend-ref>:.github/vllm-main-verified.commit
git -C <vllm-ascend> show <ascend-ref>:.github/vllm-release-tag.commit
git -C <vllm-ascend> show <ascend-ref>:Dockerfile
```

- **Required software/hardware tuple:** Python; PyTorch and C++11/operator ABI;
  `torch_npu`; CANN; Triton Ascend; CAM / OPP / driver versions; container
  image; Ascend SoC (`910c`/`ascend910_93` vs `950`/`ascend950`), device
  count/allocation (check contiguous vs noncontiguous), runner generation, and
  model/quantization paths.

## Phase 1 — NPU inventory surfaces

Use source search to inventory:

- `afd_plugin/compat/patches/npu/**` and shared `compat/patches/**`;
- `afd_plugin/compat/npu/**` (deferred patch init, runtime config, feature
  validation, routing IDs, Ascend ops loading);
- `afd_plugin/model_executor/models/npu/**` and shared model wrappers (role
  construction, native factory binding, forward, weight loading, DSpark, V4.1);
- `afd_plugin/v1/worker/npu/**`, `afd_plugin/ffn_faas/platforms/**`, and shared
  workers/runners (forward context, Attention metadata, ACL/NPU Graph,
  `ModelAclGraphManager`, DBO/uBatch, PCP, scheduler/sampler/speculative decode,
  device selection);
- `afd_plugin/connectors/npu/**` (`camp2p`, `async_cam`, `async_cam_runtime`,
  `async_mega`), topology/rank/device mapping;
- `csrc/npu/**` (`AFD_BUILD_ASCEND_OPS`, `SOC_VERSION`,
  `operator_registry.json`, `setup.py`);
- shared files whose changes may affect GPU (record without claiming GPU
  validation).

```bash
rg -n '^(from|import) (vllm|vllm_ascend)' afd_plugin tests
rg -n 'PATCH START|PATCH END|Upstream source|Upstream:' afd_plugin tests
rg -n 'TARGET_VLLM_VERSION|vllm[-_ ]ascend|VLLM_TAG|VLLM_COMMIT|CANN|torch_npu' \
  pyproject.toml uv.lock README.md docs recipe .github afd_plugin tests
rg -n 'NPUWorker|NPUModelRunner|ModelAclGraphManager|forward_context|ACLGraph|ubatch|DBO|PCP|CAM' \
  afd_plugin tests
```

## Phases 6–9 — Native ops, control, E2E, and accuracy

- **Native ops & static gate (Phase 6):** rebuild plugin-owned Ascend ops
  (`AFD_BUILD_ASCEND_OPS=1` + target `SOC_VERSION`), verify changed device
  binaries as well as Python source, and run the applicable connector loader
  checks (`ensure_afd_ascend_ops_loaded()` covers CAMP2P only; also run
  `ensure_afd_async_ops_available()` for 910C Async CAM, and
  `ensure_mega_ops_available()` plus verifying `AFD_CUST_OPAPI_LIB_PATH`
  resolves to `libafd_cust_opapi.so` for A5 Mega per
  [`docs/installation.md`](../../../../docs/installation.md#ascend-npu-installation)).
  Run `pytest tests/unit/compat/patches/test_signatures.py` on Ascend alongside
  the CPU unit suite (`tests/unit` + CPU-safe `tests/npu` harnesses).
- **Native NPU control (Phase 7):** prove exact target vLLM + vLLM-Ascend
  serves a real eager NPU request with AFD disabled; separate native runtime,
  CANN/ATB/HCCL, and operator-package failures from AFD issues.
- **Basic E2E (Phase 8):** follow [`../../run-e2e/SKILL.md`](../../run-e2e/SKILL.md).
  Collect with `AFD_E2E_BACKEND=npu`, and compare explicit model node IDs and
  standalone CLI scenarios against
  [the E2E inventory](../../../../tests/e2e/README.md) — marker selection alone
  can miss the backend-selected V2-Lite entry and CLI cases. Run applicable
  device suites per [`tests/npu/README.md`](../../../../tests/npu/README.md).
  Distinguish request completion, output accuracy, actual path execution,
  graceful exit, physical cleanup, and scheduler release.
- **Accuracy (Phase 9):** run all applicable NPU accuracy cases (eager and
  graph) with `export AFD_GSM8K_LIMIT=all` and verify full-dataset execution
  (1,319 examples per case; unsetting `AFD_GSM8K_LIMIT` selects case defaults,
  which are smoke/diagnostic only).

## Phase 10 — NPU documentation targets

In addition to shared docs in `documentation-refresh.md`, reconcile:

- `docs/npu/CAM_P2P_CONNECTOR_USER_GUIDE.md`,
  `docs/npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md`,
  `docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md`,
  `docs/npu/STANDALONE_FFN_SERVICE.md`,
  `docs/npu/MEGA_QUALIFICATION.md`, and `docs/npu/TROUBLESHOOTING.md`;
- `docs/design/npu/*.md` and `csrc/npu/README.md`;
- `recipe/npu/**` and `tests/npu/README.md`.

# Distilled vLLM Upgrade Lessons (GPU & NPU)

Reusable failure patterns distilled from AFD upgrades across `v0.19.1` ->
`v0.36.0` (including v0.36 GPU/NPU PR
[#790](https://github.com/vllm-project/afd-plugin/pull/790), v0.34 GPU PR
[#617](https://github.com/vllm-project/afd-plugin/pull/617), and v0.34 A3 PR
[#651](https://github.com/vllm-project/afd-plugin/pull/651)). Treat every item
as a **hypothesis to verify** against the exact target source, never as a
target-version rule.

Update this file after completed upgrades with **only** net-new reusable
patterns; retire obsolete items instead of appending unbounded per-version
files. Link upgrade PRs/commits for version-specific logs.

## Architecture and patch discipline

- **Inventory beyond `compat/patches/`:** copied/patched methods also live in
  `afd_plugin/v1/worker/**` and `afd_plugin/model_executor/**`. Audit
  signatures, defaults, decorators, and **return annotations** against the
  exact concrete target class (`ModelAclGraphManager` on NPU, not its CUDA
  parent) via `tests/unit/compat/patches/test_signatures.py`.
- **Keep module-level engine patches as marked copies:** `run_engine_core`,
  `launch_core_engines`, and `EngineCore.shutdown` must not use wrappers that
  temporarily rebind vLLM module globals across engines in the same process.
  Keep `NO_OP_KV_CONNECTOR` on FFN runners (multi-rank FFN polls `kv_connector`
  before RPCs; single-rank FFN hides the omission).
- **Guard config & init lifecycles:** `VllmConfig.__post_init__` re-runs after
  engine handshake (do not break FFN step budgets); select
  `dispatch-combine-overlap` for AFD DBO; preserve `all2all_backend` per
  backend — GPU resolves `auto` to `allgather_reducescatter` without restoring
  `auto` (`afd_plugin/compat/patches/config_validation.py`), whereas Ascend
  preserves native SP (`use_sequence_parallel_moe` / FlashComm) and sets
  `flashinfer_all2allv` only for non-SP workers
  (`afd_plugin/compat/npu/runtime_config.py`). Test late imports and DP class
  visibility in spawned processes (avoid subclassing a temporary `partial`).
- **Verify why an API changed & keep new seams justified:** prove existing
  connector/metadata paths cannot express an invariant before adding a new
  public protocol. When a patch owner moves (e.g., layer -> quant method),
  recheck config-context lifetime and delay device buffer allocation until
  apply; test plugin/factory import order, not only symbol imports.

## Cross-backend and topology traps

- **Device-gate shared adapters:** GPU fixes on shared paths (e.g., CUDA V4
  alignment, `UBatchRunner.prepare` kwargs) can be hit by NPU when backends
  diverge. Gate by device and test both backends with strict test doubles.
- **Test asymmetric & multi-rank topologies early:** 1A1F/2A2F hides asymmetric
  fan-in metadata bugs (e.g., 4A2F), and single-rank FFN hides multi-rank
  `kv_connector` polling. Always include multi-rank FFN and DBO early.
- **Rank is not always physical device:** visible-device remapping and
  noncontiguous allocations break `rank == device_id` assumptions.

## GPU-specific traps

- **SimpleNamespace hides removed upstream config fields:** diff every vLLM
  config attribute AFD reads against target config classes and every recipe
  flag against target CLI parsers (catches removed fields like
  `mamba_cache_mode` before allocating GPUs).
- **Check launcher interpreter & RDMA setup:** container `vllm` binaries can
  use system Python and miss a venv-installed AFD plugin (passing silently as
  native vLLM — verify AFD loaded in logs). Cross-node DeepEP requires RDMA
  network attachments (`NCCL_IB_HCA` pinned to a shared rail) and stopping all
  pods / freeing rendezvous ports before reruns.
- **Workspaces, native builds, and harness knobs:** pre-reserve V4 per-lane
  workspaces before profiling; check `afdEP-comm` C++20 / `-lcuda` stub linking
  and cold M2N warmup timeouts (`afd_process_group_timeout_s`); set
  `OPENBLAS_NUM_THREADS` when `lm-eval` fails spawning threads on high-core
  hosts; watch prompt/chat-template sensitivity (in the v0.36 Gemma 4
  experiment, plain completions scored 0.43–0.50 vs 0.97 with its chat template
  without AFD).

## NPU-specific traps

- **Header order, native libraries, and environment:** check CANN/MC2 SDK
  include precedence first (e.g., `common/moe/` vs OpBase headers), isolate
  custom `op_api` paths from built-in references, preserve CANN `PYTHONPATH`
  (`import acl`), and verify rebuilt device binaries alongside Python code.
- **Never assume GPU fixes apply to NPU:** CUDA receive-cancellation and V4
  FlashMLA/CuTeDSL fixes do not cover Ascend DSA/CANN/CAM boundaries; verify
  W8A8 scales survive quantization finalization and A5 CLI entry points do not
  inherit A3 settings (e.g., indexer `int8` vs `fp8`).
- **Separate six completion signals & drain order:** distinguish (1) request
  completion, (2) output accuracy, (3) actual graph/DBO replay, (4) graceful
  exit (API reply can precede Attention drain while idle FFN kernels keep
  polling), (5) physical device/port cleanup, and (6) scheduler release.
- **Full GSM8K scope:** `export AFD_GSM8K_LIMIT=all` runs all 1,319 examples;
  unsetting it falls back to case defaults (smoke only). Confirm sample-hash
  checks match `lm-eval`'s exact JSON serialization.
- **v0.36 regression checkpoints to re-verify on upgrades:**
  - `RoutedScaleMode` routed scaling placement (`afd_plugin/model_executor/models/deepseek_v2.py`);
  - Ascend config validation before cache reuse and loaded-alias rebinding (`afd_plugin/compat/patches/npu/ascend_config.py`);
  - external routing rejecting fused MC2 (`afd_plugin/model_executor/models/npu/deepseek_v4_external_routing_moe.py`);
  - Mega draining Attention before signaling FFN stop (`afd_plugin/connectors/npu/async_mega/connector.py`, `tests/unit/connectors/npu/async_mega/test_connector.py`).

## Validation and process hygiene

- **Run native control first:** prove target runtime serves eagerly without AFD
  before debugging AFD parity (e.g., native DSV4 DBO alignment bugs).
- **Flags do not prove execution:** verify real graph replay, two-stage DBO,
  and AFD loading in logs; run the full CPU suite after fixture changes to
  catch module-reload/decorator leakage; preserve raw failing logs and rerun
  earlier gates after fixes.

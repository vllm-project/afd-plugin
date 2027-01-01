# GPU Backend Upgrade Delta (CUDA)

Read alongside [`../SKILL.md`](../SKILL.md) whenever upgrading the AFD
**GPU / CUDA** backend.

## Phase 0 — Identity and stack tuple

- **Immutable revisions (2):** `current_vllm` and `target_vllm` (full SHAs).
- **Current-ref discovery order:**
  1. `pyproject.toml`, `uv.lock`, and package metadata;
  2. `afd_plugin/compat/vllm.py` (`TARGET_VLLM_VERSION`), patch annotations,
     `docker/Dockerfile.ci`, `docs/installation.md`, `docs/support.md`, GPU
     guides, recipes, CI, and active upgrade RFC;
  3. installed packages / adjacent checkouts (corroboration only).
- **AFD base & mirrored version:** record the immutable pre-upgrade AFD base
  commit (from issue/RFC or branch ancestry) and target published/mirrored
  version policy (or `NOT_APPLICABLE` with evidence).
- **Required software/hardware tuple:** Python; PyTorch version, build CUDA,
  and C++11 ABI; vLLM package/build identity and native module path; CUDA
  toolkit/runtime, NVIDIA driver, `nvcc`, host compiler, NCCL, `afdep-comm` /
  NIXL / DeepGEMM; GPU model, compute capability, device count, interconnect /
  RDMA topology, scheduler reservation policy, runner generation, and model
  paths. Planning may mark unavailable hardware `UNKNOWN`; final validation
  must prove every effective value.

## Phase 1 — GPU inventory surfaces

Use source search to inventory:

- version pins (`afd_plugin/compat/vllm.py`, `pyproject.toml`,
  `docker/Dockerfile.ci`), plugin registration, CPU-safe imports, non-AFD
  isolation;
- compatibility patches under `afd_plugin/compat/patches/**` (excluding `npu/`)
  and copied methods in `afd_plugin/v1/worker/**` and `model_executor/**`;
- GPU Attention/FFN workers, MRV2 runners, `ffn_faas` GPU adapter, EngineCore
  (`NO_OP_KV_CONNECTOR` on multi-rank FFN, KV/scheduler ownership), startup,
  error propagation, shutdown;
- GPU connectors (`DeepEPM2NAFDConnector` across `afdep`, `nccl`, and
  `nixl_afd` transports; `GpuAsyncAFDConnector` under `async_nvshmem/`),
  payloads, process groups, rank mapping;
- CUDA Graph (`FULL_DECODE_ONLY`), DBO (`dispatch-combine-overlap`), `torch.compile`,
  TP/DP/EP/PP, profiling, warmup, quantization/FP8, sampling, memory accounting;
- native build surface: inspect `setup.py`, `pyproject.toml`, `csrc/gpu/**`
  (opt-in `_C_gpu_async` gated by `AFD_BUILD_GPU_ASYNC_OPS=1`);
- shared files whose changes may impact NPU (note NPU regression risk without
  claiming NPU validation).

```bash
rg -n '^(from|import) vllm' afd_plugin tests
rg -n 'PATCH START|PATCH END|Upstream source|Upstream:' afd_plugin tests
rg -n 'TARGET_VLLM_VERSION|VLLM_BASE_TAG|CUDA|NCCL|afdep|nixl' \
  pyproject.toml uv.lock docker README.md docs recipe .github afd_plugin tests
rg -n 'GPUModelRunner|gpu_worker|EngineCore|cudagraph|DBO|ubatch' \
  afd_plugin tests docs recipe
```

## Phases 6–9 — Native build/ABI, control, E2E, and accuracy

- **Native build & ABI evidence (Phase 6 — host/CPU only):** verify PyTorch
  build-CUDA and C++11 ABI match target vLLM's native modules. Do not rebuild
  vLLM when the repo requires an installed runtime unless build qualification
  is in scope. Build and import `afd_plugin._C_gpu_async`
  (`AFD_BUILD_GPU_ASYNC_OPS=1`) whenever GPU async/NVSHMEM coverage is in scope
  (`tests/gpu/test_async_gpu.py` asserts its presence for applicable NVSHMEM
  runs) or another compiled GPU extension is added; otherwise record the
  inspected `csrc/gpu/**` / `setup.py` opt-in status and `NOT_APPLICABLE`. Do
  not run GPU kernels in Phase 6. Also compare every vLLM config attribute AFD
  reads against target config classes and recipe flags against target CLI
  parsers (`SimpleNamespace` unit fakes can hide removed upstream fields).
- **Native GPU control (Phase 7 — reserved GPU required):** require an explicit
  GPU/scheduler reservation before running any device workload — never treat an
  idle-looking GPU as authorization. Run the smallest target-native kernel
  smoke proving execution on the recorded compute capability, run the smallest
  real `_C_gpu_async` operator smoke when that extension is in scope, and serve
  one real eager GPU request with AFD disabled matching the first AFD cell's
  model, checkpoint, runner generation, quantization, prompt, sampling, and
  comparable parallelism.
- **Basic E2E & accuracy (Phases 8–9):** delegate execution to
  [`../../run-e2e/SKILL.md`](../../run-e2e/SKILL.md) (`AFD_E2E_BACKEND=gpu`). Include
  a multi-rank FFN case and a DBO case early, verify AFD actually loaded in
  logs, and cover GPU feature, model, and `tests/gpu/` device suites before
  running every GPU accuracy case (eager and graph) with full dataset coverage
  (`AFD_GSM8K_LIMIT=all`, or no final dataset cap where applicable).

## Phase 10 — GPU documentation targets

In addition to shared docs in `documentation-refresh.md`, reconcile:

- `docker/Dockerfile.ci` (`VLLM_BASE_TAG` and installed-vLLM assertion);
- `docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md` and
  `docs/gpu/STANDALONE_FFN_SERVICE.md`;
- `csrc/gpu/README.md` (reflecting actual `_C_gpu_async` opt-in status);
- `recipe/gpu/**`, `tests/gpu/README.md`, and `.buildkite/cuda/*.yml`.

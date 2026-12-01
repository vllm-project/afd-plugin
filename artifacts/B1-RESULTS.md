# Gate B1: independent build + CPU-side verification of PR #676 head 64633c1

Worktree: work/afd-async-950-validation @ 64633c1d8562c2d13a8b483269788a1544bbc34e
Host: openEuler 24.03 SP3 x86_64, CANN 9.3.0 (/usr/local/Ascend/cann-9.3.0), python 3.12.13,
torch 2.10.0+cpu, torch_npu 2.10.0.post7.
Build cmd: SOC_VERSION=950 AFD_BUILD_ASCEND_OPS=1 python -m pip wheel --no-build-isolation --no-deps . -w dist
Build time: 2026-12-01 ~14:43-15:14 UTC (script build-logs/build_b1.sh, log build-logs/build_b1.log).

## Artifacts (SHA256 in B1-SHA256.md)
- dist/vllm_afd_plugin-0.34.0rc2.dev7+g64633c1d8-cp312-cp312-linux_x86_64.whl
  870d93591db8e17cfaaf0af7b07002c2ed382e871717449518909b2d8c4a41c8
- Wheel contains _C_ascend.so, _C_afd_async_mega.so, full OPP vendor tree
  (libafd_async_opapi.so, liboptiling.so, libcust_opsproto_rt2.0.so, 4 async kernel .o+.json,
  atten/mega/a2e-e2a kernels, op_impl sources incl. shared afd_async/{layout,impls,comm} headers).
- DeepEP owner (built for the B2 runtime dep, not part of the PR): deep_ep-1.0.0+25b5153
  from DeepEP-Ascend 25b5153e + deep_jit 65f51395,
  sha256 ed3654a132caa0bf8664e5eed93939964a4dab096b01b9e00882a4ee06021f48.
  Built with gcc-toolset-14 (C++20 <format>), cann shim for x86_64->aarch64 include paths
  (see deepep-src/build_deepep.sh). URMA runtime not needed until channel init on device.

## CPU-side verification (installed wheel, venv-py312)
1. Four-op schema registration (artifacts/B1-OPS-CHECK.txt): all 4 ops registered under
   torch.ops.afd_async_op_lib with exact arity 23/1, 28/3, 22/1, 24/5 and expected mutable
   alias annotations -> ALL_SCHEMA_OK. uses_afd_async_registered_buffers()=True.
2. Meta/CPU tests, run OUTSIDE the source checkout (work/agentb-runs/b1-verify):
   tests/npu/test_afd_async_meta_dispatch.py + _meta_combine.py + test_afd_async_experts.py
   -> 33 passed. (Running inside the worktree fails: pytest walks up to the worktree
   pyproject.toml, pythonpath=["."] shadows the installed wheel with the source tree that
   has no built .so. The bringup doc's "outside the source checkout" requirement is
   exactly this.)
3. tests/unit/package/test_afd_async_build.py (in worktree): 20 passed, incl.
   pinned-afd-async-git-blobs integrity vs upstream UMDK fee97356.
4. tests/npu/test_afd_async_harness.py: 17 passed.
5. Wheel/OPP version consistency: wheel 0.34.0rc2.dev7+g64633c1d8; OPP version.info
   custom_opp_compiler_version=9.3.0; kernel config dirs ascend950/*.

Gate B1: PASSED (build + extension load + schema + CPU tests + pinned sources intact).
Real-card B2/B3 pending NPU coordination (AGENT-A-REAL-CARD-DONE from Agent A).

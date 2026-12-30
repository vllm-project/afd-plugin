# AsyncMega source attribution

These notes cover the Ascend 950 Send, FFN and Recv operators, their
bindings and their direct tests. The original MIT notices remain with
the two imported components and are included in the wheel and source
distribution through [license-files](../../../pyproject.toml).

| Source | Reference revision | Original notice |
| --- | --- | --- |
| DeepGEMM-Ascend | [fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) | [mega_utils/LICENSE](mega_utils/LICENSE) |
| DeepJIT | [18fe520b](https://github.com/deepseek-ai/DeepJIT/tree/18fe520b0473fc45d32d2f0e86923da707de19ab), the submodule at that revision | [third_party/deep_jit/LICENSE](third_party/deep_jit/LICENSE) |

Both original notices include `Copyright (c) 2026 DeepSeek`. They cover
the upstream portions of adapted files as well as unchanged imports.
The Huawei MIT headers identify local additions and adaptations. The
[repository LICENSE](../../../LICENSE) includes the corresponding permission
notice. `Create` records the first AFD import or creation of the file.
`History` records the attribution update.

## Unchanged imports

These headers retain their upstream contents byte for byte.

- Under `mega_utils/include/deep_gemm/` the nine headers are `ascend.hpp`,
  `ascend/{copy,sync,tile_ptr}.hpp`, `common.hpp`, `layout/{mega_moe,sym_buffer}.hpp`,
  `scheduler/mega_moe.hpp` and `simd/mega_moe.hpp`. The original root was
  `deep_gemm/include/deep_gemm/`.
- Under `third_party/deep_jit/include/deep_jit/` the fourteen headers are
  `backend/ascend/{backend,device,driver}.hpp`, `cache/memory.hpp`,
  `python_api.hpp`, `runtime/config.hpp` and
  `utils/{command,env,filesystem,gil,json,lazy,parser,str}.hpp`.

## Adapted sources

The three directories `afd_async_atten_send_arch35`,
`afd_async_mega_ffn_arch35` and `afd_async_atten_recv_arch35` share the
following DeepGEMM-Ascend lineage. Commit
[433e3126](https://github.com/lqy16/afd-plugin/commit/433e3126)
records the renamed copies before the split.

| AsyncMega path within each operator | Original DeepGEMM-Ascend source |
| --- | --- |
| `op_api/*.hpp` | `csrc/apis/mega_moe.hpp` |
| `op_host/*.hpp` | `csrc/jit_kernels/mega_moe.hpp` |
| `op_kernel/arch35/*.hpp` | `deep_gemm/include/deep_gemm/mega_moe.hpp` |
| `op_kernel/arch35/comm/async_attn_send.hpp`, `async_mega_ffn.hpp` and `async_attn_recv.hpp` | `deep_gemm/include/deep_gemm/comm/mega_moe.hpp` |

Additional DeepGEMM-Ascend adaptations include the following files.

- `mega_utils/csrc/` retains the upstream paths for `apis/runtime.hpp`,
  `backends/{hccl,urma}.hpp` and `jit/jit.hpp`. The split buffer helpers
  in `apis/buffer.hpp` come from `csrc/apis/mega_moe.hpp`.
- `mega_utils/include/deep_gemm/comm/progress.hpp` extracts wait and
  progress helpers from `comm/mega_moe.hpp`. The adjacent `urma.hpp`
  adds completion error handling to the upstream URMA code.
- `csrc/npu/pybind/afd_async_mega/module.cpp` adapts `csrc/python_api.cpp`.
  In the [Python bindings](../../../afd_plugin/connectors/npu/async_mega/ops),
  `__init__.py` adapts package initialization. The three operator wrappers
  and `mega/weights.py` derive from `deep_gemm/mega/inference.py`.

The Send helper `op_kernel/arch35/comm/async_attn_send_bucket.hpp` adapts
[puxiaokun3721's dual_mte_bucket.patch](https://github.com/lqy16/afd-urma-a5-handoff/blob/55dc4a62844cb06087df28e79f449710cbcbe5ae/docs/megaffn-optimizations/mte/dual_mte_bucket.patch)
under the [source repository's Apache-2.0 license](https://github.com/lqy16/afd-urma-a5-handoff/blob/55dc4a62844cb06087df28e79f449710cbcbe5ae/LICENSE).
The Huawei MIT notice covers the local CP-aware inbox selection and
integration with the independent Dispatch and Combine transports.

Seven DeepJIT headers retain their original relative paths.
`backend/ascend/{kernel,options}.hpp`, `cache/disk.hpp`, `runtime/runtime.hpp`
and `utils/{exception,hash,uuid}.hpp` contain marked changes for offline
compilation, bundled fmt or optional libdwfl support.

## Local code and tests

- Local native code includes `mega_utils/csrc/apis/{async_common,async_mega}.hpp`
  and `mega_utils/include/deep_gemm/layout/{async_mega.hpp,async_capacity.hpp.in}`.
  The slot manager `mega/async_mega.py`, settings in `mega/options.py` and exports in
  `mega/__init__.py` are local to AsyncMega.
- The Huawei MIT headers on the four direct runners and reference helpers
  in `tests/npu/mega_{common,reference,precision,performance}.py` and the
  build test `tests/unit/package/test_mega_build_files.py` use the same
  format as the operator bindings. Their original AFD contributor attribution
  is retained in the repository LICENSE.
- The AFD framework, packaging and CMake integration, report and harness
  infrastructure, and repository checks keep their Apache-2.0 notices.

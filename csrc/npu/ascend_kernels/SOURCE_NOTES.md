# Mega source attribution

The three A5 operators are `afd_async_atten_send`, `afd_async_atten_recv`
and `afd_async_mega_ffn`. They combine CANN-derived computation code with
split-development protocol code and AFD integration. Their notices follow
these source boundaries.

## License and header boundaries

| Source category | Files | Notice |
| --- | --- | --- |
| CANN-derived host, tiling, computation and communication code | The three operator directories, except `op_api/` and `*_split_protocol.h`; `pybind/afd_async_mega/{aclnn_common.h,hccl_common.h,comm_context.cpp,atten_send.cpp,atten_recv.cpp,mega_ffn.cpp}` | Keep the original CANN notice verbatim. A separate UMDK-style MIT block covers the split/AFD adaptations and English-comment changes. Its `Note` explicitly identifies that scope. |
| Split protocol and host/device compatibility helpers | The five `mega_utils/*.h` files and the three `*_split_protocol.h` files | MIT for this newly written split-development code; remove the CANN labels previously assigned to these helpers. |
| Native API and module adapters | The six `op_api/aclnn_afd_async_*` declarations/forwarders and `pybind/afd_async_mega/module.cpp` | MIT for the split-operator ABI forwarding and module registration. These files contain the new adapters rather than imported computation implementations. |
| Direct operator tests | `tests/unit/connectors/npu/test_mega_sequence_ring.py`, `tests/unit/package/test_mega_build_files.py` | MIT headers with Huawei copyright, description, creation date, note and history; retain the repository's test contributor attribution. |
| AFD Python framework and build integration | Connector/model/runner code, remaining framework tests and build configuration | Existing Apache-2.0 notices remain in place. The CANN-derived schema/Meta adapter block in `compat/npu/ops.py` retains its scoped CANN notice. |

An appended MIT block covers the adaptations identified in that block; it
leaves the imported CANN code under its original notice. The CANN OSL v2
text remains in [`LICENSE-CANN`](LICENSE-CANN). The MIT permission text and
Huawei notices are included in the repository [`LICENSE`](../../../LICENSE).
Both license texts are distributed by the existing `license-files` entries.
Original CANN headers refer to a root `LICENSE`; `LICENSE-CANN` is the
location of that retained text in this repository.

The standard adaptation block contains `SPDX-License-Identifier: MIT`,
Huawei copyright, `Description`, `Create`, `Note` and `History`. For imported
files, `Create` records the first AFD import found in Git history; it does
not replace the original source's creation date. Each adaptation block has one
`History` entry dated 2026-11-30 for this upstream integration, including the
notice and English-comment cleanup. File-level `\brief` text is
merged into `Description`; detailed implementation and function documentation
remain beside the corresponding code.

`mega_utils` contains the five shared layer-selection, sequence-limit,
sequence-ring, MTE-window and host-compatibility headers. MC2 common, OpBase,
Blaze and Tensor API headers are consumed from the installed CANN SDK rather
than vendored here.

## Reference revisions

- Header format and source-boundary reference:
  [UMDK `cam_feature`](https://gitcode.com/openeuler/umdk/tree/cam_feature),
  revision `fee97356e28f9945b44ceb3372bac89f9332a515`.
  `src/cam/comm_operator/ascend_kernels/fused_deep_moe_arch35/op_kernel/fused_deep_moe.cpp`
  and `src/cam/comm_operator/pybind/fused_deep_moe.cpp` use MIT headers.
  The same branch retains a CANN notice in
  `fused_deep_moe_arch35/op_kernel/fused_deep_moe/gemm/block/block_mmad_mx_tla_with_callback.h`.
  `test/cam/afd_async_precision.py` provides the operator-test MIT example.
- Split-development source:
  [ops-transformer](https://gitcode.com/lqy16/ops-transformer), revision
  `b7dd23b2999cc5ea052ab92a033ba640395b6ee4`, under
  `mc2/megamoe_dispatch_send`, `mc2/megamoe_combine_recv` and
  `mc2/megamoe_fused_moe`. Commit `97c9a376d43c12fc41d461296b0c53c0fd70ce69`
  introduced the role split and its `*_split_protocol.h` files. Earlier
  CANN-derived MegaMoE implementations retain their original attribution.
- Earlier migration reference:
  [UMDK](https://gitcode.com/lqy16/umdk), revision
  `ab039f0a384854a4d5f504b9c3425bc232186735`.
  The layout/runtime wrappers were migrated through
  `src/cam/comm_operator/pybind/umdk_cam_megamoe/`.

## Python interface and connector protocol

The layout and runtime wrappers were added during split development in
ops-transformer commit `97c9a376d43c12fc41d461296b0c53c0fd70ce69` as
`megamoe_split_layout.py` and `megamoe_split.py`. They were subsequently
migrated through UMDK into AFD as `mega_layout.py` and `mega_runtime.py`.
These newly written framework wrappers retain the AFD project's Apache-2.0
headers. The sequence-ring test was migrated from
`umdk/test/cam/megamoe/test_sequence_ring.py` and now shares the MIT notice
of the split protocol helper it exercises.

`afd_plugin/compat/npu/ops.py` loads `afd_plugin._C_afd_async_mega` and
registers the three `afd_ascend` schemas, Meta implementations and native
bindings. Window lifecycle, configuration, sequence validation and dispatch
tickets belong to `connectors/npu/async_mega/mega_runtime.py`.
`mega_layout.py` owns the Python window geometry. The connector submits
fused FFN calls through one shared lane; the device operator reads PUBLISHED
and selects a ready DP/layer. The earlier host PUBLISHED readback and its
dedicated DMA stream have been removed.

AFD adaptations include private OPP loading, the `afd_ascend` namespace,
argument validation and draining HCCL warmup before channel creation.
The migrated schema/Meta adapter block in `compat/npu/ops.py` retains its
CANN notice. No duplicate connector-local CANN license is kept.

## Ascend 950 MX layered GMM

The A5 host tiling implementations and their supporting declarations come from
[CANN ops-transformer](https://gitcode.com/cann/ops-transformer), revision
`8d46ac50deabb544f59f56f5b82a995159907c03`, under
`gmm/grouped_matmul`, `gmm/grouped_matmul_swiglu_quant_v2` and
`common/include/op_host`. Their CANN license notices remain in the source.

Use `AFD_CANN_MX_SRC` for both the A5 OPP and wheel builds to enable these
operators. Set it to
`<CANN 9.2 source installation>/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc`.
The tested `grouped_matmul/op_kernel/grouped_matmul_apt.cpp` SHA-256 is
`73826798717d93a02dd078d73ed3885afd329e459860619ebb7f7c5f0fa007f2`.
This source tree can be used with a separate CANN 9.3 compiler and runtime.
The CANN 9.3 MX kernel uses a different device entry signature. Builds with
`AFD_CANN_MX_SRC` unset retain the existing operator selection.

`afd_adapt_cann_layered_mx.py` adapts the selected source tree and generates the
private Ascend 950 kernels in the build directory. The adapter passes layer addresses into the original MX templates
and leaves the CANN scheduler, cube code and fused SwiGLU epilogue in use.
The representative tensors supply the original per-layer tiling metadata,
and the complete lists supply the device addresses.

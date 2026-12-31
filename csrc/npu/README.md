# Ascend NPU Custom Ops Build

AFD CAMP2P depends on plugin-owned Ascend custom operators for
Attention-to-Expert and Expert-to-Attention transfers:

- `torch.ops.afd_ascend.a2e`
- `torch.ops.afd_ascend.e2a`

The 910C build registers four compact CAM operators in `torch.ops.afd_ascend`.
Their original import and MIT notices are documented in
[PR #361](https://github.com/vllm-project/afd-plugin/pull/361) and [LICENSE](../../LICENSE).

The 950 build registers the four `_arch35` dispatch and combine operators in
`torch.ops.afd_async_op_lib`. These use registered buffers and their own ACLNN
interfaces. The 950 package also includes A2E/E2A and the three async Mega operators.
[910C compact protocol](../../docs/design/npu/cam_async_routed_ops.md) ·
[950 registered-buffer protocol](../../docs/design/npu/ascend950_afd_async_registered.md)

The NPU native sources live in this directory:

```text
csrc/npu/ascend_kernels   # ACLNN operator run package (npu_op_* build system)
csrc/npu/pybind           # PyTorch extension (_C_ascend)
csrc/npu/scripts          # build drivers
```

`ascend_kernels/` is organised by operator, with shared headers deduplicated
into `utils/`:

```text
ascend_kernels/
  CMakeLists.txt           # npu_op_package(... TYPE RUN) driver
  AddCustom.json           # msopgen input template
  operator_registry.json   # SOC generation -> operators, plus per-op metadata
  cmake_files/             # cmake/, op_host/, op_kernel/ build fragments
  a2e/{op_api,op_host,op_kernel}
  e2a/{op_api,op_host,op_kernel}
  afd_async_{dispatch,combine}_{send,recv}/         # 910C compact CAM operators
  afd_async_{dispatch,combine}_{send,recv}_arch35/  # 950 registered CAM operators with op_api
  afd_async_{atten_send,mega_ffn,atten_recv}_arch35/  # 950 async Mega operators
  grouped_matmul_swiglu_quant_v2_layered/{op_api,op_host,op_kernel}
  grouped_matmul_layered/{op_api,op_host,op_kernel}
  utils/op_host/           # CAM host logging/check/tiling-base headers
  utils/op_kernel/         # comm_args.h, data_copy.h, moe_distribute_base.h, layered/
```

The supported SOC generations and the operators compiled for each are declared
in `ascend_kernels/operator_registry.json`; `scripts/select_ops.py` resolves the
operator list from that registry for a given SOC.

## Optional Ascend 950 CAM operator V2

The normal wheel builds and packages the registered-buffer CAM operators under
`_cann_ops_custom/vendors/afd-plugin`. Set `AFD_CAM_V2_ENABLE=1` during
the wheel build to register V2 in the existing `_C_ascend`. The wheel's OPP build
still selects the existing operators.

Build the V2 OPP separately from the same source revision. Set
`AFD_CAM_V2_DEEPEP_SOURCE` to the pinned DeepEP-Ascend checkout
(`f5ea3045ba7f5c181b10f804f1eabd572db7b431`) for both builds.

```bash
SOC_VERSION=ascend950 AFD_BUILD_ASCEND_OPS=1 AFD_CAM_V2_ENABLE=1 \
    python -m pip install -v --no-build-isolation --no-deps .
AFD_CAM_V2_ONLY=1 bash csrc/npu/build_aclnn.sh "$PWD" ascend950
v2_opp="$PWD/afd_plugin/_cann_ops_custom_v2/vendors/afd-plugin-v2"
export ASCEND_CUSTOM_OPP_PATH="$v2_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export AFD_CAM_V2_OPAPI_LIB_PATH="$v2_opp/op_api/lib/libafd_async_opapi_v2.so"
```

The V2 OPP uses a separate install root, vendor name, and operator API library.
The V1 wheel and its existing operator API resolver remain independent of
the V2 install.

### CAM V2 vector core selection

The four Ascend 950 Dispatch and Combine operators select the launch width
during tiling. Devices with at least 64 AIVs keep the 64-core implementation.
For 32–63 available AIVs, a supported layout with at most eight physical
rank slots (including unused source slots) uses 32 cores. Other combinations
fail tiling. All participating cores must be resident at the global barriers.
Both widths divide the 512-row and 32768-row dispatch tiles.

The launch width leaves the transport layout and queue allocation unchanged.
Rebuild the V2 OPP to install both variants. See the
[hardware evidence](../../docs/support.md#cam-v2-on-ascend-950) for the
scope of validation.

### CAM V2 expert IDs and transport shapes

Pass the same `int64` model expert IDs to DispatchSend and CombineRecv.
Use `-1` for unused routes. Valid IDs are in `[0, n_routed_experts)`.
Remove any old Attention-rank offset in a direct caller. For example, on
4A4F with 384 routed experts, expert 96 selects local expert 0 on rank 5.
The connector already passes logical IDs. The four Torch signatures are
unchanged, but the ID convention and Poll buffers require matching builds on
every rank. Upgrade the wheel and the separate V2 OPP together. The V2
extension rejects a pre-change operator API library at first lookup.

The role-window path selects a compiled specialization from the configured
hidden size, routed expert count and top-k. It supports (4096, 256, 6) and
(5120, 384, 6). Each active Attention role has 1 to 16 ranks. FFN has 1 to
16 ranks with equal contiguous expert shards, so the FFN rank count must
divide the model's expert count. Attention and FFN counts are independent.
The 512-thread dispatch kernel requires fewer than 512 real experts. Other
shapes require matching specializations even if they fit that limit. This
transport contract does not enable additional model adapters. The standalone
legacy full-window fixtures remain specific to (4096, 256, 6).

For a mixed deployment, set `connector_extra_config.num_pa_dps` to the
number of complete prefill DPs on all services. The remaining DPs run
decode. Omitting this field assigns the first half of the DPs to prefill,
rounding down. Use `attention_topology=pa` or `da` with no `num_pa_dps` for
single-role operation. Each DP has `attn_ranks_per_dp` contiguous ranks.
The scheduler waits for all members of a DP including zero-route members.
Other DPs can proceed independently. A PA piece belongs to one DP. DA can
combine several complete DPs of the same layer within its row budget.

Use the session to translate global ranks to role-local table indices.
The low-level `physical_ranks` field carries a layout ID. See the
[transport fixtures and layout rules](../../tests/e2e/operators/CAM_V2_REGRESSION.zh.md)
for direct calls, including the 8- and 16-slot layouts.

## Pull Mega MC2 dependency

Set `connector_extra_config.ffn_mega_moe=true` on every Attention and FFN
rank to enable MegaMoE and its dedicated pull protocol. With the switch off,
CAM retains its original push Dispatch/Combine and FFN execution path.
Pull is not a standalone transport option: there is no `dispatch_mode`
setting or separate pull DispatchRecv/CombineSend operator. MegaMoE requires
`dynamicQuant=1` and per-channel W4A8 or W8A8 weights.
Per-group weights are not supported by MegaMoE.

The A3 `AfdMegaMoePullNative` kernel directly includes the installed CANN MC2
W4A8 `BlockMmad`. The build recognizes the CANN 9.1 MegaMoE header layout and
the 9.2/9.3 layout with Catlass under `ascendc/common/catlass/include`. Set
`ASCEND_CANN_PACKAGE_PATH` or `ASCEND_HOME_PATH` to the CANN installation.
When this operator is selected, configuration fails if its MC2 headers are
missing; builds that exclude it do not need this dependency. The dependency
tree is not copied into this repository.

The [activation adapter](ascend_kernels/afd_mega_moe_pull_native/op_kernel/afd_mega_moe_patch_activation.py)
generates a local header without modifying the SDK. In addition to the
single-path layouts, it recognizes the two row multipliers, one batched
multiplier and two tile conversions observed on CANN 9.3.0.P257. Partial or
mixed layouts fail configuration. Header adaptation alone does not establish
native compilation or device accuracy.

One native launch selects a layer and drains one source transaction. Receive
capacity follows ordinary CAM: `int(262144 * BATCH_SIZE_FACTOR)`, default 262144
rows. Only transactions exceeding this capacity use multiple device rounds;
capacity is independent of the MC2 matrix tile size. Callers must not launch
once per receive round. The workspace allocation ABI and Attention Combine
interface are unchanged. Both quantization plans use SwiGLU. W4A8 applies the
model `swiglu_limit` in both ACT paths as
`SiLU(min(gate, L)) * clamp(up, -L, L)`; zero, the default, disables clipping.
W8A8 does not apply `swiglu_limit`, matching the Layered W8A8 path.

For W4A8 intermediate widths up to 3072, ACT directly uses the installed MC2
W4A8 two-stage UB epilogue and expert-group synchronization. Wider supported
W4A8 rows and W8A8 use bounded-column activation. Return-address caching is
bounded independently of receive capacity. Large capacity reserves HBM scratch
without computing padded rows; for H4096/I2048 the default capacity needs about
12.5 GiB per FFN executor, excluding weights and communication windows. This
includes a 2 GiB buffer for BF16 output staging.

## Default Behavior

Ascend custom ops build by default. Set `AFD_BUILD_ASCEND_OPS=0` only when
intentionally skipping the NPU extension, for example on local CPU or macOS
development machines. The Python package remains import-safe when the extension
is not built.

## Build In An Ascend Environment

Install the package with Ascend custom ops enabled. Use
`--no-build-isolation` so pip builds against the current CANN/torch-npu
environment; pip's isolated build environment may not include CANN-provided
Python modules or packages such as `numpy`, `cmake`, and `tbe`.

```bash
SOC_VERSION=910c AFD_BUILD_ASCEND_OPS=1 \
python -m pip install -v --no-build-isolation --no-deps -e .
```

Common environment variables:

- `ASCEND_HOME_PATH`: CANN toolkit path. Defaults to
  `/usr/local/Ascend/ascend-toolkit/latest`.
- `TORCH_NPU_PATH`: optional path to the `torch_npu` package.
- `SOC_VERSION`: `910c`, `ascend910_93*`, and `ascend910_9392` build
  A2E/E2A plus the four routed-only CAM operators for Ascend 910C.
  `950`, `ascend950*`, and `Ascend950*` build A2E/E2A, four registered-buffer
  operators and three async Mega operators for Atlas A5.
- `MAX_JOBS`: number of parallel CMake build jobs for the PyTorch extension.
- `AFD_BUILD_JOBS`: number of parallel CMake build jobs for the ACLNN operator
  project. Defaults to `8`.
- `CMAKE_BUILD_TYPE`: ACLNN operator build type, `Release` (default) or `Debug`.
- `AFD_SKIP_ACLNN_BUILD=1`: skip rebuilding the ACLNN operator package and
  build the PyTorch extension against an existing custom-op installation.
  At async CAM startup, each worker checks the four target-specific operator schemas
  and resolves their eight ACLNN execution and workspace-query symbols before
  joining the CAM communication group. If the installed library is stale,
  the error identifies its path and missing symbols.

The setup flow calls:

```text
csrc/npu/build_aclnn.sh                 # entry point, selects the SOC argument
csrc/npu/scripts/compile_ascend_proj.sh # msopgen + cmake for one SOC generation
```

`compile_ascend_proj.sh` resolves the operator list through
`scripts/select_ops.py`, generates the project with `msopgen`, patches the
generated `CMakePresets.json` through `scripts/set_conf.py`, then emits a
deterministically named run package at `csrc/npu/output/AFD_<soc>.run`.

For 950, `select_ops.py` accepts the registered-buffer and async Mega operator
names with or without the `_arch35` source-directory suffix. Each 950 variant
supplies its own `op_api/` directory.
Staging copies each selected operator's `op_host/`, `op_kernel/`, and `op_api/`
trees recursively, so operators that keep sources in nested directories (for
example `grouped_matmul_swiglu_quant_v2_layered`, whose tiling implementation
lives in `op_host/op_tiling/`) keep that layout in the generated project.
`cmake_files/op_host/CMakeLists.txt` therefore collects host sources recursively
and hands them to both `npu_op_code_gen` and `cust_optiling`; a top-level-only
collection would drop a nested operator's tiling registration from the run
package without failing the registry or Meta tests. After an Ascend build, that
registration can be re-checked in the packaged library, for example with
`strings .../vendors/afd-plugin/.../libcust_optiling.so | grep -i <OpName>`.

The generated artifacts are installed into the Python package:

```text
afd_plugin/_C_ascend*.so
afd_plugin/_cann_ops_custom/
```

`csrc/npu/output/` and `csrc/npu/build/` are build outputs and are not tracked.

## vLLM-Ascend Coexistence

AFD custom ops must coexist with vLLM-Ascend in the same process:

- The Python extension is owned by this plugin package, for example
  `afd_plugin._C_ascend`.
- A2E/E2A are registered under `torch.ops.afd_ascend`, not under
  vLLM-Ascend's `torch.ops._C_ascend` namespace.
- The CANN custom-op package is installed under the AFD vendor path,
  `afd_plugin/_cann_ops_custom/vendors/afd-plugin/...`.
- The loader opens the package-local API through `AFD_CUST_OPAPI_LIB_PATH`.
  The 950 wheel installs it as `libafd_async_opapi.so` and appends the AFD vendor
  after existing vendors in `ASCEND_CUSTOM_OPP_PATH` during plugin registration.
  Native Ascend operators retain their own API lookup, including the
  DeepSeek-V4 sparse-attention metadata implementation. The 910C package
  and older installations use `libcust_opapi.so`.

Load the extension at runtime with:

```python
from afd_plugin.compat.npu import ensure_afd_ascend_ops_loaded

ensure_afd_ascend_ops_loaded()
```

Prepare native and AFD `ASCEND_CUSTOM_OPP_PATH` vendor entries before launching
Python when using the layered operators. GE can initialize infer-shape
registrations while importing native modules; adding the AFD path afterward
cannot repair that process's missing registration. Preserve the CANN Python
and library paths from the activated environment. The
[standalone guide](../../docs/npu/STANDALONE_FFN_SERVICE.md#launch) shows the
paired vendor setup.

## Mega source notices

Mega keeps original CANN notices on imported code and uses separate MIT
blocks for split/AFD adaptations. Newly written protocol helpers, ACLNN
forwarders and module registration use MIT; framework Python remains Apache-2.0.
See [source boundaries and header references](ascend_kernels/SOURCE_NOTES.md)
for the file categories, upstream reference revision and packaged license texts.

## Current Scope

The three A5 async Mega operators keep five shared protocol/host headers
in `ascend_kernels/mega_utils`: layer selection, sequence limit, sequence ring,
MTE window and host compatibility. Build them against a CANN 9.2+
installation that includes the ops-transformer source headers under
`opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common`:
Blaze, Tensor API (both `include` and `impl`), and the MC2/OpBase kernel
headers in `op_kernel`. Host tiling also requires
`op_common/op_host/util/math_util.h` from the SDK `include` or `pkg_inc`
directory. Set `ASCEND_CANN_PACKAGE_PATH` to that installation. CMake checks
the required entry headers and reports missing components before OPC runs.
The split operators and `_C_afd_async_mega` extension share the same flat utility
directory. SDK header/interface compatibility still requires an A5 build and
runtime check; header discovery alone does not establish compatibility.

A2E/E2A serve `CAMP2pAFDConnector`. `CAMAsyncAFDConnector` uses the plugin's
compact routed-only CAM operators; see the [operator contract](../../docs/design/npu/cam_async_routed_ops.md).
The standalone FFN entry point reuses this protocol and connector; see
[the standalone service guide](../../docs/npu/STANDALONE_FFN_SERVICE.md).

`grouped_matmul_swiglu_quant_v2_layered` is a fused
grouped-matmul + SiLU + dynamic-quantization CAM operator (A8W8 / A4W4 /
A8W4-MSD variants) built for `ascend910_93`. It is registered as
`torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered` (inference + Meta; no
autograd grad) and is excluded from `ascend950` builds. The default Async CAM
layered executor uses it for W4A8 and W8A8.

The trailing `swiglu_limit` argument defaults to `0.0` (no clipping). A finite
positive `L` computes `SiLU(min(gate, L)) * clamp(up, -L, L)` before output
quantization on A8W4 and A4W4. The gate has no lower clamp. Positive limits on
A8W8 are rejected. The layered W4A8 executor forwards the model's limit, including
DeepSeek-V4's `10.0`, in eager and graph execution. Rebuild both the native
extension and CANN package together when upgrading this interface.

A8W8 accepts an NZ weight as either an explicit five-dimensional view or the
three-dimensional logical view `npu_format_cast` produces over NZ storage; the
dimension and shape checks accept both, as the A8W4/A4W4 path already did.
`layer_index` is validated by element count at the ACLNN entry
(`GetViewShape().GetShapeSize() == 1`), not by the storage shape the tiling
context exposes - a rank-1 one-element `int64` tensor can arrive there as rank 2
`[1, 1]`.

Note both attributes reach the tiling only as data, while the tiling cache is
keyed on shape and tiling key: calls that share a shape share the first call's
tiling and its `group_list_type` / `dequant_mode` values. Vary the shape when a
process needs both values of either attribute.

For CANN 9.0.1, the layered ACLNN entry explicitly registers
`grouped_matmul_swiglu_quant_v2_layered.json` as a kernel configuration
candidate. The default runtime name conversion of `V2Layered` does not match
opbuild's filename (issue #372). No extra JSON aliases are installed.

No new NPU correctness, performance, or ACL graph support is claimed without
device validation. The new operators are inference-only and do not transfer
shared-expert payloads.

## Layered GMM device group list

`torch.ops.afd_ascend.grouped_matmul_layered` requires a device `group_list`
tensor. It must be a nonempty 1D `int64` tensor on the same
NPU as `x[0]`, with one entry per expert in each layer's weight tensor.
`group_list_type=1` means counts and passes the tensor directly to ACLNN.
`group_list_type=0` means cumulative offsets, which are converted to counts on
the NPU. It accepts one merged 2D activation in `x`, `split_item=3`, and a
one-element device `int64` `layer_index`. Output rows come from `x[0].shape[0]`;
the caller can supply a capacity-sized activation without a group-count read.
`per_token_scale` is optional at the binding level; A8W4 MSD requires a
capacity-sized device `float32` tensor. An absent `group_list` and other split
modes are not supported by this binding.

## Ascend 950 layered GMM with MX quantization

The Ascend 950 package registers the MX versions under the same
`torch.ops.afd_ascend` schemas. The package builds the device kernels from
the installed CANN operator sources. At launch, a device-side
`layer_index` selects the weight and scale for one layer. Every list
element stores all experts for that layer.

The Ascend 950 build selects the two layered operator directories ending in
_arch35. The PyTorch binding retains the existing AFD schema and calls the
Ascend 950 MX implementation.

| Mode | Activation | Weight | Weight storage |
| --- | --- | --- | --- |
| MXA8W4 | FP8 E4M3FN | FP4 E2M1 | Output-major FRACTAL_NZ |
| MXFP4 | FP4 E2M1 | FP4 E2M1 | ND |
| MXFP8 | FP8 E4M3FN or E5M2 | Same dtype as activation | ND |

Both operators take E8M0 scales. Packed FP4 uses two logical values per
PyTorch storage byte. For a layer with `E` experts, the weight's logical
shape is `[E, K, N]` in ND and `[E, N, K]` in output-major NZ. The
corresponding weight scale shapes are `[E, ceil(K/64), N, 2]` and
`[E, N, ceil(K/64), 2]`. Activation scales have shape
`[M, ceil(K/64), 2]`.

Layered GMM outputs BF16. The fused SwiGLU returns the activation dtype and
an E8M0 output scale. Call it with `dequant_mode=2`, `quant_mode=2`,
an empty assist list and `swiglu_limit=0.0`. Both paths accept group
counts or cumulative offsets in a device INT64 group list.

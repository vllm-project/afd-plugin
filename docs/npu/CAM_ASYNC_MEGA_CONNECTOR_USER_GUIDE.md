# CAM Async Mega Connector User Guide (Ascend A5)

`CAMAsyncMegaAFDConnector` is an experimental asynchronous Ascend A5 connector
for DeepSeek-V4-Flash and DeepSeek-V4.1-Flash (MXFP4 routed experts). It separates Attention dispatch
and combine from a fused FFN operator that receives, computes routed experts,
and sends results back within one shared communication window.

> [!NOTE]
> The [950DT record](../support.md#ascend-950dt-results) covers V4-Flash
> 2A2F TP1 with DBO off and on. V4.1, larger layouts, operator-level
> precision and prolonged operation remain unverified on this pair.

## Build and operator dependencies

The three Mega operators are bundled in AFD (no external `umdk_cam_mega` wheel
is needed) and require CANN 9.2+ with the [SDK headers](../../csrc/npu/README.md).
Use the [pinned A5 stack](../installation.md#ascend-npu-installation). Build the
extension and private Ascend 950 OPP together from the repository root:

```bash
AFD_BUILD_ASCEND_OPS=1 SOC_VERSION=950 \
  python -m pip install -v --no-build-isolation --no-deps -e .
```

The runtime wrappers in `afd_plugin.connectors.npu.async_mega.mega_runtime`
load `afd_plugin._C_afd_async_mega`, `torch.ops.afd_ascend.afd_async_*`, and
A5's private `libafd_cust_opapi.so` (`AFD_CUST_OPAPI_LIB_PATH` is configured
automatically, with `libcust_opapi.so` retained as fallback). Always rebuild
both the extension and OPP after protocol changes.

## Configuration contract

For four-card checks see the [E2E commands](../../tests/e2e/README.md#four-card-ascend-950dt).
For an eight-card launch template see the
[4A4F DSV4 Flash recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/README.md).

Pass settings through `--additional-config` under `afd` (see the
[common configuration reference](../configuration.md)):

- `connector`: `"CAMAsyncMegaAFDConnector"`
- `async_dp`: `true`
- `compute_gate_on_attention`: `true`
- `num_attention_ranks`, `num_ffn_ranks`: equal on both roles; each role's
  `DP x TP x PCP` must match its configured rank count (FFN uses PCP1).
- `connector_extra_config.attn_ranks_per_dp` (optional `int`): the number of Attention ranks
  in one DP replica (TP for V4, prefill CP for V4.1 with TP1).

Required vLLM / Ascend settings:

- `--enforce-eager` on both roles (no graphs, MTP or EPLB). MRV2 is native.
  V4-Flash on 950DT uses an FP8 indexer cache.
- `enable_fused_mc2=0`, static EP (contiguous FFN EP in one MTE supernode),
  BF16 activations, and a native MXFP4 checkpoint.
- On V4, plain TP partitions replicated token rows and gathers combined outputs;
  Attention `--max-num-batched-tokens` must be divisible by Attention TP.
  Attention-local SP is supported; disable SP on FFN. FFN TP may differ from
  Attention TP when static EP assigns complete local experts per rank.

The [V4.1 Flash recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md) uses text-only
eager execution with TP1, PP1 and decode CP1. Attention can use prefill CP,
bounded decoder replay and Engram with two DBO microbatches. FFN uses PCP1.

### MTE split geometry

The Python layout builder (`afd_plugin/connectors/npu/async_mega/mega_layout.py`)
and the native Ascend 950 tiling checks (`atten_send`, `atten_recv`, and
`mega_ffn`) enforce the following registered-window geometry and launch limits:

Shared layout limits (`SplitLayout` and all three native tiling checks):

- `attention_ranks >= 1`, `moe_ranks >= 1`, and `attention_ranks + moe_ranks <= 768`.
- `moe_ranks <= experts <= 2048`, `experts % moe_ranks == 0`,
  `local_experts = experts // moe_ranks <= 1024`, and
  `local_experts * (attention_ranks + moe_ranks) <= 16384`.
- `1 <= capacity < 2**24` (maximum routed tokens per Attention rank).
- `1024 <= hidden <= 8192` with `hidden % 64 == 0`.
- `1 <= top_k <= min(32, experts)`.
- `combine_quant_mode in {0, 3, 4}`.

Native tiling configuration limits (`atten_send`, `atten_recv`, and `mega_ffn`):

- `256 <= intermediate <= 4096` with `intermediate % 128 == 0` in Python
  (`mega_runtime.py`). Native `config[5]` (`hiddenDim`) stores twice this width
  (gate and up), so it must satisfy `512 <= config[5] <= 8192` and
  `config[5] % 256 == 0`.
- Dispatch quant mode (`config[7]`) in `{3, 4}` and `topk_weights_prefetch`
  (`config[9]`) in `{0, 1}`.
- Shared experts (`config[12]`) in `0..4`, batch size / tokens (`config[13]`)
  in `0..capacity`, launch index (`config[14]`) in `1..SPLIT_SEQUENCE_MAX`
  (`32`), activation mode (`config[15]`) in `0..3`, and activation submode
  (`config[16]`) in `0..1`.

Operator-specific checks:

- `SplitLayout` and `mega_ffn` (`config[11]`, `splitDpSize`):
  `attn_ranks_per_dp` must be a positive integer dividing `attention_ranks`.
- `atten_send` and `atten_recv` (`config[11]`, `splitSequence`): sequence index
  in `1..SPLIT_SEQUENCE_MAX` (`32`). `mega_ffn` reads the active sequence from
  device claims instead.
- `atten_send` only: layer index attribute in `0 <= layer_index < 2**24`.

### Native DBO

Enable `--enable-dbo` on **Attention only**, with two ubatches and native
prefill/decode thresholds of at least two tokens (for example
`--dbo-prefill-token-threshold 8 --dbo-decode-token-threshold 2`). Both
ubatches share the same HCCL group, window, and single FFN lane; the native
DBO receive hook submits the previous receive before the next send so ubatch 0's
FFN work can overlap ubatch 1's Attention work. Live two-stage counts
prove execution, while measuring overlap requires a trace.

## Architecture and protocol

- **Model boundary**: `get_mega_model_spec()` in
  `afd_plugin/model_executor/models/npu/deepseek_v4_mega.py` handles V4 and V4.1 Flash
  admission and weight extraction. `AFDAsyncMegaMoERunner` in
  `afd_plugin/model_executor/ffn/npu/remote.py` runs Attention-side routing,
  shared experts, and send/yield/receive orchestration;
  `afd_plugin/connectors/npu/async_mega/dispatch.py` computes TP slicing and
  zero-weight padding.
- **Weights**: `mega_weights.py` performs one-time output-major FP4 (`C0=32`)
  NZ conversion and E8M0 scale preparation after load, replacing native storage
  in place. The FFN model returns a mapping from layer ID to `LayerWeights`
  via `get_mega_expert_weights(rank)`. The connector's `prepare_layers` packs
  four static TensorLists (`W1`, `W2`, `scale1`, `scale2`) in ascending model
  layer ID order without copying tensor storage.
- **Device layer selection and sequence ring**: FFN ranks publish sorted model
  layer IDs through the startup Store before HCCL/window creation; Attention
  maps `layer_idx` to its bank slot and passes it in `atten_send`. Each
  Attention DP advances a sequence ring `1..SPLIT_SEQUENCE_MAX` (currently 32)
  with half-ring ordering and `PUBLISHED`/`TAKEN`/`READY`/`CONSUMED`
  handshakes. The single FFN lane scans DPs round-robin and claims a task once
  all Attention ranks in that DP publish the next generation.
- **Startup failure propagation**: FFN weight conversion runs before transport
  setup. Caught failures are published to the Store (30-minute startup
  allowance, 30-second acknowledgement timeout) so all A/F ranks raise the same
  cause instead of hanging.
- **Bounded shutdown**. Attention rejects pending receives, drains device work
  and publishes `drained/<world_rank>` through the shutdown Store. Each FFN
  worker keeps serving for up to 30 seconds while waiting for every
  Attention rank. It then signals a host-owned word in the first unused
  peer slot of its local window. The device claim leader scans once more
  for final publications, including empty expert routes. Only the device
  writes the terminal cursor, so later unclaimed launches retire without
  consuming work. After joining the loop, FFN waits up to five seconds for
  device drain and five seconds for peer acknowledgements. Attention allows
  up to 45 seconds for peer drain. A timeout retains the window and raises.
  Rebuild the extension and OPP on every rank before deploying this change.

## Host regression checks

Run the CPU/host tests (with Torch and vLLM installed, no vLLM-Ascend needed):

```bash
python -m pytest -q \
  tests/unit/connectors/npu/async_mega \
  tests/unit/connectors/npu/test_mega_layers.py \
  tests/unit/connectors/npu/test_mega_topology.py \
  tests/unit/connectors/npu/test_mega_sequence_ring.py \
  tests/unit/model_executor/npu/test_mega_weights.py \
  tests/unit/model_executor/models/npu/test_deepseek_v4.py \
  tests/unit/model_executor/models/test_mega_moe_runner.py \
  tests/unit/v1/worker/npu/test_async_mega_ffn_model_runner.py \
  tests/unit/package/test_mega_build_files.py
```

The [hardware cases](MEGA_QUALIFICATION.md#evidence-status) exercise service
shutdown and device release. Host checks alone cannot verify NPU kernels,
FP4 format-cast numerics or HCCL teardown.

### A5 device acceptance checks

After rebuilding both the extension and private Ascend 950 OPP on A5, validate
the following device behaviors beyond the host suite and 2A2F configuration:

- Run more than 96 dispatch/combine calls per active DP (at least three full
  `SPLIT_SEQUENCE_MAX=32` sequence-ring laps), including empty routes and uneven
  TP publication.
- Verify output accuracy against the reference and continued progress with DBO
  both disabled and enabled, across TP1/TP2 and FlashComm1 off/on where
  supported.
- With DBO enabled, send work only to stage 0, then only to stage 1, and verify
  that the active stage returns results while the other stage has no work.

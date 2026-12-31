# CAM Async Mega Connector User Guide (Ascend A5)

`CAMAsyncMegaAFDConnector` targets text-only DeepSeek-V4.1 Flash on one
Ascend 950 node. The [950DT service record](../support.md#ascend-950dt-results)
for V4-Flash 2A2F applies to the legacy CANN implementation at `b5454a3a`.

## Build and operator dependencies

Use the [native build guide](../../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
and install the same wheel on all ranks. Keep the extension, compiled slot
capacity and packaged JIT headers together.

At startup each rank checks the JIT cache and compiles missing Send, FFN and
Recv kernels for its device and the negotiated Attention width. All ranks
exchange preparation results through the host Store before creating the
AsyncMega HCCL group. Attention follows the native Ascend warmup policy.

## Configuration contract

Follow the [4A4F DSV4.1 Flash recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md)
and [operator settings](../configuration.md#ascend-950-megamoe-operator-settings).
Set `async_dp=true` and `compute_gate_on_attention=true`. Use TP1, PP1,
DP4CP1 with FlashMLA on Attention, static EP4 on FFN, eager execution,
BF16 activations and `enable_fused_mc2=0`. Leave the native MoE backend
at its default so that AFD can bind the original projection weights.
For balanced benchmarks use [synthetic routing](../configuration.md#synthetic-routing-on-ascend)
on Attention. FFN keeps static EP4.

### MTE split geometry

This subsection describes the legacy `b5454a3a` build only.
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

Enable DBO on Attention only. Each microbatch owns one slot. The parent
token budget must fit the two compiled slots. A single non-DBO dispatch
must fit one slot. Bounded replay can leave a CP1 microbatch with no
decoder rows. If native replay marks the entire local prefill chunk as
eligible to skip the decoder, both stages skip it without retaining a
cross-DP fallback row. Each stage still writes batch KV and hands off each
layer.

The pre-KV trial uses at most one slot and reserves both FlashMLA scratch
areas. Automatic KV sizing also budgets the independently allocated stage
indices, the live residual and FP32 temporaries at `hc_collapse`. Set the safety
margin through the native memory utilization setting.
Explicit KV sizes bypass the extra cap.

## Architecture and protocol

- Bind the same ordered model layers on all ranks. Each F rank holds 96
  routed MXFP4 experts per layer. The A side owns the MXFP8 shared expert.
- Each A rank quantizes activations into the selected slot, publishes the
  routes and yields. The peer microbatch can publish before the first
  microbatch resumes and receives its own result.
- Each F owner preposts up to eight claims on one stream. The device selects
  ready slots of the same layer. CP1 supports a merge limit of 1 through 8.
  Recv combines the routed result and shared projection once.
- Each Attention rank signals closure on device after its last Recv on both
  slots, before acknowledging the drain on the host. Idle FFN claims exit
  once all producers have closed. A failed drain retains the window. See the
  [shutdown contract](../design/module/connector_contracts.md#ascend-950-async-mega-shutdown).

## Host regression checks

Run the CPU/host tests (with Torch and vLLM installed, no vLLM-Ascend needed):

```bash
python -m pytest -q \
  tests/unit/connectors/npu/async_mega \
  tests/unit/connectors/npu/test_mega_layers.py \
  tests/unit/connectors/npu/test_mega_topology.py \
  tests/unit/model_executor/npu/test_mega_weights.py \
  tests/unit/model_executor/models/npu/test_deepseek_v4.py \
  tests/unit/model_executor/models/test_mega_moe_runner.py \
  tests/unit/v1/worker/npu/test_async_mega_ffn_model_runner.py \
  tests/unit/package/test_mega_build_files.py
```

### A5 device acceptance checks

Use the [operator checks](MEGA_QUALIFICATION.md#deepgemm-4a4f) before model
runs. Verify answers, both slot sizes, same-layer merging and graceful
shutdown on the target stack. Collect model performance separately.

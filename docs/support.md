# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | DeepEP M2N on CUDA (V2 only) and synchronous Ascend paths. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| GLM-5.x (`GlmMoeDsaForCausalLM`) | CUDA DeepEP M2N with the `afdep` transport (not run on `nixl_afd`) on vLLM's NVIDIA DSA model, Attention TP1, MXFP4 (Humming on SM90, TRT-LLM on SM100) or block-128 FP8 experts; MTP on the Attention ranks; DBO eager or graph with decode-only micro-batching, with or without MTP. Rejects Attention TP > 1, PP, SP MoE, micro-batched prefill and the `vllm serve` FFN Worker (the FFN runs on the standalone FFN service). Ascend keeps the DeepSeek V2-derived path. Prefill/decode disaggregation: native prefill with an AFD decode over NIXL, on several nodes ([GLM-5.3 recipes](../recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/README.md)). |
| DeepSeek V4 Flash | CUDA DeepEP M2N, or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
| DeepSeek V4.1 | Ascend NPU text-only with `--language-model-only`, PP=1, and synchronous CAMP2P with gate on FFN; Engram rejects native DBO/ubatching and Async CAM layered extraction is rejected at admission. Historical synchronous CAMP2P evidence covers the [PR #693](https://github.com/vllm-project/afd-plugin/pull/693#issuecomment-7436626161) A5 4A4F eager/graph smoke at `f79caf8` (identical content, with Engram and ACL graph on Attention only; earlier full GSM8K/performance runs were on `6c9adc2`) without claiming native numerical parity. Historical Async non-layered A1/F12 W8A8 evidence is in PR #534; Async CAM layered execution is not hardware-qualified. |
| DeepSeek V4.1 Flash | Ascend A5 Async Mega, text-only eager TP1. Attention supports prefill CP and two DBO microbatches with bounded replay and Engram. FFN uses static EP and PCP1. This eight-card layout has no device result on the current stack. See the [V4.1 Flash recipe](../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md). On CUDA: DeepEP M2N with the FFN on the standalone FFN service only; text-only, Attention TP1 with `--no-swa-bounded-replay`, no DBO, and the MXFP4 experts on the kernel vLLM's `auto` picks (Humming on SM90) or on Marlin (`--moe-backend marlin`). DSpark speculative decoding, with the checkpoint's own drafter, runs on Attention. See the [V4.1 Flash GPU recipes](../recipe/gpu/DeepEPM2NAFDConnector/deepseek_v41_flash/README.md). |
| Gemma 4 MoE | CUDA text-only with `--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'`, DeepEP M2N only: Attention runs vLLM's model and routes, the FFN runs only the experts; the E2E cases and 2A2F recipes put the FFN on the standalone FFN service. Attention TP1 only. Speculative decoding runs only with the Gemma 4 MTP assistant (`google/gemma-4-26B-A4B-it-assistant`), which Attention runs alone: pass `--speculative-config` to the Attention role only, with `--attention-backend TRITON_ATTN` (with the assistant, vLLM's default H100 backend allows only piecewise CUDA graphs, and AFD's Attention needs full decode graphs). Rejects quantized checkpoints, the dense sizes, other speculative decoding methods, DBO with MTP, `--ubatch-size` without `--enable-dbo`, LoRA and NPU. Evidence at `6a8ba50`, the revision with the 24-question GSM8K gate, on vLLM 0.34.0 and 4x H100 (google/gemma-4-26B-A4B-it); since `bc749aa` the cases run vLLM's default attention backend (FA4), except MTP on TRITON_ATTN. Native DP4 eager/graph and DeepEP M2N 2A2F eager, graph, graph + DBO (two-stage execution checked) and graph + MTP (3 draft tokens, accepted on both Attention engines) on the standalone FFN service pass the gate (24 questions, 0.27), with 8 to 12 right. No performance claim is made. |
| Mistral 5 | CUDA text-only (`--tokenizer-mode mistral --config-format mistral --language-model-only`), DeepEP M2N only (`compute_gate_on_attention=true`, no DBO): Attention dispatches Shortcut Latent MoE tokens (`moe_latent_size`) before the mixer (GDP/DSA) on a dedicated lane stream so FFN routed experts overlap with the mixer and shared expert, and collects the latent output before `routed_expert_norm` and `routed_expert_up_proj`; FFN runs only the latent MXFP4 routed experts (`AFDMistral5RoutedExperts`, minimum 2 FFN ranks for 512 experts under afdEP's 256 experts/rank cap). Supports Attention TP1 and TP2; the FFN runs on the standalone FFN service only. Rejects the `vllm serve` FFN Worker, DBO/ubatching, dense-only checkpoints, missing `moe_latent_size`, multimodal execution, speculative decoding, LoRA and NPU. Needs the [vLLM backport](installation.md#mistral-5-backport). Evidence on vLLM 0.36.0 with the 17-patch backport and 4x GB200 (one node, `transport: afdep`, FFN service): Mistral 5 Nano `1A2F` and `2A2F` DP2 (eager/graph) and `2A2F` Attention TP2 graph, and Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) `2A2F` Attention TP2 graph pass the GSM8K-7 smoke gate (`5/7` or `6/7`); on all 1,319 GSM8K questions (5-shot chat, 2,048 output tokens) Nano graph scores 97.1% at DP2 and 97.3% at Attention TP2, against 96.7% for vLLM without AFD. Earlier evidence with the first nine patches and 4x H100 80 GB (same Nano checkpoint): native 1-GPU eager/graph, and DeepEP M2N `1A2F`, `2A2F` DP2 (eager/graph) and `2A2F` Attention TP2 graph on the FFN service all pass the GSM8K-7 smoke gate (`5/7` or `6/7`; [E2E definitions](../tests/e2e/models/mistral5/test_mistral5.py)). Earlier evidence on vLLM `fc695559` and single-node H20-3e (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, packed MXFP4 routed experts / Humming): native 1-GPU `FULL_DECODE_ONLY` graph (`5/7` GSM8K-7) and DeepEP M2N `1A2F` eager/graph, `2A2F` DP2 graph, and `2A2F` Attention TP2 graph on the FFN service all pass the GSM8K-7 smoke gate (`6/7`) with MRV2 CUDA graph replay on every Attention and FFN rank and graceful `/stop` teardown. Multi-node, multimodal and full-dataset accuracy of Mistral 5 Flash remain unverified. |
| Qwen3 MoE | CUDA; gates on Attention. Rejects sequence-parallel MoE, EPLB, PP, speculative decoding, LoRA and NPU. |
| Qwen3.5 / Qwen3.6 MoE | CUDA text-only with `--language-model-only`; evidence covers Qwen3.6-35B-A3B native DP4/TP1/EP4 and DeepEP M2N 2A2F eager/graph/Attention TP2 on the FFN Worker and the standalone FFN service. Attention runs the gate and the gated shared expert. GDN DBO, PP, async and multi-node execution are unsupported; NPU/multimodal are unsupported or unverified, quantization is unverified, and no performance claim is made. |

Architecture aliases and wrapper ownership are recorded in
[model integration](design/module/model_integration.md#model-registration).
For deployment commands, use the [recipe index](../recipe/README.md).

## Tested runtime matrix

This table separates accepted runtime configurations from validation evidence.
Both backends require ModelRunnerV2. A test case or a historical result does not
qualify every model/topology combination on the current target.

The [vLLM 0.36.0 integration run](https://github.com/vllm-project/afd-plugin/pull/790)
tested the runtime at `5641efd1` with the default E2E sample sizes and
thresholds. Both hosts passed the device and port checks after each case.

- Four H20-3e GPUs passed the native and the four NCCL M2N DeepSeek-V2-Lite
  ready/merge cases and four [weekly E2E cases](../tests/e2e/README.md#weekly-gsm8k):
  native Qwen3 and Qwen3.6, and Qwen3 `afdep` M2N graph + DBO with both the
  FFN Worker and the standalone FFN service. All shut down gracefully.
- Four Ascend 950DT NPUs passed all [12 single-host cases](../tests/e2e/README.md#four-card-ascend-950dt).
  V2-Lite CAMP2P graph + DBO scored 6/24 on 2A1F (8/24 on a separate
  repeat) and 7/24 on 2A2F. V4-Flash Mega scored 286/300 with DBO off
  and on. The three Mega cases shut down gracefully. The other nine,
  including the native control, logged internal forced termination.

| Platform/path | Execution | Ubatching | Routing/quantization limits | Evidence |
| --- | --- | --- | --- | --- |
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer (`transport: afdep` or `nixl_afd`), SM80 or newer (`transport: nccl`, token-major receive only) | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, GLM-5.x at Attention TP1 (`afdep` transport only so far), DeepSeek-V4 at Attention TP1 (V4-Flash with `--moe-backend auto` or `marlin`), text-only Qwen3.5/3.6 MoE without DBO, text-only DeepSeek-V4.1 at Attention TP1 without DBO (DSpark speculative decoding on Attention only), text-only Gemma 4 MoE at Attention TP1, or text-only Mistral 5 Shortcut Latent MoE without DBO (latent wire width `moe_latent_size`, Attention TP1 or TP2, >= 2 FFN ranks for 512 experts, needs the [vLLM backport](installation.md#mistral-5-backport)); `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all; the FFN runs the modular experts kernel vLLM builds for `--moe-backend` (monolithic kernels rejected; GLM-5.3 MXFP4 experts run Humming on SM90 and TRT-LLM on SM100, the latter with the BF16 payload); BF16 or block-128 FP8 payload, chosen from the FFN's kernels: FP8 when every layer's kernel takes block-128 FP8 input (on block-FP8 experts `auto` picks DeepGEMM on Hopper), else BF16; `Standard`-format kernels only Marlin (`--moe-backend marlin`, `standard` wire); PP/CP, elastic EP, EPLB and SP MoE rejected; role ranks equal DP x TP; `transport` `afdep` (afdEP-comm, default), `nccl` (NCCL point-to-point) or `nixl_afd` (NIXL AFD mode, experimental, NIXL's `dev/nixl_afd` branch, under review in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)): `num_sms`, `num_qps` and `network` ignored with a warning, `combine_sm_handoff` stays off, hidden size divisible by 256 | vLLM 0.34.0 on 4x H100 unless noted. Qwen3-30B-A3B, DeepSeek-V2-Lite and Qwen3.6-35B-A3B: M2N and FFN-service E2E with Triton (BF16) and DeepGEMM (block FP8) ([PR 680](https://github.com/vllm-project/afd-plugin/pull/680); [V2-Lite](../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) and [Qwen3.6](../tests/e2e/models/qwen3_6/test_qwen3_6.py) E2E definitions). DeepSeek-V4-Flash: 2A2F eager and graph on the FFN service, on Humming at `f33ca30`, token logprobs checked against native vLLM ([E2E definitions](../tests/e2e/models/deepseek_v4_flash/test_gpu.py); passed on Marlin in [PR 731](https://github.com/vllm-project/afd-plugin/pull/731) (`ee9bde6`) after the FFN's `wires/` prepare/finalize, which the FFN Worker runs in [PR 685](https://github.com/vllm-project/afd-plugin/pull/685) predate). DeepSeek-V4.1-Flash on 6x H100: 2A4F eager and graph on the FFN service, on Humming at `f33ca30` and on Marlin at `c52a8b1`, token logprobs checked against native DP6, and DSpark on Attention ([E2E definitions](../tests/e2e/models/deepseek_v41_flash/test_gpu.py)). GLM-5.3 MXFP4xFP8 M2N 4A4F on the FFN service, two GB200 trays, TRT-LLM experts, BF16 payload, with [PR 765](https://github.com/vllm-project/afd-plugin/pull/765): GSM8K eager 0.940 and graph 0.945 (200 samples), graph + DBO 0.92 (64), graph + MTP 0.90 (50), graph + MTP + DBO 0.91 (64) ([E2E definitions](../tests/e2e/models/glm_5_3/test_glm_5_3.py)). Not run on the FFN service: Humming on SM90, block-128 FP8 experts, eager DBO. Historical GLM-5.3 on 8x H200 (vLLM 0.32.0, before PR 680), GSM8K-200: native eager 0.925, M2N 4A4F eager 0.930, graph 0.935, graph + MTP 0.92, eager + DBO 0.93. Gemma 4 26B-A4B: FFN-service E2E ([E2E definitions](../tests/e2e/models/gemma4/test_gemma4.py)). [GPU connector device tests](../tests/gpu/README.md). `nccl` ([PR 754](https://github.com/vllm-project/afd-plugin/pull/754)) at `f0964e5b`: 18/18 device tests, all seven `nccl` E2E cases on GSM8K-100, and `graph-dbo` on 4x L4. `nixl_afd` ([PR 686](https://github.com/vllm-project/afd-plugin/pull/686); NIXL `2208e0bb` to `2df93f25`): the device tests and Qwen3-30B-A3B E2E on 4x H100 in one NVLink domain, and the multi-pod E2E on two GB200 nodes. Historical vLLM 0.30: Qwen3-30B-A3B 2A2F GSM8K E2E on H100, H200 and GB200, and with Attention and FFN on separate nodes. |
| Ascend V2 + `CAMP2pAFDConnector` | Eager, `FULL`, or `FULL_DECODE_ONLY` native V2 ACL Graph | Eager or graph native DBO with two ubatches and Attention DP > 1; plain MLA graph DBO requires `FULL_DECODE_ONLY` | `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1 (DBO needs Attention DP > 1 with two ubatches); `connector_extra_config.quant_mode` may be `0`, or `4` for the MXFP8 transport (Attention rank count is an integer multiple of the FFN rank count, ratio 1..6, at most 64 total ranks, at least three AIV cores, `a2e` build that takes `x_scale` and `quant_mode`); PP/CP, elastic EP and EPLB rejected; model-specific SP policy; role ranks equal DP x TP | [950DT results](#ascend-950dt-results) for V2-Lite and V4-Flash on BF16 transport. `quant_mode=4` and gate-on-Attention have no hardware result on this stack. |
| Ascend V2 + `CAMAsyncAFDConnector` | Eager or native decode graph on Attention; layered FFN eager or FULL | Two native DBO microbatches on Attention, including DP1 and with FFN FULL; FFN stays outside the native DBO schedule | Experimental DeepSeek-V4 W4A8/W8A8 on A3/910C; `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`; PP/CP unsupported; plugin-owned async CAM ops required | Implemented for 910C, unverified on the current pair. See the [historical A3 results](#earlier-validation). |
| Ascend V2 + `CAMAsyncMegaAFDConnector` | Eager on both roles | Native DBO on Attention sharing one window per rank | Experimental DeepSeek-V4-Flash and text-only DeepSeek-V4.1-Flash MXFP4 on Ascend A5; `async_dp=true`, `compute_gate_on_attention=true`, `enable_fused_mc2=0`, static EP, BF16 activations; bundled 950 Mega ops required | [950DT results](#ascend-950dt-results) cover V4-Flash TP1 with and without DBO. V4.1, TP2 and FlashComm1 remain unverified. See the [Mega guide](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md). |

Async CAM supports DeepSeek-V4 with static EP, PP=PCP=DCP=1, Attention-local
SP, and Attention `enable_shared_expert_dp=true` with EP and TP > 1.
DeepSeek-V2/V2-Lite and standard DeepSeek-V3.2 are unsupported by Async CAM;
finegrained TP and native MTP/draft paths other than DeepSeek-V4 DSpark are
excluded. DSpark supports eager or native decode graphs on Attention and
layered FFN FULL, without DBO; see
[MRV2 deployment](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#modelrunnerv2-deployment).

Validation on the current CUDA target, `vLLM 0.36.0`, on H100 80 GB (see
[installation](installation.md) for exact stack pins). `xAyF` counts Attention
and FFN GPUs, one DP rank each. TP2 cases run Attention as DP1/TP2 and the FFN
as DP2/TP1.

The cases ran on the plugin code of AFD commit `ebbf1879`, except the six
DeepSeek-V2-Lite `nccl` cases and DeepSeek-V4-Flash with DBO, which ran on
`417fba62`, as did the unit suite.

The async-DP launch and engine shutdown patches changed after `ebbf1879`.
The plugin code of `584cd9a8`, which has that change, ran the unit suite and
the DeepSeek-V2-Lite `afdep` 2A2F graph case again, on the FFN Worker and the
FFN service. All four Gemma 4 cases below ran on `9310922e`
([PR #751](https://github.com/vllm-project/afd-plugin/pull/751)).

| Model | Connector | Layout and modes |
| --- | --- | --- |
| DeepSeek-V2-Lite | DeepEP M2N, `afdep` | 2A2F eager, graph, graph + DBO, eager TP2, graph TP2; FFN Worker and FFN service |
| DeepSeek-V2-Lite | DeepEP M2N, `nccl` | 2A2F eager, eager + DBO, graph, graph + DBO, eager TP2, graph TP2 on the FFN service |
| Qwen3-30B-A3B | DeepEP M2N, `afdep` | 2A2F eager, graph, graph + DBO, eager TP2, graph TP2; FFN Worker and FFN service; FP8 experts on the service |
| Qwen3-30B-A3B | DeepEP M2N, `afdep`, two nodes | 2A2F eager, graph, graph + DBO; FFN Worker and FFN service |
| Qwen3-30B-A3B | DeepEP M2N, `nccl` | 2A2F eager, graph, graph + DBO on the FFN service |
| Qwen3.6-35B-A3B | DeepEP M2N, `afdep` | 2A2F eager, graph, graph TP2; FFN Worker and FFN service |
| DeepSeek-V4-Flash | DeepEP M2N, `afdep` | 2A2F eager, graph, graph + DBO on the FFN service; eager + DBO by hand, without an E2E case |
| Gemma 4 26B-A4B | DeepEP M2N, `afdep` | 2A2F eager, graph, graph + DBO, graph + MTP on the FFN service |

These cases used 7 to 128 GSM8K questions and show that the path works, not its
accuracy. Accuracy was measured separately for Gemma 4 only: 0.97 on 100
questions with the chat template, both natively on one GPU and on 2A2F graphs.

The CUDA runs above exclude `transport: nixl_afd` and unlisted model families.

## Ascend 950DT results

On the [pinned A5 stack](installation.md#ascend-npu-installation), AFD
`401ef2544977` passed all 12 standard single-host E2E entries that fit four
950DT cards. The [four-card commands](../tests/e2e/README.md#four-card-ascend-950dt)
use the repository defaults. Two native controls without AFD also served
a completion on each model, using DP4/TP1 decode graphs for V2-Lite and
TP4 eager for V4-Flash.

The checkpoints were `deepseek-ai/DeepSeek-V2-Lite` at `604d5664dddd` (BF16)
and `deepseek-ai/DeepSeek-V4-Flash` at `60d8d70770c6` (BF16 activations,
MXFP4 routed experts). Each split role used TP1, PCP1 and static expert
parallelism, with DP equal to its rank count. Graph means `FULL_DECODE_ONLY`.
The scores below use strict GSM8K matching with eight examples in the prompt.

| Model and connector | Deployment | Cases | Observed result |
| --- | --- | ---: | --- |
| V2-Lite native baseline | DP4 graph | 1 | 2/7 |
| V2-Lite CAMP2P | 2A2F and 2A1F, each eager and graph | 4 | 2/7 each |
| V2-Lite CAMP2P | Graph + DBO on 2A2F and 2A1F | 2 | 7/24 each, both roles replayed two stages |
| V2-Lite CAMP2P | 2A2F eager + DBO, standalone CLI | 1 | 7/24 |
| V4-Flash CAMP2P | 2A2F graph, gate on FFN | 1 | 10/10 nonempty replies and live graph replay on all four ranks |
| V4-Flash Mega | 2A2F eager, standalone CLI | 1 | 10/10 concurrent answers correct |
| V4-Flash Mega | 2A2F eager, Attention DBO off and on | 2 | Each passed 65 decode checks, 285/300 GSM8K (95%) and 64/64 prefill requests |

All three Mega entries exited gracefully. The other nine entries, including
the native graph baseline, logged internal forced termination during
shutdown. The commands exited zero and the device and port checks passed
after each case. This is limited functional evidence. Full GSM8K (1,319
questions), long runs, equivalent native throughput and whole-fabric
isolation were not tested. The [Mega qualification guide](npu/MEGA_QUALIFICATION.md#evidence-status)
separates model tests from operator precision and timing.

## Earlier validation

The following records apply to `vLLM 0.34.0`.

- **CUDA**: single-node H20-3e 300-sample GSM8K runs covering five DeepEP M2N
  scenarios each for DeepSeek-V2-Lite and Qwen3-30B-A3B
  ([0.34 GPU upgrade record](https://github.com/vllm-project/afd-plugin/pull/617)).
- **Ascend A3**: V2-Lite Graph + DBO (2A1F/2A2F), DeepSeek-V4-Flash W4A8
  cross-pod and interleaved Async CAM layouts, and a DSpark PD Graph run
  ([0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651);
  full NPU E2E/accuracy qualification tracked in
  [RFC #613](https://github.com/vllm-project/afd-plugin/issues/613)).

## Validation limits

- The earlier H20-3e comparisons used the first 300 GSM8K questions.
  They do not establish full-dataset accuracy, numerical equivalence or
  performance improvement.
- On CUDA, a stopping FFN can log `Collective WorkNCCL(... OpType=RECV ...)
  raised the following async exception: NCCL error: unhandled system error`.
  This is harmless during FFN shutdown: the FFN aborts its idle control receive,
  and PyTorch's NCCL watchdog can report that abort as an error. At any other
  time, treat the message as a real failure.
- On H20, native V4 DBO on vLLM 0.34 failed during warmup due to an unaligned
  positions tensor in the CUDA CuTeDSL compressor.
- The synchronous V4-Flash 2A2F gate checks for nonempty replies. In this
  950DT run a separate check found 10/10 correct answers with `stop`.
  Earlier A5 runs produced wrong answers. Neither the smoke gate nor one
  correct run establishes general numerical correctness. See the
  [E2E limits](../tests/e2e/README.md#dsv4-flash-sync-camp2p-concurrent-requests-local-4-8-or-16-npus).
- GPU/NPU rank topology and connector resource rules are owned by
  [connector contracts](design/module/connector_contracts.md). No canonical
  CUDA container image is recorded.

# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| GLM-5.x (`GlmMoeDsaForCausalLM`) | CUDA DeepEP M2N with the `afdep` transport (not run on `nixl_afd`) on vLLM's NVIDIA DSA model, Attention TP1, MXFP4 (Humming on SM90, TRT-LLM on SM100) or block-128 FP8 experts; MTP on the Attention ranks; DBO eager or graph with decode-only micro-batching, with or without MTP. Rejects P2P, Attention TP > 1, PP, SP MoE, micro-batched prefill and the `vllm serve` FFN Worker (the FFN runs on the standalone FFN service). Ascend keeps the DeepSeek V2-derived path. Prefill/decode disaggregation: native prefill with an AFD decode over NIXL, on several nodes ([GLM-5.3 recipes](../recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/README.md)). |
| DeepSeek V4 Flash | CUDA P2P or DeepEP M2N, or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
| DeepSeek V4.1 | Ascend NPU text-only with `--language-model-only`, PP=1, and synchronous CAMP2P with gate on FFN; Engram rejects native DBO/ubatching and Async CAM layered extraction is rejected at admission. Historical synchronous CAMP2P evidence covers the [PR #693](https://github.com/vllm-project/afd-plugin/pull/693#issuecomment-7436626161) A5 4A4F eager/graph smoke at `f79caf8` (identical content, with Engram and ACL graph on Attention only; earlier full GSM8K/performance runs were on `6c9adc2`) without claiming native numerical parity. Historical Async non-layered A1/F12 W8A8 evidence is in PR #534; Async CAM layered execution is not hardware-qualified. |
| DeepSeek V4.1 Flash | Ascend A5 Async Mega, text-only eager TP1. Attention supports prefill CP and two DBO microbatches with bounded replay and Engram. FFN uses static EP and PCP1. This eight-card layout has no device result on the current stack. See the [V4.1 Flash recipe](../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md). On CUDA: DeepEP M2N with the FFN on the standalone FFN service only; text-only, Attention TP1 with `--no-swa-bounded-replay`, no DBO, and the MXFP4 experts on the kernel vLLM's `auto` picks (Humming on SM90) or on Marlin (`--moe-backend marlin`). DSpark speculative decoding, with the checkpoint's own drafter, runs on Attention. See the [V4.1 Flash GPU recipes](../recipe/gpu/DeepEPM2NAFDConnector/deepseek_v41_flash/README.md). |
| Gemma 4 MoE | CUDA text-only with `--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'`, DeepEP M2N only: Attention runs vLLM's model and routes, the FFN runs only the experts; the E2E cases and 2A2F recipes put the FFN on the standalone FFN service. Attention TP1 only. Rejects P2P, DBO/ubatching, quantized checkpoints, the dense sizes, speculative decoding, LoRA and NPU. Evidence on vLLM 0.34.0 and 4x H100 (google/gemma-4-26B-A4B-it): native DP4 eager/graph and DeepEP M2N 2A2F eager/graph on the standalone FFN service pass the GSM8K-7 smoke gate, all with `--attention-backend TRITON_ATTN`, because vLLM's default FA4 attention on H100 corrupts Gemma 4 output even without AFD. No performance claim is made. |
| Qwen3 MoE | CUDA; P2P gates on FFN, DeepEP M2N gates on Attention. Rejects sequence-parallel MoE, EPLB, PP, speculative decoding, LoRA and NPU. |
| Qwen3.5 / Qwen3.6 MoE | CUDA text-only with `--language-model-only`; evidence covers Qwen3.6-35B-A3B native DP4/TP1/EP4, synchronous AFD 2A1F eager/graph, and DeepEP M2N 2A2F eager/graph/Attention TP2 on the FFN Worker and the standalone FFN service. DeepEP M2N gates on Attention, which also runs the gated shared expert. GDN DBO, PP, async and multi-node execution are unsupported; NPU/multimodal are unsupported or unverified, quantization is unverified, and no performance claim is made. |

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

- Four H20-3e GPUs passed the 11 DeepSeek-V2-Lite ready/merge cases and
  all 10 [weekly E2E cases](../tests/e2e/README.md#weekly-gsm8k). These
  covered native, P2P and NCCL M2N execution on V2-Lite, native and P2P
  on Qwen3 and Qwen3.6, and Qwen3 `afdep` M2N graph + DBO with both the
  FFN Worker and the standalone FFN service. All 21 shut down gracefully.
- Four Ascend 950DT NPUs passed all [12 single-host cases](../tests/e2e/README.md#four-card-ascend-950dt).
  V2-Lite CAMP2P graph + DBO scored 6/24 on 2A1F (8/24 on a separate
  repeat) and 7/24 on 2A2F. V4-Flash Mega scored 286/300 with DBO off
  and on. The three Mega cases shut down gracefully. The other nine,
  including the native control, logged internal forced termination.

| Platform/path | Execution | Ubatching | Routing/quantization limits | Evidence |
| --- | --- | --- | --- | --- |
| CUDA V2 + `P2pNcclAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph | Exactly two native microbatches; Attention DP1 or DP > 1 | Model-specific gate placement; PP/CP, elastic EP, EPLB, SP MoE, and compile SP rejected; role ranks equal DP x TP | Source-specific GPU validation is linked below; coverage is limited to the recorded model/topology combinations. DeepSeek-V2-Lite has known DBO shutdown failures. Qwen3.5/3.6 GDN DBO is unsupported. |
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer (`transport: afdep` or `nixl_afd`), SM80 or newer (`transport: nccl`, token-major receive only) | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, GLM-5.x at Attention TP1 (`afdep` transport only so far), DeepSeek-V4 at Attention TP1 (V4-Flash with `--moe-backend auto` or `marlin`), text-only Qwen3.5/3.6 MoE without DBO, text-only DeepSeek-V4.1 at Attention TP1 without DBO (DSpark speculative decoding on Attention only), or text-only Gemma 4 MoE at Attention TP1 without DBO; `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all; the FFN runs the modular experts kernel vLLM builds for `--moe-backend` (monolithic kernels rejected; GLM-5.3 MXFP4 experts run Humming on SM90 and TRT-LLM on SM100, the latter with the BF16 payload); BF16 or block-128 FP8 payload, chosen from the FFN's kernels: FP8 when every layer's kernel takes block-128 FP8 input (on block-FP8 experts `auto` picks DeepGEMM on Hopper), else BF16; `Standard`-format kernels only Marlin (`--moe-backend marlin`, `standard` wire); EPLB, PP/CP and SP MoE rejected; `transport` `afdep` (afdEP-comm, default), `nccl` (NCCL point-to-point) or `nixl_afd` (NIXL AFD mode, experimental, NIXL's `dev/nixl_afd` branch, under review in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)): `num_sms`, `num_qps` and `network` ignored with a warning, `combine_sm_handoff` stays off, hidden size divisible by 256 | vLLM 0.34.0 on 4x H100 unless noted. Qwen3-30B-A3B, DeepSeek-V2-Lite and Qwen3.6-35B-A3B: M2N and FFN-service E2E with Triton (BF16) and DeepGEMM (block FP8) ([PR 680](https://github.com/vllm-project/afd-plugin/pull/680); [V2-Lite](../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) and [Qwen3.6](../tests/e2e/models/qwen3_6/test_qwen3_6.py) E2E definitions). DeepSeek-V4-Flash: 2A2F eager and graph on the FFN service, on Humming at `f33ca30`, token logprobs checked against native vLLM ([E2E definitions](../tests/e2e/models/deepseek_v4_flash/test_gpu.py); passed on Marlin in [PR 731](https://github.com/vllm-project/afd-plugin/pull/731) (`ee9bde6`) after the FFN's `wires/` prepare/finalize, which the FFN Worker runs in [PR 685](https://github.com/vllm-project/afd-plugin/pull/685) predate). DeepSeek-V4.1-Flash on 6x H100: 2A4F eager and graph on the FFN service, on Humming at `f33ca30` and on Marlin at `c52a8b1`, token logprobs checked against native DP6, and DSpark on Attention ([E2E definitions](../tests/e2e/models/deepseek_v41_flash/test_gpu.py)). GLM-5.3 MXFP4xFP8 M2N 4A4F on the FFN service, two GB200 trays, TRT-LLM experts, BF16 payload, with [PR 765](https://github.com/vllm-project/afd-plugin/pull/765): GSM8K eager 0.940 and graph 0.945 (200 samples), graph + DBO 0.92 (64), graph + MTP 0.90 (50), graph + MTP + DBO 0.91 (64) ([E2E definitions](../tests/e2e/models/glm_5_3/test_glm_5_3.py)). Not run on the FFN service: Humming on SM90, block-128 FP8 experts, eager DBO. Historical GLM-5.3 on 8x H200 (vLLM 0.32.0, before PR 680), GSM8K-200: native eager 0.925, M2N 4A4F eager 0.930, graph 0.935, graph + MTP 0.92, eager + DBO 0.93. Gemma 4 26B-A4B: FFN-service E2E ([E2E definitions](../tests/e2e/models/gemma4/test_gemma4.py)). [GPU connector device tests](../tests/gpu/README.md). `nccl` ([PR 754](https://github.com/vllm-project/afd-plugin/pull/754)) at `f0964e5b`: 18/18 device tests, all seven `nccl` E2E cases on GSM8K-100, and the ready/merge gate case on 4x L4. `nixl_afd` ([PR 686](https://github.com/vllm-project/afd-plugin/pull/686); NIXL `2208e0bb` to `2df93f25`): the device tests and Qwen3-30B-A3B E2E on 4x H100 in one NVLink domain, and the multi-pod E2E on two GB200 nodes. Historical vLLM 0.30: Qwen3-30B-A3B 2A2F GSM8K E2E on H100, H200 and GB200, and with Attention and FFN on separate nodes. |
| Ascend V2 + `CAMP2pAFDConnector` | Eager, `FULL`, or `FULL_DECODE_ONLY` native V2 ACL Graph | Eager or graph native DBO with two ubatches and Attention DP > 1; plain MLA graph DBO requires `FULL_DECODE_ONLY` | `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1 (DBO needs Attention DP > 1 with two ubatches); `connector_extra_config.quant_mode` may be `0`, or `4` for the MXFP8 transport (equal Attention/FFN rank counts, at least three AIV cores, `a2e` build that takes `x_scale` and `quant_mode`); PP/CP, elastic EP and EPLB rejected; model-specific SP policy; role ranks equal DP x TP | [950DT results](#ascend-950dt-results) for V2-Lite and V4-Flash on BF16 transport. `quant_mode=4` and gate-on-Attention have no hardware result on this stack. |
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
and FFN GPUs, one DP rank each. TP2 cases run Attention as DP1/TP2, and the FFN
as DP1/TP2 on P2P and DP2/TP1 on M2N.

The cases ran on the plugin code of AFD commit `ebbf1879`, except:

- DeepSeek-V2-Lite P2P 2A2F eager, graph and TP2 graph + DBO, its four `nccl`
  cases, and Qwen3-30B-A3B P2P 2A1F eager ran on `eca1e529`, as did the unit
  suite.
- The DeepSeek-V2-Lite four-pod cases ran on an earlier commit of this upgrade.

The async-DP launch and engine shutdown patches changed after those commits.
The plugin code of `584cd9a8`, which has that change, ran the unit suite and
these DeepSeek-V2-Lite cases again: P2P 2A1F eager and graph + DBO, P2P 2A2F TP2
graph + DBO, and DeepEP M2N `afdep` 2A2F graph on the FFN Worker and the FFN
service.

| Model | Connector | Layout and modes |
| --- | --- | --- |
| DeepSeek-V2-Lite | P2P | 1A1F eager, graph; 2A1F eager, graph, graph + DBO; 2A2F eager, graph, each with and without DBO; 2A2F TP2 eager, graph, graph + DBO |
| DeepSeek-V2-Lite | P2P, four pods | 2A2F graph, graph + DBO |
| DeepSeek-V2-Lite | DeepEP M2N, `afdep` | 2A2F eager, graph, graph + DBO, eager TP2, graph TP2; FFN Worker and FFN service |
| DeepSeek-V2-Lite | DeepEP M2N, `nccl` | 2A2F eager, graph, graph + DBO, graph TP2 on the FFN service |
| Qwen3-30B-A3B | P2P | 2A1F eager, graph, graph + DBO |
| Qwen3-30B-A3B | DeepEP M2N, `afdep` | 2A2F eager, graph, graph + DBO, eager TP2, graph TP2; FFN Worker and FFN service; FP8 experts on the service |
| Qwen3-30B-A3B | DeepEP M2N, `afdep`, two nodes | 2A2F eager, graph, graph + DBO; FFN Worker and FFN service |
| Qwen3-30B-A3B | DeepEP M2N, `nccl` | 2A2F eager, graph, graph + DBO on the FFN service |
| Qwen3.6-35B-A3B | P2P | 2A1F eager, graph |
| Qwen3.6-35B-A3B | DeepEP M2N, `afdep` | 2A2F eager, graph, graph TP2; FFN Worker and FFN service |
| DeepSeek-V4-Flash | P2P | 2A2F eager, graph, each with and without DBO |
| DeepSeek-V4-Flash | DeepEP M2N, `afdep` | 2A2F eager, graph on the FFN service |
| Gemma 4 26B-A4B | DeepEP M2N, `afdep` | 2A2F eager, graph on the FFN service |

These cases used 7 to 128 GSM8K questions and show that the path works, not its
accuracy. Accuracy was measured separately:

| Model | Questions | Native, one GPU | AFD graph | AFD graph + DBO |
| --- | --- | --- | --- | --- |
| DeepSeek-V2-Lite, P2P 2A1F | 1319 | 0.369 | 0.378 | 0.372 |
| Qwen3-30B-A3B, P2P 2A1F | 1319 | 0.917 | 0.917 | 0.922 |
| Gemma 4, M2N 2A2F, chat template | 100 | 0.97 | 0.97 | Not run |

For the 1319-question runs, native and AFD both serve 8 sequences per rank with
decode-only graphs.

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

- **CUDA**: single-node H20-3e 300-sample GSM8K runs covering V4 Flash AFD
  eager/graph DBO and five DeepEP M2N scenarios each for DeepSeek-V2-Lite and
  Qwen3-30B-A3B, plus carried-forward V2-Lite, Qwen3, Qwen3.6, and V4 Flash
  gates ([0.34 GPU upgrade record](https://github.com/vllm-project/afd-plugin/pull/617)).
- **Ascend A3**: V2-Lite Graph + DBO (2A1F/2A2F), DeepSeek-V4-Flash W4A8
  cross-pod and interleaved Async CAM layouts, and a DSpark PD Graph run
  ([0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651);
  full NPU E2E/accuracy qualification tracked in
  [RFC #613](https://github.com/vllm-project/afd-plugin/issues/613)).

## MiniMax-M3 Ascend A5 evidence

The [2026-12-27 author report](https://github.com/vllm-project/afd-plugin/pull/694#issuecomment-8113530585)
records eight-A5 4A4F execution at `a0c1c9a5`: Attention DP4/TP1 and FFN
DP4/TP1, `Minimax-M3.1-Flash-w4a4-1028_0`, FFN-side routing, mode 0, DBO off
and native `auto` KV without an explicit `--kv-cache-dtype` override.

That author report was collected on the previous runtime pair (vLLM 0.34.0
`62d4bc3c`, vLLM-Ascend `7dcdb690`). The current main target is vLLM 0.36.0
`770a0d5e` with vLLM-Ascend `86f638ed`; a current-main A5 rerun is still
required.

The managed [MiniMax E2E cases](../tests/e2e/models/minimax_m3/test_sync_camp2p_npu.py)
use `CompletionTask(check_answer=False)` for four concurrent non-empty chat
responses, a graph probe for graph cases, and strict cleanup. They do not run
GSM8K or check answer correctness.

| 4A4F case | Startup / chat | Graph replay | Strict cleanup | `acceptance_passed` |
| --- | --- | --- | --- | --- |
| Eager | Passed; 4/4 non-empty responses | Not applicable | Failed; forced SIGKILL after the 20 s SIGTERM timeout | `false` |
| `FULL_DECODE_ONLY` graph | Passed; 4/4 non-empty responses | Recorded on all four Attention and all four FFN DP ranks | Failed; forced SIGKILL after the 20 s SIGTERM timeout | `false` |

**Device qualification: HOLD.** Both cases required forced stop and retain
`acceptance_passed=false`; generation and graph replay do not establish a
strict-cleanup pass.

The author separately reports AISBench `vllm_api_general_chat`, 0-shot CoT chat
GSM8K-100 at **96.00%**, with 100/100 responses and zero request failures.
This is independent accuracy evidence, not a GSM8K result from the managed
E2E cases. The recorded native auto-KV control also scored 96.00% and showed
the same main-PID SIGTERM shutdown behavior.

The four-device 2A2F eager run failed while loading FFN experts; its graph
case was not started. For this checkpoint, FFN EP2 assigns 64 experts per
rank across 57 MoE layers: routed weights alone require **96.1875 GiB per
FFN rank**, exceeding the **91.75 GiB** reported device capacity, before
scales, shared/dense weights and runtime buffers. Reducing the batch or KV
budget does not remove this weight-capacity limit; see the
[capacity calculation and observed OOM](https://github.com/vllm-project/afd-plugin/pull/694#discussion_r5059354398).
These manual/periodic cases require a checkpoint that fits their topology;
the eight-device result does not replace the four-device cases or the
existing four-device CUDA PR gate.

The [2026-12-03 manual 4A4F report](https://github.com/vllm-project/afd-plugin/pull/694#issuecomment-7384112728)
at `2f0b0271` used FP8 KV and recorded graph GSM8K 94.39%. It retains its
original build scope.

## Validation limits

- The earlier H20-3e comparisons used the first 300 GSM8K questions.
  They do not establish full-dataset accuracy, numerical equivalence or
  performance improvement.
- On CUDA, DeepSeek-V2-Lite TP2 Graph + DBO and DP2 eager DBO can require force
  killing during shutdown; inference success does not imply graceful exit.
- On CUDA, a stopping FFN can log `Collective WorkNCCL(... OpType=RECV ...)
  raised the following async exception: NCCL error: unhandled system error`.
  This is harmless during FFN shutdown: the FFN aborts its idle control receive,
  and PyTorch's NCCL watchdog can report that abort as an error. At any other
  time, treat the message as a real failure.
- On H20, native V4 DBO controls on vLLM 0.34 failed during warmup due to an
  unaligned positions tensor in the CUDA CuTeDSL compressor; passing native V4
  controls use eager and Graph without DBO.
- The synchronous V4-Flash 2A2F gate checks for nonempty replies. In this
  950DT run a separate check found 10/10 correct answers with `stop`.
  Earlier A5 runs produced wrong answers. Neither the smoke gate nor one
  correct run establishes general numerical correctness. See the
  [E2E limits](../tests/e2e/README.md#dsv4-flash-sync-camp2p-concurrent-requests-local-4-8-or-16-npus).
- GPU/NPU rank topology and connector resource rules are owned by
  [connector contracts](design/module/connector_contracts.md). No canonical
  CUDA container image is recorded.

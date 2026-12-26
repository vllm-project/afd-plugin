# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| MiniMax-M3 / MiniMax-M3.1-Flash | Ascend NPU only, synchronous CAMP2P, FFN-side routing, mode 0; text and VL aliases (VL requires `--language-model-only`). Eager and `FULL_DECODE_ONLY` graph; DBO/ubatching, SP MoE, EPLB, PP, speculative decoding and LoRA rejected. PCP and Async CAM/Mega are outside qualification. [TP1 4A4F recipe](../recipe/npu/CAMP2pAFDConnector/minimax_m3_flash/README.md). |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| GLM-5.x (`GlmMoeDsaForCausalLM`) | CUDA DeepEP M2N with the `afdep` transport (not run on `nixl_afd`) on vLLM's NVIDIA DSA model, Attention TP1, MXFP4 (Humming on SM90, TRT-LLM on SM100) or block-128 FP8 experts; MTP on the Attention ranks; DBO eager or graph with decode-only micro-batching, with or without MTP. Rejects P2P, Attention TP > 1, PP, SP MoE, micro-batched prefill and the `vllm serve` FFN Worker (the FFN runs on the standalone FFN service). Ascend keeps the DeepSeek V2-derived path. Prefill/decode disaggregation: native prefill with an AFD decode over NIXL, on several nodes ([GLM-5.3 recipes](../recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/README.md)). |
| DeepSeek V4 Flash | CUDA P2P or DeepEP M2N, or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
| DeepSeek V4.1 | Ascend NPU text-only with `--language-model-only`, PP=1, and synchronous CAMP2P with gate on FFN; Engram rejects native DBO/ubatching and Async CAM layered extraction is rejected at admission. Synchronous CAMP2P evidence covers the [PR #693](https://github.com/vllm-project/afd-plugin/pull/693#issuecomment-7436626161) A5 4A4F eager/graph smoke at `f79caf8` (identical content, with Engram and ACL graph on Attention only; earlier full GSM8K/performance runs were on `6c9adc2`) without claiming native numerical parity. Historical Async non-layered A1/F12 W8A8 evidence is in PR #534; Async CAM layered execution is not hardware-qualified. |
| DeepSeek V4.1 Flash | Ascend A5 Async Mega, text-only eager TP1. Attention supports prefill CP and two DBO microbatches with bounded replay and Engram. FFN uses static EP and PCP1. See the [V4.1 Flash recipe](../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md). |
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

| Platform/path | Execution | Ubatching | Routing/quantization limits | Evidence |
| --- | --- | --- | --- | --- |
| CUDA V2 + `P2pNcclAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph | Exactly two native microbatches; Attention DP1 or DP > 1 | Model-specific gate placement; PP/CP, elastic EP, EPLB, SP MoE, and compile SP rejected; role ranks equal DP x TP | Source-specific GPU validation is linked below; coverage is limited to the recorded model/topology combinations. DeepSeek-V2-Lite has known DBO shutdown failures. Qwen3.5/3.6 GDN DBO is unsupported. |
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer (`transport: afdep` or `nixl_afd`), SM80 or newer (`transport: nccl`, token-major receive only) | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, GLM-5.x at Attention TP1 (`afdep` transport only so far), DeepSeek-V4 at Attention TP1 (V4-Flash with `--moe-backend marlin`), text-only Qwen3.5/3.6 MoE without DBO, or text-only Gemma 4 MoE at Attention TP1 without DBO; `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all; the FFN runs the modular experts kernel vLLM builds for `--moe-backend` (monolithic kernels rejected; GLM-5.3 MXFP4 experts run Humming on SM90 and TRT-LLM on SM100, the latter with the BF16 payload); BF16 or block-128 FP8 payload, chosen from the FFN's kernels: FP8 when every layer's kernel takes block-128 FP8 input (on block-FP8 experts `auto` picks DeepGEMM on Hopper), else BF16; `Standard`-format kernels only Marlin (`--moe-backend marlin`, `standard` wire); EPLB, PP/CP and SP MoE rejected; `transport` `afdep` (afdEP-comm, default), `nccl` (NCCL point-to-point) or `nixl_afd` (NIXL AFD mode, experimental, NIXL's `dev/nixl_afd` branch, under review in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)): `num_sms`, `num_qps` and `network` ignored with a warning, `combine_sm_handoff` stays off, hidden size divisible by 256 | vLLM 0.34.0: device tests and E2E GSM8K pass with the FFN on the Worker (`afd-deepep-m2n-*`) and on the standalone FFN service (`afd-deepep-m2n-faas-*`, `afd-deepep-m2n-nccl-*`); GSM8K results are in [PR 680](https://github.com/vllm-project/afd-plugin/pull/680). At `f0964e5b` the `nccl` device suite passes 18/18 ([`tests/gpu`](../tests/gpu/README.md)) and all seven `nccl` cases pass GSM8K-100 ([`tests/e2e`](../tests/e2e/README.md#deepep-m2n-scenarios)). DeepSeek-V4-Flash 2A2F Marlin passes [E2E](../tests/e2e/models/deepseek_v4_flash/test_gpu.py) on the FFN service, comparing token logprobs with native vLLM, in [PR 731](https://github.com/vllm-project/afd-plugin/pull/731) (`ee9bde6`), after the FFN's `wires/` prepare/finalize, which the manual FFN Worker runs in [PR 685](https://github.com/vllm-project/afd-plugin/pull/685) predate. Historical vLLM 0.30 Qwen3-30B-A3B 2A2F passes single- and two-node. GLM-5.3 MXFP4xFP8 M2N 4A4F on the FFN service, two GB200 trays, TRT-LLM experts, BF16 payload, with [PR 765](https://github.com/vllm-project/afd-plugin/pull/765): GSM8K eager 0.940 and graph 0.945 (200 samples), graph + DBO 0.92 (64), graph + MTP 0.90 (50), graph + MTP + DBO 0.91 (64) ([E2E definitions](../tests/e2e/models/glm_5_3/test_glm_5_3.py)). Not run on the FFN service: Humming on SM90, block-128 FP8 experts, eager DBO. Historical GLM-5.3 on 8x H200 (vLLM 0.32.0, before PR 680), GSM8K-200: native eager 0.925, M2N 4A4F eager 0.930, graph 0.935, graph + MTP 0.92, eager + DBO 0.93. Gemma 4 26B-A4B: FFN-service E2E with Triton (BF16, token-major receive) on 4x H100, [E2E definitions](../tests/e2e/models/gemma4/test_gemma4.py). `afd-deepep-m2n-nccl-graph-dbo-2a2f` is the ready/merge gate on 4x L4 and passed there at `f0964e5b` (GSM8K smoke). `nixl_afd` ([PR 686](https://github.com/vllm-project/afd-plugin/pull/686)), NIXL `2208e0bb` (before #2917; run as `nixl_ep`, an earlier revision of PR 686), 4x H100 in one NVLink domain: the GPU connector device tests and the Qwen3-30B-A3B 2A2F DeepEP M2N and FFN-service GSM8K E2E cases (eager, graph, graph + DBO, Attention TP2 eager and graph). NIXL `6adb45ed` (`dev/nixl_afd`), PR 686 before #734, 4x H100 in one NVLink domain: the same GPU device tests and E2E cases. NIXL `2df93f25` (`dev/nixl_afd`), PR 686 after #734, 4x H100 in one NVLink domain: the same GPU device tests. NIXL `2df93f25`, two GB200 nodes in two NVLink domains: the Qwen3-30B-A3B multi-pod 2A2F GSM8K E2E cases. |
| Ascend V2 + `CAMP2pAFDConnector` | Eager, `FULL`, or `FULL_DECODE_ONLY` native V2 ACL Graph | Eager or graph native DBO with two ubatches and Attention DP > 1; plain MLA graph DBO requires `FULL_DECODE_ONLY` | `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1 (DBO needs Attention DP > 1 with two ubatches); `connector_extra_config.quant_mode` may be `0`, or `4` for the MXFP8 transport (equal Attention/FFN rank counts, at least three AIV cores, `a2e` build that takes `x_scale` and `quant_mode`); PP/CP, elastic EP and EPLB rejected; model-specific SP policy; role ranks equal DP x TP | The [0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651) covers V2-Lite Graph + DBO in 2A1F and 2A2F. Earlier Lite evidence is linked below. `quant_mode=4` has no device run in this repository yet. |
| Ascend V2 + `CAMAsyncAFDConnector` | Eager or native decode graph on Attention; layered FFN eager or FULL | Two native DBO microbatches on Attention, including DP1 and with FFN FULL; FFN stays outside the native DBO schedule | Experimental DeepSeek-V4 W4A8/W8A8 on A3/910C; `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`; PP/CP unsupported; plugin-owned async CAM ops required | The [0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651) covers DeepSeek-V4-Flash W4A8 cross-pod and interleaved Async CAM layouts and a DSpark PD Graph run. |
| Ascend V2 + `CAMAsyncMegaAFDConnector` | Eager on both roles | Native DBO on Attention sharing one window per rank | Experimental DeepSeek-V4-Flash and text-only DeepSeek-V4.1-Flash MXFP4 on Ascend A5; `async_dp=true`, `compute_gate_on_attention=true`, `enable_fused_mc2=0`, static EP, BF16 activations; bundled 950 Mega ops required | Host unit tests only on vLLM 0.34.0; A5 build, accuracy and E2E qualification remain pending. See [CAM async Mega guide](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md). |

Async CAM supports DeepSeek-V4 with static EP, PP=PCP=DCP=1, Attention-local
SP, and Attention `enable_shared_expert_dp=true` with EP and TP > 1.
DeepSeek-V2/V2-Lite and standard DeepSeek-V3.2 are unsupported by Async CAM;
finegrained TP and native MTP/draft paths other than DeepSeek-V4 DSpark are
excluded. DSpark supports eager or native decode graphs on Attention and
layered FFN FULL, without DBO; see
[MRV2 deployment](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#modelrunnerv2-deployment).

Current `vLLM 0.34.0` validation records (see [installation](installation.md)
for exact stack pins):

- **CUDA**: single-node H20-3e 300-sample GSM8K runs covering V4 Flash AFD
  eager/graph DBO and five DeepEP M2N scenarios each for DeepSeek-V2-Lite and
  Qwen3-30B-A3B, plus carried-forward V2-Lite, Qwen3, Qwen3.6, and V4 Flash
  gates ([0.34 GPU upgrade record](https://github.com/vllm-project/afd-plugin/pull/617)).
- **Ascend A3**: V2-Lite Graph + DBO (2A1F/2A2F), DeepSeek-V4-Flash W4A8
  cross-pod and interleaved Async CAM layouts, and a DSpark PD Graph run
  ([0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651);
  full NPU E2E/accuracy qualification tracked in
  [RFC #613](https://github.com/vllm-project/afd-plugin/issues/613)).

## Validation limits

MiniMax has a historical manual A5 4A4F report in
[PR 694](https://github.com/vllm-project/afd-plugin/pull/694): W4A4 MXFP4
MiniMax-M3.1-Flash, FP8 KV, vLLM 0.34.0 / vLLM-Ascend `7dcdb690`, eager/graph
generation and graph GSM8K 94.39 on 2026-12-03. That record retains its
original build scope. The new [MiniMax E2E definitions](../tests/e2e/models/minimax_m3/test_sync_camp2p_npu.py)
provide a four-device native control, eager/graph 2A2F and eight-device
eager/graph 4A4F cases using native `auto` KV defaults; they are lifecycle and
chat-liveness checks, not GSM8K gates. Accuracy is measured separately with
AISBench 0-shot chat: the current-revision native auto-KV control scored 96.00
on GSM8K-100. Device execution of the 2A2F/4A4F cases is pending; 2A2F eager
hit an FFN W4A4 OOM and strict cleanup still failed. They require a checkpoint
that fits the selected topology and do not replace the existing four-device
CUDA PR gate.

- GPU accuracy evidence covers selected first-300 GSM8K comparisons, not
  full-dataset accuracy, numerical equivalence, or performance improvement.
- DeepSeek-V2-Lite TP2 Graph + DBO and DP2 eager DBO can require force
  killing during shutdown; inference success does not imply graceful exit.
- On H20, native V4 DBO controls on vLLM 0.34 failed during warmup due to an
  unaligned positions tensor in the CUDA CuTeDSL compressor; passing native V4
  controls use eager and Graph without DBO.
- Synchronous DSV4 profiles remain smoke-only, with known incorrect A5
  concurrent answers; see their
  [E2E limits](../tests/e2e/README.md#dsv4-flash-sync-camp2p-concurrent-requests-local-4-8-or-16-npus).
- GPU/NPU rank topology and connector resource rules are owned by
  [connector contracts](design/module/connector_contracts.md). No canonical
  CUDA container image is recorded.

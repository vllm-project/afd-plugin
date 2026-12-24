# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| GLM-5.x (`GlmMoeDsaForCausalLM`) | CUDA DeepEP M2N with the `afdep` transport (not run on `nixl_afd`) on vLLM's NVIDIA DSA model, Attention TP1, MXFP4 (Humming on SM90, TRT-LLM on SM100) or block-128 FP8 experts; MTP on the Attention ranks; DBO eager or graph with decode-only micro-batching, with or without MTP. Rejects P2P, Attention TP > 1, PP, SP MoE, micro-batched prefill and the `vllm serve` FFN Worker (the FFN runs on the standalone FFN service). Ascend keeps the DeepSeek V2-derived path. Launch recipes (TP1 Attention with the standalone M2N FFN service) follow in a separate PR; until then, see the [E2E definitions](../tests/e2e/models/glm_5_3/test_glm_5_3.py). |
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
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, GLM-5.x at Attention TP1 (`afdep` transport only so far), DeepSeek-V4 at Attention TP1 (V4-Flash with `--moe-backend marlin`), text-only Qwen3.5/3.6 MoE without DBO, or text-only Gemma 4 MoE at Attention TP1 without DBO; `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all; the FFN runs the modular experts kernel vLLM builds for `--moe-backend` (monolithic kernels rejected; GLM-5.3 MXFP4 experts run Humming on SM90 and TRT-LLM on SM100, the latter with the BF16 payload); BF16 or block-128 FP8 payload, chosen from the FFN's kernels: FP8 when every layer's kernel takes block-128 FP8 input (on block-FP8 experts `auto` picks DeepGEMM on Hopper), else BF16; `Standard`-format kernels only Marlin (`--moe-backend marlin`, `standard` wire); EPLB, PP/CP and SP MoE rejected; `transport` `afdep` (afdEP-comm, default) or `nixl_afd` (NIXL AFD mode, experimental, NIXL's `dev/nixl_afd` branch, under review in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)): `num_sms`, `num_qps` and `network` rejected, `combine_sm_handoff` stays off, hidden size divisible by 256 | vLLM 0.34.0 on 4x H100 ([PR 680](https://github.com/vllm-project/afd-plugin/pull/680)): Qwen3-30B-A3B, DeepSeek-V2-Lite and Qwen3.6-35B-A3B M2N and FFN-service E2E with Triton (BF16, token-major receive) and DeepGEMM (block FP8, expert-major receive). DeepSeek-V4-Flash 2A2F eager and graph with Marlin: [E2E definitions](../tests/e2e/models/deepseek_v4_flash/test_gpu.py) on the FFN service, which compare token logprobs with native vLLM; they passed in [PR 731](https://github.com/vllm-project/afd-plugin/pull/731) (`ee9bde6`), after the FFN's `wires/` prepare/finalize, which the manual FFN Worker runs in [PR 685](https://github.com/vllm-project/afd-plugin/pull/685) predate. Historical vLLM 0.30 Qwen3-30B-A3B 2A2F GSM8K E2E for eager, graph, graph + DBO, and Attention TP2 eager/graph on H100 and H200, and for eager, graph and graph + DBO on GB200; two-node 2A2F eager, graph and graph + DBO with Attention and FFN on separate nodes. DeepSeek-V2-Lite: [E2E definitions](../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py). GLM-5.3 MXFP4xFP8 on the FFN service ([E2E definitions](../tests/e2e/models/glm_5_3/test_glm_5_3.py)), vLLM 0.34.0, M2N 4A4F over `afdep` on two GB200 trays with the [PR 765](https://github.com/vllm-project/afd-plugin/pull/765) NVLink domain fix, TRT-LLM experts, BF16 payload and BF16 linear-layer inputs: GSM8K graph 0.92 (50 samples), graph + DBO 0.92 (64), graph + MTP 0.90 (50) and graph + MTP + DBO 0.91 (64), the MTP cases with 74-76% of drafted tokens accepted; GSM8K-200 at concurrency 32 eager 0.940 and graph 0.945, while the 50-sample eager case scored 0.80, below its 0.85 threshold. Humming on SM90, block-128 FP8 experts and eager DBO have not run on the FFN service. Historical GLM-5.3 MXFP4xFP8 runs, before PR 680 (the connector's own Marlin executor), on one 8 x H200 node (vLLM 0.32.0, afdEP-comm v1.1.0 on NCCL 2.30.7): GSM8K-200 native DP8 + EP eager 0.925, M2N 4A4F eager 0.930 and graph 0.935; with MTP (3 tokens) native graph 0.93 vs M2N graph 0.92, mean acceptance length 3.4-3.5 vs 3.4; DBO eager with decode-only micro-batching 0.93 (concurrency 32) and 0.91 (64), where micro-batched prefill dropped to 0.90 with garbled outputs and to 0.685 without per-micro-batch top-k. Qwen3.6-35B-A3B: [E2E definitions](../tests/e2e/models/qwen3_6/test_qwen3_6.py). Gemma 4 26B-A4B: FFN-service E2E with Triton (BF16, token-major receive) on 4x H100, [E2E definitions](../tests/e2e/models/gemma4/test_gemma4.py). [GPU connector device tests](../tests/gpu/README.md). `nixl_afd` ([PR 686](https://github.com/vllm-project/afd-plugin/pull/686)), NIXL `2208e0bb` (before #2917; run as `nixl_ep`, an earlier revision of PR 686), 4x H100 in one NVLink domain: the GPU connector device tests and the Qwen3-30B-A3B 2A2F DeepEP M2N and FFN-service GSM8K E2E cases (eager, graph, graph + DBO, Attention TP2 eager and graph). NIXL `6adb45ed` (`dev/nixl_afd`), PR 686 before #734, 4x H100 in one NVLink domain: the same GPU device tests and E2E cases. NIXL `2df93f25` (`dev/nixl_afd`), PR 686 after #734, 4x H100 in one NVLink domain: the same GPU device tests. NIXL `2df93f25`, two GB200 nodes in two NVLink domains: the Qwen3-30B-A3B multi-pod 2A2F GSM8K E2E cases. |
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

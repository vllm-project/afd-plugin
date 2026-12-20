# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| DeepSeek V4 Flash | CUDA P2P or DeepEP M2N, or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
| DeepSeek V4.1 | Ascend NPU text-only with `--language-model-only`, PP=1, and synchronous CAMP2P with gate on FFN; Engram rejects native DBO/ubatching and Async CAM layered extraction is rejected at admission. Synchronous CAMP2P evidence covers the [PR #693](https://github.com/vllm-project/afd-plugin/pull/693#issuecomment-7436626161) A5 4A4F eager/graph smoke at `f79caf8` (identical content, with Engram and ACL graph on Attention only; earlier full GSM8K/performance runs were on `6c9adc2`) without claiming native numerical parity. Historical Async non-layered A1/F12 W8A8 evidence is in PR #534; Async CAM layered execution is not hardware-qualified. |
| DeepSeek V4.1 Flash | Ascend A5 Async Mega, text-only eager TP1. Attention supports prefill CP and two DBO microbatches with bounded replay and Engram. FFN uses static EP and PCP1. See the [V4.1 Flash recipe](../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md). On CUDA, DeepEP M2N with the FFN on the standalone FFN service: text-only, Attention TP1 and `--no-swa-bounded-replay`, with the MXFP4 experts on Marlin (`--moe-backend marlin`); DBO, LoRA, MegaMoE, the specialized decode and any speculative decoding but the target checkpoint's own DSpark drafter are rejected (so is a speculative config with another `model` or `revision`); DSpark runs on Attention alone, with the drafter's experts whole on each Attention rank (`2a4f_graph_dspark_dp2tp1.sh`). CUDA evidence: vLLM 0.34.0 on 5x H100 at main `ea479930`, the E2E cases at 1A4F (one Attention rank) with a native DP5 control, and the 2A4F graph recipe at `LAYOUT=1A4F` under load. vLLM 0.34.0 on 6x H100 at `95c3d1f9` (main `521051b5`, with the FFN's `wires/` prepare/finalize): the checked-in native DP6 control and AFD 2A4F eager and graph cases each answered 20 of 20 concurrent requests exactly, with GSM8K 6/7, 6/7 and 7/7, and the 2A4F graph recipe served 192 of 192 bench requests. DSpark, on `95c3d1f9` plus the DSpark change committed as `a6197d45` (the same `afd_plugin/` tree and recipe script): the DSpark recipe with 128 sequences per Attention rank, at 1A4F on 5x H100 and 2A4F on 6x H100, scored 94% on 100 GSM8K questions (8-shot) and accepted 46-47% of drafted tokens, as plain vLLM with DSpark does. vLLM 0.34.0 on 6x H100 at `27fc4fdd`, with the token-logprob check and the DSpark E2E case: in two runs each, the AFD 2A4F eager and graph cases matched the native DP6 control's top-20 token logprobs within the E2E limits (0.86 to 0.90 of the candidates shared, 0.37 to 0.47 apart; native against native 0.87 to 0.90 at 0.39 to 0.45), and the DSpark case answered 20 of 20 exactly, scored GSM8K 6/7 and 7/7, and each Attention engine kept 51-55% of its draft tokens. |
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
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, DeepSeek-V4 at Attention TP1 (V4-Flash with `--moe-backend marlin`), text-only Qwen3.5/3.6 MoE without DBO, text-only DeepSeek-V4.1 at Attention TP1 without DBO (DSpark speculative decoding on Attention only), or text-only Gemma 4 MoE at Attention TP1 without DBO; `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all; the FFN runs the modular experts kernel vLLM builds for `--moe-backend` (monolithic kernels rejected); BF16 or block-128 FP8 payload, chosen from the FFN's kernels: FP8 when every layer's kernel takes block-128 FP8 input (on block-FP8 experts `auto` picks DeepGEMM on Hopper), else BF16; `Standard`-format kernels only Marlin (`--moe-backend marlin`, `standard` wire); EPLB, PP/CP and SP MoE rejected; `transport` `afdep` (afdEP-comm, default) or `nixl_afd` (NIXL AFD mode, experimental, NIXL's `dev/nixl_afd` branch, under review in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)): `num_sms`, `num_qps` and `network` rejected, `combine_sm_handoff` stays off, hidden size divisible by 256 | vLLM 0.34.0 on 4x H100 ([PR 680](https://github.com/vllm-project/afd-plugin/pull/680)): Qwen3-30B-A3B, DeepSeek-V2-Lite and Qwen3.6-35B-A3B M2N and FFN-service E2E with Triton (BF16, token-major receive) and DeepGEMM (block FP8, expert-major receive). DeepSeek-V4-Flash 2A2F eager and graph with Marlin: [E2E definitions](../tests/e2e/models/deepseek_v4_flash/test_gpu.py) on the FFN service, which compare token logprobs with native vLLM; manual FFN Worker runs in [PR 685](https://github.com/vllm-project/afd-plugin/pull/685). All V4-Flash GPU runs predate the FFN's `wires/` prepare/finalize, so V4-Flash on the `standard` wire is carried over rather than re-validated. Historical vLLM 0.30 Qwen3-30B-A3B 2A2F GSM8K E2E for eager, graph, graph + DBO, and Attention TP2 eager/graph on H100 and H200, and for eager, graph and graph + DBO on GB200; two-node 2A2F eager, graph and graph + DBO with Attention and FFN on separate nodes. DeepSeek-V2-Lite: [E2E definitions](../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py). Qwen3.6-35B-A3B: [E2E definitions](../tests/e2e/models/qwen3_6/test_qwen3_6.py). DeepSeek-V4.1-Flash: [E2E definitions](../tests/e2e/models/deepseek_v41_flash/test_gpu.py), run on 5x H100 (main `ea479930`) at 1A4F with a native DP5 control, and as checked in on 6x H100 at `95c3d1f9`, with the `wires/` prepare/finalize: native DP6 and AFD 2A4F eager and graph. At `27fc4fdd` the AFD cases also matched native DP6's token logprobs, and the DSpark case passed. Gemma 4 26B-A4B: FFN-service E2E with Triton (BF16, token-major receive) on 4x H100, [E2E definitions](../tests/e2e/models/gemma4/test_gemma4.py). [GPU connector device tests](../tests/gpu/README.md). `nixl_afd` ([PR 686](https://github.com/vllm-project/afd-plugin/pull/686)), NIXL `2208e0bb` (before #2917; run as `nixl_ep`, an earlier revision of PR 686), 4x H100 in one NVLink domain: the GPU connector device tests and the Qwen3-30B-A3B 2A2F DeepEP M2N and FFN-service GSM8K E2E cases (eager, graph, graph + DBO, Attention TP2 eager and graph). NIXL `6adb45ed` (`dev/nixl_afd`), PR 686 before #734, 4x H100 in one NVLink domain: the same GPU device tests and E2E cases. NIXL `2df93f25` (`dev/nixl_afd`), PR 686 after #734, 4x H100 in one NVLink domain: the same GPU device tests. NIXL `2df93f25`, two GB200 nodes in two NVLink domains: the Qwen3-30B-A3B multi-pod 2A2F GSM8K E2E cases. |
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

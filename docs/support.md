# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| DeepSeek V4 Flash | CUDA P2P or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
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
| CUDA V2 + `DeepEPM2NAFDConnector` | Eager or `FULL_DECODE_ONLY` native V2 CUDA Graph; SM90 or newer | Exactly two native microbatches, enabled on both roles; Attention DP1 or DP > 1, TP1 or TP2 | Qwen3 MoE (all layers MoE, no shared expert), DeepSeek-V2, or text-only Qwen3.5/3.6 MoE without DBO; `compute_gate_on_attention=true`; FFN TP1 with EP over all FFN ranks, linear placement, `allgather_reducescatter` all2all and the Triton MoE weight layout; BF16 or block-128 FP8 payload; EPLB, PP/CP and SP MoE rejected | Historical vLLM 0.30 Qwen3-30B-A3B 2A2F GSM8K E2E for eager, graph, graph + DBO, and Attention TP2 eager/graph on H100 and H200, and for eager, graph and graph + DBO on GB200; two-node 2A2F eager, graph and graph + DBO with Attention and FFN on separate nodes. DeepSeek-V2-Lite: [E2E definitions](../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py). Qwen3.6-35B-A3B: [E2E definitions](../tests/e2e/models/qwen3_6/test_qwen3_6.py). [GPU connector device tests](../tests/gpu/README.md) |
| Ascend V2 + `CAMP2pAFDConnector` | Eager, `FULL`, or `FULL_DECODE_ONLY` native V2 ACL Graph | Eager or graph native DBO with two ubatches and Attention DP > 1; plain MLA graph DBO requires `FULL_DECODE_ONLY` | `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1 (DBO needs Attention DP > 1 with two ubatches); `connector_extra_config.quant_mode` may be `0`, or `4` for the MXFP8 transport (equal Attention/FFN rank counts, at least three AIV cores, `a2e` build that takes `x_scale` and `quant_mode`); PP/CP, elastic EP and EPLB rejected; model-specific SP policy; role ranks equal DP x TP | The [0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651) covers V2-Lite Graph + DBO in 2A1F and 2A2F. Earlier Lite evidence is linked below. `quant_mode=4` has no device run in this repository yet. |
| Ascend V2 + `CAMAsyncAFDConnector` | Eager or native decode graph on Attention; layered FFN eager or FULL | Two native DBO microbatches on Attention, including DP1 and with FFN FULL; FFN stays outside the native DBO schedule | Experimental DeepSeek-V4 W4A8/W8A8 on A3/910C; `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`; PP/CP unsupported; plugin-owned async CAM ops required | The [0.34 A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651) covers DeepSeek-V4-Flash W4A8 cross-pod and interleaved Async CAM layouts and a DSpark PD Graph run. |
| Ascend V2 + `CAMAsyncMegaAFDConnector` | Eager on both roles | Native DBO on Attention sharing one window per rank | Experimental DeepSeek-V4-Flash MXFP4 on Ascend A5; `async_dp=true`, `compute_gate_on_attention=true`, `enable_fused_mc2=0`, static EP, BF16 activations; bundled 950 Mega ops required | Host unit tests only on vLLM 0.34.0; A5 build, accuracy and E2E qualification remain pending. See [A5 Mega notes](npu/MEGA_EAGER.md). |

Historical Ascend results include the 0.30 V2-Lite 2A2F FULL 300-question
comparison and 2A1F functional checks. The
[0.32 validation record](https://github.com/vllm-project/afd-plugin/pull/507)
covers eight Lite 100-question runs, an earlier W4A8 fixture, and observed
shutdown failures.

The Async CAM row supports DeepSeek-V4 with static EP, PP=PCP=DCP=1,
Attention-local SP, and Attention `enable_shared_expert_dp=true` with EP and
TP > 1. DeepSeek-V2/V2-Lite are no longer supported by
Async CAM; standard DeepSeek-V3.2 was already rejected by model admission.
Finegrained TP and native
MTP and draft-model paths other than DeepSeek-V4 DSpark are excluded. DSpark
supports eager or native decode graphs on Attention and independent layered FFN
FULL. DSpark does not support DBO.
FFN remains connector-driven. The row's upgrade evidence retains its original
scope; MRV2 deployment settings are documented in the
[CAM async guide](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#modelrunnerv2-deployment).

The GPU backend targets vLLM `0.34.0` (`62d4bc3c`). The single-node H20-3e
upgrade validation used the first 300 GSM8K samples per case. It covers V4
Flash AFD eager and graph DBO and five DeepEP M2N scenarios each for
DeepSeek-V2-Lite and Qwen3-30B-A3B. The M2N cases cover eager and graph DP2,
graph + DBO DP2, and eager and graph TP2. The record also carries forward
earlier vLLM 0.34 GPU gates for V2-Lite, Qwen3, Qwen3.6, and V4 Flash with
their recorded provenance. See the [0.34 upgrade record](https://github.com/vllm-project/afd-plugin/pull/617).

The Ascend backend targets vLLM `0.34.0` (`62d4bc3c`) and vLLM-Ascend
`7dcdb690` on Ubuntu 22.04 arm64 with CANN 9.3.0. See the
[pinned A3 environment](installation.md#ascend-npu-installation) and the
[A3 upgrade record](https://github.com/vllm-project/afd-plugin/pull/651). Full
repository NPU E2E and accuracy qualification is tracked in
[RFC #613](https://github.com/vllm-project/afd-plugin/issues/613).
Historical H20 GPU results for the 0.32 upgrade are in the
[GPU upgrade validation matrix](https://github.com/vllm-project/afd-plugin/pull/501)
and [runtime-fix validation matrix](https://github.com/vllm-project/afd-plugin/pull/502).

## Validation limits

- GPU accuracy evidence covers selected first-300 GSM8K comparisons, not
  full-dataset accuracy, numerical equivalence, or performance improvement.
- DeepSeek-V2-Lite TP2 Graph + DBO and DP2 eager DBO can require force
  killing during shutdown. Inference success does not imply graceful exit.
- On H20, the two native V4 DBO controls on vLLM 0.34 failed during warmup
  because the CUDA CuTeDSL compressor received an unaligned positions tensor.
  The passing native V4 controls use eager and Graph without DBO.
- The historical NPU 0.32 [validation record](https://github.com/vllm-project/afd-plugin/pull/507)
  records graceful-exit failures in seven AFD Lite cases.

Historical [NPU validation](https://github.com/vllm-project/afd-plugin/pull/425#issuecomment-6063910923)
and [DBO repair](https://github.com/vllm-project/afd-plugin/pull/430#issuecomment-6063840311)
records retain their original versions and sample counts. Synchronous DSV4
profiles remain smoke-only, with known incorrect A5 concurrent answers; see
their [E2E limits](../tests/e2e/README.md#dsv4-flash-sync-camp2p-concurrent-requests-local-4-8-or-16-npus).
GPU/NPU rank topology and connector resource rules remain owned by
[connector contracts](design/module/connector_contracts.md).

The repository does not record a canonical CUDA container.

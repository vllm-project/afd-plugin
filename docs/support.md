# Supported configurations

AFD is experimental. Registration and accepted configuration do not establish
hardware qualification; evidence below is scoped to its model, topology and
source revision. See [installation](installation.md) for the pinned runtime stack.

## Models

| Model family | Execution scope |
| --- | --- |
| DeepSeek V2 / V3 / V3.2 | CUDA P2P and synchronous Ascend paths; DeepEP M2N admits V2 only. Each role loads its required components. CUDA rejects speculative decoding and LoRA. |
| DeepSeek V4 Flash | CUDA P2P or Ascend CAMP2P / Async CAM / Async Mega (A5); backend-specific limits are in the matrix below. CUDA rejects LoRA. |
| DeepSeek V4.1 Flash | Experimental Ascend 950 CAM V2 prefill with native FFN, including [split PA and DA](../recipe/npu/CAMAsyncAFDConnector/deepseek_v41_flash/README.md#split-pa-and-da-with-a-shared-ffn). See the hardware results and accuracy limits below. |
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
| Ascend V2 + `CAMAsyncMegaAFDConnector` | Eager on both roles | Native DBO on Attention sharing one window per rank | Experimental DeepSeek-V4-Flash MXFP4 on Ascend A5; `async_dp=true`, `compute_gate_on_attention=true`, `enable_fused_mc2=0`, static EP, BF16 activations; bundled 950 Mega ops required | Host unit tests only on vLLM 0.34.0; A5 build, accuracy and E2E qualification remain pending. See [CAM async Mega guide](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md). |

The Ascend 950 registered-buffer profile uses eager MRV2 on both roles, BF16
dispatch with `dynamicQuant=0`, Attention DP2/TP2 and FFN EP4/TP1 with MXFP4
experts. The [eight-device test](../tests/e2e/README.md#dsv4-flash-async-cam-on-ascend-950-local-8-npus)
checks service readiness, concurrent answers and cleanup.

The [V4.1 Flash split deployment](../recipe/npu/CAMAsyncAFDConnector/deepseek_v41_flash/README.md#split-pa-and-da-with-a-shared-ffn)
was tested on a single eight-device Ascend 950DT Layer 0 mesh with
changes based on `a491ca95`, vLLM `62d4bc3c` and MooncakeHybridConnector.
It uses CAM V2, PA DP2, DA DP2, native FFN EP4, MXFP8 dispatch and
MXFP4 experts. Only the text-only eager PA service enables two-stage
DBO. PA and DA each use TP1/PCP1 and DP-shared CPU Engram. Together they
mapped 377.7 GiB of host tables. Persistent Mega FFN has separate rules.

With the [128-row gate and mHC tiles](design/module/model_integration.md#deepseek-v41-ascend-boundary),
the `official-55f597c` FP8 checkpoint ran with Ascend `7dcdb690`
rebuilt using CANN 9.3.0, torch 2.10.0 and torch-npu 2.10.0.post7.
PA used a 32,768-token step budget, up to ten requests per worker, a
4,096-token per-request prefill cap and memory utilization 0.80.
The DBO prefill threshold was eight tokens.

Three cold starts with PA DBO and one without each completed 405
unique KV reads, matched all 124 chat and retrieval replies including
two batches of 20 concurrent 32K prompts, and released all eight workers.
Frozen continuations matched 921/921 raw token IDs, 320/320 additional
concurrent copy IDs and 512/512 chat-formatted IDs per run. Both PA
workers reused two stage threads with DBO. Peak sampled PA HBM ranged
from 92,202 to 93,224 MiB with DBO and reached 97,731 MiB without it,
out of 98,304 MiB per card.

A separate stress check after the third run sent one 15,360-token raw
prompt repeatedly to each service without KV handoff. Two of 48 PA
requests and one of 38 DA requests ended early. DA had DBO disabled.
On an independent native DP8/EP8 deployment of the same weights and
rebuilt stack, AFD and DBO were both disabled. The same prompt ended
early in 6/128 attempts at concurrency eight. A chat-formatted prompt
of the same length matched 48/48 times. These checks measure the first
token. They do not isolate the underlying numerical difference.

The torch 2.13.0 image with CANN 9.3.0.P031, Ascend Python `7dcdb690`
and its bundled `1b11e4f57` extension gave 256/320 token matches for
the additional short copies at ten sequences per PA worker. With
eight sequences and the same 20 concurrent clients, two cold starts
matched 320/320 short copy IDs and 124/124 chat and retrieval replies.
The first passed the full suite. On the second, a separate 15,360-token
raw copy request ended early. Direct requests to PA without a KV handoff
reproduced this once in 48 attempts. The image is not qualified for
exact raw continuation checks.

Raising only the per-request cap to 32,768 with DBO enabled preserved
all KV reads, chat and retrieval answers. A 5,120-token prompt ended
early in the first of six 20-request batches, giving 920/921 raw token
matches. Peak sampled PA HBM was 92,195 MiB.

Earlier runs before fixed tiles used the same topology and vLLM revision.

- With Ascend Python `7dcdb690`, the image's `1b11e4f57` extension,
  CANN 9.3.0.P031 and torch 2.13.0, the 1017 FP8 checkpoint matched
  34/40 short retrieval replies with PA DBO and 32/40 without it.
  The `official-55f597c` checkpoint matched 40/40 with PA DBO. Both
  checkpoints matched all long retrieval replies and 921 frozen tokens.
  They have identical tokenizer and model configurations but different
  weights. PA HBM peaked at 95,087 and 95,088 MiB with DBO at 0.85.
- On the rebuilt stack with `official-55f597c`, two raw 128-token prompts
  returned EOS both with and without PA DBO. At 0.85 PA HBM reached
  97,495 MiB with DBO. At 0.80 a separate DBO run matched 140/140
  long or mixed-length retrieval replies, with no allocator retries
  or OOMs and a peak of 92,793 MiB. A control without PA DBO at 0.80
  reached 98,295 of 98,304 MiB.

These samples do not bound transient memory use. The checks cover the
specified deployments and prompts. They do not establish general accuracy
or bitwise equivalence across batch shapes.

On A3, Async CAM supports DeepSeek-V4 with static EP, PP=PCP=DCP=1, Attention-local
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

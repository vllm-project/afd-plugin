---
title: Ascend model adapter boundaries
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/model_executor/models/npu/deepseek_v4.py"
  - "afd_plugin/model_executor/models/npu/deepseek_v4_dspark.py"
  - "afd_plugin/model_executor/models/npu/deepseek_v4_external_routing_moe.py"
  - "afd_plugin/model_executor/models/npu/deepseek_v4_mega.py"
  - "afd_plugin/model_executor/models/npu/deepseek_v4_shared_experts.py"
  - "afd_plugin/model_executor/models/npu/deepseek_v41/**"
  - "afd_plugin/model_executor/ffn/npu/remote.py"
depends_on:
  - "../module/model_integration.md"
  - "../module/ffn_runtime.md"
  - "../module/connector_contracts.md"
  - "../module/execution_platforms.md"
validation_paths:
  - "tests/unit/model_executor/test_deepseek_v4_hash_ids.py"
  - "tests/unit/model_executor/models/npu/test_deepseek_v4.py"
  - "tests/unit/model_executor/models/npu/test_deepseek_v4_dspark.py"
  - "tests/unit/model_executor/models/npu/deepseek_v41/**"
  - "tests/unit/model_executor/models/test_camp2p_moe_runner.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_cam_layout.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_external_routing_moe_cpu.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_mega.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_shared_experts.py"
  - "tests/unit/connectors/test_camp2p_token_ids.py"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py"
  - "tests/e2e/models/deepseek_v4_flash/test_mega_npu.py"
  - "tests/e2e/models/deepseek_v41_flash/test_sync_camp2p_npu.py"
upstream_refs:
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
verified_platform_refs:
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
  - "DeepSeek V4.1: historical A5 CAMP2P and A1/F12 W8A8 records in docs/support.md"
related_issues:
  - "#129"
last_reviewed: 2027-01-01
---

# Ascend model adapter boundaries

Per-model Ascend NPU adapter boundaries supplementing
[model integration](../module/model_integration.md). Shared registration,
CAM runner wiring, and hook mixins remain in
[model integration](../module/model_integration.md).

## DeepSeek V4 Ascend boundary

[`npu/deepseek_v4.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v4.py)
wraps the native Ascend model independently of the CUDA adapter. Attention
owns attention, mHC, normalization and finalization. The MoE block creates
the role-local gate and shared MLP at their checkpoint names. The connector
selects the runner when the layer is built.

| V4 configuration | Attention-side wire and completion |
| --- | --- |
| CAMP2P, gate on FFN | Every layer sends its normalized activation and rank-local token IDs, then receives the complete MoE output. |
| CAMP2P, gate on Attention | Send the activation and top-k IDs/weights, run shared experts on the original rows, yield, receive on the sending stage, then add shared once. FFN runs external routing. Both roles use TP 1. DBO requires Attention DP > 1, two microbatches and speculative decoding disabled. |
| Async CAM, gate on Attention | Dispatch rank-local rows and routes, run shared experts and yield. The owning microbatch restores the combined result's TP/SP layout before adding shared. The connector-driven FFN executor uses `dynamicQuant=1`. |
| Async Mega, gate on Attention | Send rows and routes through the shared window. The FFN operator selects the published layer and computes from its MXFP4 expert bank. Attention restores the layout and adds shared experts once. |

The common `compute_gate_on_attention` field selects the placement.
With the gate on Attention, the CAM runners project the local token rows in
FP32 and select top-k before preparing the transfer. Hash layers look up the
IDs for those same rows in the model's checkpoint table. The selector applies
`routed_scaling_factor` to the weights once.
On FFN, the native W8A8 quantizer retains `w13_weight_scale_fp32` for
static experts. The layered executor uses that FP32 scale directly.
Expert relocation is unsupported because it changes the weight layout.
External routing accepts native ALLGATHER and ordinary MC2 implementations.
Fused MC2 subclasses use a different protocol. The split Mega loader also
rejects `deep_gemm_mega_moe` and `deep_gemm_mega_moe_opt` because those
backends force fused weights even with `enable_fused_mc2=0`.

The DSpark adapter follows the same boundary. Native checkpoint names
`mtp.0..2` and KV names are retained; its CAM layer IDs start at the target's
`num_hidden_layers` to avoid collisions. Draft layers always use non-Hash
routing. F loads one set of target and draft expert shards before rendezvous,
then serves both from its existing receive loop. FFN applies draft load
settings and overrides within Ascend's `draft_config_context`. A shared
checkpoint reuses target quantization. A separate draft resolves its own
quantization. FFN loads neither a draft head nor embeddings. Each native draft
proposal installs its own AFD metadata and opts out of cross-DP
synchronization; native sampling, rejection, heads and context-KV updates are
inherited. The
[DSpark A/F recipe](../../../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md)
describes A/F serving. In PD deployments, Prefill uses the upstream complete
draft model and KV connector. Attention may use native graphs with or without
PD and Attention-local FlashComm1/SP, with matching target/draft TP and DBO
disabled. The draft can remain eager or use its own native graph alongside the
target graph. Native resolution selects the effective mode for `FULL` or
`FULL_DECODE_ONLY`; device qualification uses compilation mode 0.
F may use the existing FULL transaction graph with one homogeneous W4A8 or W8A8
table covering target and draft; selection remains on device. DSpark excludes
DBO.

Shared-expert layout is model-specific. DeepSeek-V4 uses
`AFDDeepseekV4SharedExperts` to preserve the native policy:
TP-sharded weights need all-gather/reduce-scatter around SP computation, or
all-reduce without SP; replicated shared weights compute local SP tokens,
or split/gather replicated input tokens without SP. The W8A8 fused arithmetic
adapter preserves the shared MLP's clamp and activation parameters. This is
separate from the routed layered executor: W4A8 applies the model's
`swiglu_limit`, while W8A8 retains its unclipped computation.

The synchronous 2A2F and 8A8F E2E profiles check concurrent serving. The
MXFP8 4A4F and Async CAM profiles also check answers. The
[950DT results](../../support.md#ascend-950dt-results) cover the synchronous
2A2F smoke case and Async Mega 2A2F, including the default-size GSM8K check
with and without Attention DBO. DSpark, W4A8 and W8A8 still need 910C
device validation on the current stack. See
[E2E testing](../module/e2e_testing.md) and the
[layered guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#w4a8-and-w8a8-layered-gmm).

## DeepSeek V4.1 Ascend boundary

[`npu/deepseek_v41/model.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v41/model.py)
wraps vLLM-Ascend's native `AscendDeepseekV41LLMForCausalLM`. V4.1 is a distinct
architecture rather than a V4 variant: it adds source-shared hybrid attention
state, candidate-index buffers, Engram n-gram memory, and bounded decoder
replay. Attention therefore keeps the complete native decoder forward and only
the FFN slot depends on the connector. Synchronous CAMP2P uses a parameter-free
`RemoteFFNProxy` on Attention and the complete native `DeepseekV41MoE` on FFN.
Plain Async CAM is rejected at admission.

For synchronous CAMP2P the CAM exchange matches DeepSeek V4, so
the adapter subclasses `AFDDeepseekV4MoE` only to widen `forward` with the
native `already_sequence_parallel` argument.
Gate-on-FFN reuses the V4 Hash-id proxy.

Engram tables, candidate buffers, and shared attention state exist only on
Attention. The FFN role declares `has_engram = False`, so the inherited native
`load_weights` drops every `.engram.` path, and role filtering classifies
`engram` paths as Attention-only. Synchronous CAMP2P disables decoder replay on
Attention: its custom op cannot carry a cross-role CAM exchange, so each layer
runs eagerly instead. Engram configurations still reject native DBO and
microbatching, matching the upstream engine-level constraint.

For synchronous CAMP2P, weights are filtered once by layer-stage path before
the native loader runs. `attn`/`self_attn` and `engram` load on Attention;
`ffn`/`mlp` parameters load on FFN except gate parameters, which follow
`compute_gate_on_attention` and the vision-only `gate.bias_vl` bias, which is
FFN-only; norms, `hc_*` state, and non-layer paths load on both roles;
`vision.`, `aligner.`, `image_`, and `mtp.` paths are dropped after removing
an optional `model.` prefix for classification. Original names reach the loader
unchanged. An unclassified layer path raises instead of silently loading on
both roles.

The synchronous path requires Ascend NPU, text-only execution through
`--language-model-only`, pipeline-parallel size 1, synchronous CAMP2P and
`compute_gate_on_attention=false`. It rejects Async CAM/Async Mega, EPLB,
prefill/decode context parallelism, speculative decoding, LoRA, and
`cache_config.swa_bounded_replay` during construction. On A5 (4A4F, Engram on,
`FULL_DECODE_ONLY` graph) the full GSM8K set scored 95.75 eager / 95.60 graph
and the 128x8222/32 synthetic run reached 375,661 total token/s with zero failed
requests on the earlier synchronous revision (see the
[support matrix](../../support.md)). Numerical parity against the colocated
native model and long stability runs remain unqualified.

With Async Mega, Attention owns the shared experts and `gate.bias_vl`. Its
active router and the native FFN loader both receive normal gate weights. Layer
norms and HC stay on Attention. Each Attention DP plans its own bounded
replay. When ubatching is enabled, its model state selects the V4.1 runner
that prepares replay, Engram and PCP metadata for each microbatch. The
adapter uses the native `decoder_layer_cls` hook and constructs replay
before the parent commits Engram resources. Each stage retains its own replay
layers, request floors and writable attention state across DBO yields.
Dummy Hash tables use distinct expert IDs per token. These V4.1 contracts
have host coverage only on the current source pair. The model
supplies the text gate, Hash IDs and shared experts to the Mega runner. FFN
loads the local routed experts and exports their layer-indexed
MXFP4 weights through `get_mega_expert_weights(rank)`.
See the [V4.1 Flash recipe](../../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md)
for the eager Attention DP2/PCP2 and FFN EP4 configuration.

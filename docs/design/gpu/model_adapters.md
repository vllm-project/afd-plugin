---
title: CUDA model adapter boundaries
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@ronenkat"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/model_executor/models/deepseek_v32.py"
  - "afd_plugin/model_executor/models/deepseek_v4.py"
  - "afd_plugin/model_executor/models/deepseek_v41.py"
  - "afd_plugin/model_executor/models/qwen3_moe.py"
  - "afd_plugin/model_executor/models/qwen3_5.py"
  - "afd_plugin/model_executor/models/gemma4.py"
  - "afd_plugin/model_executor/ffn/experts_shell.py"
  - "afd_plugin/model_executor/ffn/remote.py"
  - "afd_plugin/model_executor/ffn/gpu/routed_experts.py"
depends_on:
  - "../module/model_integration.md"
  - "../module/ffn_runtime.md"
  - "../module/connector_contracts.md"
  - "../module/compatibility_and_patches.md"
validation_paths:
  - "tests/unit/model_executor/models/test_deepseek_v32_construction.py"
  - "tests/unit/model_executor/models/test_deepseek_v32_weight_policy.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_construction.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_proxy.py"
  - "tests/unit/model_executor/models/test_deepseek_v4_weight_policy.py"
  - "tests/unit/model_executor/models/test_deepseek_v41.py"
  - "tests/unit/model_executor/models/test_qwen3_moe_construction.py"
  - "tests/unit/model_executor/models/test_qwen3_moe_weight_policy.py"
  - "tests/unit/model_executor/models/test_qwen3_5_contract.py"
  - "tests/unit/model_executor/models/test_qwen3_5_routed_experts.py"
  - "tests/unit/model_executor/models/test_qwen3_5_weight_policy.py"
  - "tests/unit/model_executor/models/test_gemma4.py"
  - "tests/e2e/models/glm_5_3/test_glm_5_3.py"
  - "tests/e2e/models/deepseek_v4_flash/test_gpu.py"
  - "tests/e2e/models/deepseek_v41_flash/test_gpu.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe.py"
  - "tests/e2e/models/qwen3_6/test_qwen3_6.py"
  - "tests/e2e/models/gemma4/test_gemma4.py"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM vllm.models.deepseek_v32.nvidia.model"
  - "vLLM vllm.models.deepseek_v41.nvidia (DeepseekV41ForCausalLM)"
  - "vLLM vllm.model_executor.models.qwen3_moe"
  - "vLLM vllm.model_executor.models.gemma4"
verified_platform_refs:
  - "CUDA DeepEP M2N E2E paths; see docs/support.md for model and commit scope"
related_issues:
  - "#129"
  - "#638"
last_reviewed: 2027-01-01
---

# CUDA model adapter boundaries

Per-model CUDA adapter boundaries supplementing
[model integration](../module/model_integration.md). Shared registration,
remote-experts factory injection, `AFDFFNExpertsModel` shells, and hook mixins
remain in [model integration](../module/model_integration.md).

## GLM-5.x CUDA boundary

vLLM serves `GlmMoeDsaForCausalLM` on CUDA with its NVIDIA DSA model
(`vllm.models.deepseek_v32.nvidia.model`): DeepSeek V2/V3 orchestration with
MLA plus the lightning indexer, fused embedding/RMSNorm, and an MLP output
left un-reduced until the next layer's fused all-reduce + RMSNorm.
[`deepseek_v32.py`](../../../afd_plugin/model_executor/models/deepseek_v32.py)
gives each role its own model. On Attention, `AFDGlmMoeDsaForCausalLM`
subclasses vLLM's DSA causal LM and copies no constructor. vLLM's
`DeepseekV2MoE` builds its routed experts through DeepSeek-V2's
`FusedMoEFactory` name. The whole Attention model is constructed under
`use_remote_experts_factory()`, as for DeepSeek V4.1, so that name builds remote
experts with `build_expert()`, given the block's gate and shared experts
(vLLM's MoE runner routes, dispatches and combines). Fused shared experts are
refused, and the MTP draft, built later, keeps local experts. A one-pass
checkpoint filter keeps `self_attn` (indexer included), dense MLP,
shared-expert, gate and common paths. On the FFN, the routed-experts
architecture map selects `AFDGlmMoeDsaRoutedExperts`, the experts-only shell
(`AFDFFNExpertsModel`): per MoE layer it builds the native `DeepseekV2MoE`
without shared experts (no routed scale), loads it through vLLM's own expert
loader, and skips every checkpoint tensor except the routed experts and
routers of decoder MoE layers. No embedding, norm, LM head or attention is
allocated on the FFN. The FFN runs on the standalone FFN service only: the
`vllm serve` FFN Worker (`FFN_LAUNCH=worker`) is rejected whatever its
executor, since a torchrun Worker also runs under `external_launcher`; only
the service tells the preflight it is the service (`ffn_service=True`).

The wrapper requires `compute_gate_on_attention=true` and rejects Attention
TP > 1 (the native layer would all-reduce the connector's complete rows TP
times), PP and sequence-parallel MoE. The GPU worker preflight
(`validate_gpu_model_runner_v2_config`) rejects Attention TP > 1 and the
FFN Worker before distributed init, so both roles fail together; the models
repeat these checks at construction. MTP runs natively on the Attention ranks
with the native draft model and its local experts. Under DBO,
[`gpu_deepseek_v32_dbo.py`](../../../afd_plugin/compat/patches/gpu_deepseek_v32_dbo.py)
gives each micro-batch its own DSA top-k buffer and index groups (the
layers that reuse an indexer layer's top-k would otherwise read the other
micro-batch's). DBO is limited to decode-only micro-batching, so micro-batched
prefill fails at construction. With CUDA graphs,
[`gpu_mrv2_ubatching.py`](../../../afd_plugin/compat/patches/gpu_mrv2_ubatching.py)
falls back to an eager micro-batched step whenever a rank's trailing
micro-batch would be padding only, which the sparse FP8 MLA builder rejects.
MTP together with DBO is native since vLLM 0.34 (#61464): verification
steps split on request boundaries, and under DBO draft prefill runs on the
draft's own builders, because a micro-batched target forward never writes
the target's full-batch buffers. The FFN runs the modular experts kernel vLLM builds for its `--moe-backend`
(see [Selecting `--moe-backend`](../../gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#selecting---moe-backend)):
MXFP4 routed experts, including compressed-tensors W4A8 MXFP4, use `humming` on
SM90 (W4A8 on the checkpoint's block-128 FP8 activations, FP8 payload) and
TRT-LLM on SM100 (BF16 payload); block-128 FP8 experts use `deep_gemm` on SM90
(FP8 payload) and TRT-LLM on SM100 (BF16 payload).

## DeepSeek V4 CUDA boundary

`AFDDeepseekV4ForCausalLM` wraps vLLM's NVIDIA DeepSeek V4 implementation and
splits immediately around each decoder FFN. Attention owns Attention, all mHC
residual-stream state and normalization, embeddings/finalization, auxiliary
CUDA streams, and sparse-index buffers. It sends only the normalized
two-dimensional FFN activation with its top-k routes through the remote
experts of vLLM's own `DeepseekV4MoE`. FFN builds the complete native
`DeepseekV4MoE`, runs only its routed experts and returns their output.

Attention builds the native `DeepseekV4MoE` under
`use_remote_experts_factory()` in `ffn/remote.py`: for that one constructor
call, and only on its thread, the module's `FusedMoEFactory` name builds the
experts with `build_expert()`. Constructors take the swap one at a time under
a lock, a factory someone else replaced is refused, and the name is restored
afterwards, also when construction fails. vLLM's own decoder-layer and MoE
forward run on Attention. mHC broadcast-weight finalization delegates to the
native model on Attention; the FFN role skips it because it owns no mHC
parameters.

Attention keeps the gate, including the hash table, and the shared experts:
vLLM's runner routes the hash layers by token ID, and its router scales the
top-k weights as native. Attention TP must be 1, because AFD keeps V4's
sequence parallelism off. The FFN runs the routed experts as for any M2N
model; see [routed-experts forward](../module/ffn_runtime.md#routed-experts-forward).

Role-aware weight filtering keeps layer `.ffn` parameters on FFN (the gate and
the shared experts on both roles) and all other layer-local and mHC head
parameters on Attention; common non-layer paths remain available to both roles
for the native loader lifecycle. The adapter is CUDA-only. It rejects LoRA and
the `deep_gemm_mega_moe` backend, and the GPU validator rejects
sequence-parallel MoE, EPLB and pipeline parallelism. See the
[runtime matrix](../../support.md#tested-runtime-matrix) for tested
CUDA configurations and validation limits.

## DeepSeek V4.1 CUDA boundary

[`deepseek_v41.py`](../../../afd_plugin/model_executor/models/deepseek_v41.py)
runs vLLM's own V4.1 model on Attention: attention, mHC, Engram, the gate (with
its correction and vision biases) and the shared experts. vLLM's V4.1 MoE block
builds its routed experts through DeepSeek V4's `FusedMoEFactory` name. The
whole Attention model is constructed under `use_remote_experts_factory()`, as
for DeepSeek V4, so that name builds parameter-free remote experts with
`build_expert()`. DeepEP M2N routes on Attention with vLLM's
router, which applies the routed scale to the top-k weights, so the runner does
not scale the output again. Attention drops the routed-expert tensors at load.
The FFN role builds only each layer's routed experts
(`AFDDeepseekV41RoutedExperts`, an `AFDFFNExpertsModel`) at their native paths
and with the model's SwiGLU clamp; it never builds the Engram tables.

This path is CUDA-only, DeepEP M2N only, text-only (`--language-model-only`)
and Attention TP1, with the FFN on the standalone FFN service; the GPU preflight
rejects another connector, Attention TP or the `vllm serve` FFN Worker before
the Workers initialize their devices. Attention also requires
`--no-swa-bounded-replay`: in eager
prefill steps vLLM runs the layers after the last KV source on a smaller
replay batch, which the per-layer exchange cannot follow. DBO and
microbatching (unsupported with Engram), LoRA, MegaMoE and the specialized
decode (`decode_backend`) are rejected during construction, and so is any
speculative decoding but the target checkpoint's own DSpark drafter
(`DSparkV41DraftModel`, without adaptive verification), which Attention runs
alone. vLLM gives a draft loaded from another model or revision the same
architecture name, so the check also compares the draft's model and revision
with the target's.

DSpark's drafter stages are DeepSeek V4 decoder layers with their own routed
experts (3 stages of 128), built through the same factory name. vLLM would
build them with the target's expert parallelism, sharded over the Attention DP
group; `use_local_drafter_experts()` builds them whole on each Attention rank
(tensor, data and context parallel sizes of 1), so the drafter never exchanges
tokens with other ranks and never reaches the FFN. The Attention runner loads
the drafter through
[`gpu_deepseek_v41_dspark.py`](../../../afd_plugin/compat/patches/gpu_deepseek_v41_dspark.py).
A verify step is an ordinary step of 1 + 5 tokens per request over the
per-layer exchange.

## Qwen3 MoE CUDA boundary

`AFDQwen3MoeModel` runs on Attention only and uses the native
`decoder_layer_type` injection hook. Its layers are vLLM's own decoder layers,
built under `use_remote_experts_factory()` as for DeepSeek V4: Attention owns
gate/top-k and the FFN shell (`AFDQwen3MoeRoutedExperts`) runs the routed
experts. Every layer must be MoE, without a shared expert. With Attention TP >
1 the block is sequence-parallel, as in DeepSeek's M2N row: each TP rank sends
its slice of the tokens, with the padding rows unrouted, and the TP group then
all-gathers the output. Native weight loading follows role-based filtering.

The adapter is CUDA-only and rejects speculative decoding and LoRA during
construction. The GPU validator rejects the `use_sequence_parallel_moe` config
flag, EPLB and pipeline parallelism before that.

## Qwen3.5/3.6 MoE CUDA boundary

`AFDQwen3_5MoeForConditionalGeneration` is a distinct wrapper around vLLM's
native hybrid Qwen3.5/3.6 architecture. Attention owns embeddings, norms, and
linear/full-attention state. Its MoE is vLLM's own `Qwen3NextSparseMoeBlock`,
built under `use_remote_experts_factory()` as for Qwen3 MoE. As in DeepSeek's
M2N row, Attention keeps the gate and the gated shared expert, sends the routes
and runs the shared expert; the FFN role builds `AFDQwen3_5MoeRoutedExperts`,
which holds and loads only the routed experts, as vLLM's block builds them. At
Attention TP > 1 the block is built from a parallel-config view with vLLM's
token split on, so vLLM builds the shared expert whole and each TP rank runs it
on its own slice. A shared expert that vLLM would fuse into the experts kernel
is refused: the runner runs only the shared expert it is given.

This path is CUDA-only, text-only, and requires `--language-model-only` and
`pipeline_parallel_size=1`. It rejects multimodal execution, speculative
decoding, and LoRA before language-model construction, and the GPU validator
rejects sequence-parallel MoE and EPLB; NPU model-config resolution fails
before model loading. GDN DBO is unsupported under native hybrid/multimodal
DBO validation; ordinary eager and graph execution remain supported.
Async communication, multi-node, quantization, and performance remain outside
the validated scope.

## Gemma 4 MoE CUDA boundary

`AFDGemma4ForCausalLM` serves the text model of Gemma 4 MoE checkpoints, whose
config names the multimodal class: every role and the native control run with
`--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'`. Each native
decoder layer runs the dense MLP and the MoE branch side by side, and its
router reads the residual, not the experts' input. Attention therefore keeps
vLLM's whole model, constructor and forward. While vLLM's `Gemma4ForCausalLM`
constructor runs under `use_remote_experts_factory()`, as for Qwen3 MoE,
`gemma4.FusedMoEFactory` builds the experts through `build_expert()`
without a gate (`model_computes_router_logits`): they pick
the top-k from the router's logits and send the routes. The FFN role builds
only the experts (`AFDGemma4RoutedExperts`, `gelu_tanh`) and loads the fused
3-D expert tensors. On Attention, `hf_to_vllm_mapper` maps those tensors to
`None`, so vLLM's loader skips them and loads everything else.

This path is CUDA-only and DeepEP M2N only, with Attention TP1: the native MoE
branch has no sequence-parallel split. It rejects quantized checkpoints, the
dense Gemma 4 sizes and LoRA during construction. Speculative decoding is
accepted only as the Gemma 4 MTP assistant on the Attention role: the
assistant has no experts, so vLLM's speculator loads and runs it there. With
the assistant, vLLM's default H100 attention backend allows only piecewise
CUDA graphs and AFD's Attention needs full decode graphs, so MTP runs with
`--attention-backend TRITON_ATTN`. DBO runs only with `--enable-dbo` and
without MTP.

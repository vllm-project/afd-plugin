---
title: Model integration
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
primary_code_paths:
  - "afd_plugin/model_executor/**/*.py"
  - "afd_plugin/forward_context.py"
related_code_paths:
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_dbo.py"
  - "afd_plugin/connectors/npu/async_cam_runtime/async_cam_layout.py"
  - "afd_plugin/connectors/metadata.py"
  - "afd_plugin/v1/worker/dbo.py"
  - "afd_plugin/v1/worker/{attention_metadata,attention_model_runner_v2,ffn_model_runner}.py"
depends_on:
  - "plugin_boundary.md"
  - "connector_contracts.md"
  - "execution_platforms.md"
validation_paths:
  - "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py"
  - "tests/unit/model_executor/**"
  - "tests/unit/test_forward_context.py"
  - "tests/gpu/test_attention_routing.py"
  - "tests/gpu/test_experts_shell_gpu.py"
  - "tests/e2e/models/**"
  - "tests/e2e/accuracy/**"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "vLLM vllm.model_executor.models.deepseek_v2"
  - "vLLM vllm.models.deepseek_v32.nvidia.model"
  - "vLLM vllm.model_executor.models.qwen3_moe"
  - "vLLM vllm.models.deepseek_v41.nvidia (DeepseekV41ForCausalLM)"
  - "vLLM vllm.model_executor.models.gemma4"
  - "vLLM vllm.model_executor.layers.fused_moe (FusedMoEFactory, MoERunner, RoutedExperts)"
  - "vLLM vllm.forward_context.ForwardContext"
  - "vLLM vllm.model_executor.model_loader"
verified_platform_refs:
  - "DeepSeek V2 Lite GPU and NPU model E2E paths"
  - "DeepSeek V2 Lite DeepEP M2N 2A2F E2E paths (eager, graph, graph + DBO, Attention TP2)"
  - "Qwen3.6 MoE DeepEP M2N 2A2F E2E paths (eager, graph, Attention TP2), also on the standalone FFN service"
  - "Gemma 4 26B-A4B DeepEP M2N 2A2F E2E paths (eager, graph, graph + DBO, graph + MTP) on the standalone FFN service"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
  - "DeepSeek V4 CUDA contract tests and E2E profiles; see docs/support.md for hardware scope"
  - "DeepSeek V4 Ascend Hash-id boundary has focused unit coverage and a historical manual Ascend 950 run"
  - "DeepSeek V4.1: historical A1/F12 W8A8 eager non-layered run in PR #534; current layered path is not hardware-qualified"
related_issues:
  - "#86"
  - "#88"
  - "#105"
  - "#129"
  - "#225"
  - "#638"
last_reviewed: 2027-01-01
---

# Model integration

## Purpose and boundary

This document owns model registration, role-aware construction and weight
loading, forward-context metadata access, and model-side AFD execution. Worker
lifecycle and connector transport implementations remain outside this module.

## Ownership and dependency direction

Model integration consumes plugin configuration, connector payload contracts,
and platform mechanisms. It must not reach into concrete worker instances or
make a backend-specific worker class the shared model API.

## Shared FFN components

`model_executor/models/` owns model structure and checkpoint policy.
`model_executor/ffn/remote.py` contains the shared remote proxies and CUDA
MoE runners. Ascend CAM runners and their V4 gate logic live in
`model_executor/ffn/npu/remote.py`. On a routed-experts FFN (DeepEP M2N),
`model_executor/ffn/gpu/routed_experts.py` runs each MoE layer's experts on
its vLLM modular experts kernel. Each connector registers its runner and device
with `AFDConnectorFactory`. At layer construction, `build_expert()` looks up
the registered class and passes it to vLLM's `FusedMoEFactory`.

| Component | Responsibility | Dependencies |
| --- | --- | --- |
| `experts_shell.py` | Shared experts-only FFN shell (`AFDFFNExpertsModel`), model-family spec (`FFNExpertsSpec`), routed-experts protocol (`RoutedExpertsModel`), and checkpoint weight filter (`is_routed_block_weight`) | Plugin AFD config, `_weight_utils.layer_weight_path`, and vLLM's `AutoWeightsLoader`/`WeightsMapper`; no concrete model or worker imports |
| `remote.py` | Build remote experts, send and receive FFN results, and run DeepEP M2N | Connector registry, vLLM MoE factory and forward context |
| `npu/remote.py` | CAMP2P, Async CAM and Async Mega runners, V4 gate routing and Ascend weightless experts | Shared remote runner, CAM layout and DBO helpers, Mega payload and receive helpers |
| `gpu/routed_experts.py` | `decomposed_routed_experts()`: vLLM picks a modular experts kernel for every model at load. `FFNRoutedExperts`: runs each MoE layer as vLLM's `FusedMoEKernel` of its kernel and the wire's prepare/finalize, reports the `ExpertsSpec` (with the expert alignment that sets the receive layout), reserves vLLM's workspaces, and returns one `LayerExperts` per layer | vLLM fused-MoE modular kernels and workspace manager, `gpu/wires`, `connectors.metadata` routed-experts types |
| `gpu/wires/` | `AFDWorkerPrepareAndFinalize`: an M2N wire's receive as vLLM's prepare/finalize on rows the connector received; `DeepEPV2WorkerPrepareAndFinalize` (`deepep_v2`, kernels that take padded rows); `StandardWorkerPrepareAndFinalize` (`standard`, Marlin, the allowed `Standard` kernel, sentinel expert for inactive routes) | vLLM modular-kernel prepare/finalize contract, `gpu/expert_ids`, `connectors.metadata` |
| `npu/expert_weights.py` | Loaded `QuantizedExpertWeights`, Ascend quantized layout validation, geometry and graph signatures | Torch tensors with the Layered/Mega W4A8/W8A8 storage and scale contracts; no native operator lookup or workspace allocation |
| `async_cam_runtime/async_cam_layered.py`, `async_cam_runtime/async_cam_mega.py` | Execute Layered or Mega work on FFN | Loaded expert weights, runtime configuration and communication state |

```mermaid
flowchart TD
    Worker[Worker] --> Runner[ModelRunner]
    Runner --> Model[Concrete model adapter]
    Model --> Remote[ffn/remote.py]
    Remote --> Connector[Connector / Session]
    Remote -->|Ascend CAM| CAM[ffn/npu/remote.py]
    CAM --> Connector
    Model --> Weights[ffn/npu/expert_weights.py]
    Runner --> Compute[Async CAM Layered or Mega executor]
    Compute --> Weights
    Compute --> Native[Native NPU operators]
```

DeepSeek V2, Qwen3, Qwen3.5, Gemma 4 and CUDA/Ascend V4 use the shared remote
components.
The pinned Ascend factory combines AFD's weightless expert class with its
native routed-experts class at construction. CAM transport windows and pending work
belong to the connector. Layered and Mega use the same packed weights,
encoded scales and graph signatures on FFN.
The model owns dense-layer behavior and, for V4, the gate weights, Hash table,
shared experts and DSpark layer identities. On Attention, the CAMP2P and Async
CAM runners use the V4 gate to select experts before dispatch.
The Async FFN runner receives loaded weights through
`get_quantized_expert_weights()` and selects one compute implementation. Mega
neither constructs Layered nor keeps the connector; its live communication
arguments are bound after connector initialization.

Five model adapters share checkpoint path parsing and streaming role filtering
in `models/_weight_utils.py`; each keeps its classifier. DSpark retains its
specialized draft-prefix policy. Role-aware constructor copies remain where
upstream provides no hook for omitting one role's modules. Existing `model_cls`
and decoder-class injection are used where supported; no global model factory,
registry or new monkey patch is added.

Shared metadata installation and access live in `afd_plugin/forward_context.py`,
used by GPU/NPU runners, models and remote proxies. Ascend attention metadata
and RoPE buffer ownership live in `v1/worker/npu/attention_metadata.py`: the
NPU ubatch runner owns stage isolation and stable FULL-graph buffer addresses.
SFA/MLA/DSA-specific handling stays explicit inside that worker-side module.

## Runner hook contract

The AFD workers call a small set of hooks on the object returned by
`ModelRunner.get_model()`. Mixins in `models/model_utils.py` declare that
contract once:

- `AFDModelHooks` is mixed into the inner model, the class that owns
  `self.layers`. It forwards per-layer hooks to the target decoder layer.
- `AFDCausalLMHooks` is mixed into the outer class returned by `get_model()`.
  It forwards every hook to `afd_inner_model()` and declares the transport
  flags the Ascend FFN runner reads.

| Hook | Purpose |
| --- | --- |
| `compute_ffn_output(hidden_states, layer_idx, **ffn_inputs)` | Run one layer's FFN stage on the Ascend FFN role. `ffn_inputs` carries transport-specific tensors (`topk_ids`/`topk_weights` on Attention-side routing, plus `activation_scale` for MXFP8 payloads); the mixin passes them through unchanged and each layer validates its own payload. |
| `get_experts_layer_indices()` | List the MoE layers. Every inner model overrides it; Gemma 4 keeps vLLM's inner model and overrides it on the CausalLM. |
| `get_routed_experts(layer_idx)` | Return one layer's vLLM `RoutedExperts` module, read by the CUDA FFN runner. Only the models that runner loads define it: the experts-only shells and CUDA DeepSeek V4. |

`AFDCausalLMHooks` also declares `afd_requires_input_ids = False` and
`afd_requires_attention_routing = False`. A model that needs the transport to
carry a tensor overrides the flag, and the Ascend FFN runner reads it as a
plain attribute instead of probing with `getattr`.

Each adapter keeps only model-specific hooks. NPU DSpark retains its own
hook implementations and router payload.

## Implementation evidence

| Area | Source | Focused validation |
| --- | --- | --- |
| Registration map | [`afd_plugin/__init__.py`](../../../afd_plugin/__init__.py) | [`test_package.py`](../../../tests/unit/package/test_package.py) |
| Runner hook contract | [`model_utils.py`](../../../afd_plugin/model_executor/models/model_utils.py) | [`test_model_utils.py`](../../../tests/unit/model_executor/models/test_model_utils.py), Qwen3.5 wrapper forwarding in [`test_qwen3_5_contract.py`](../../../tests/unit/model_executor/models/test_qwen3_5_contract.py), Ascend V4 receive mode in [NPU model role tests](../../../tests/unit/model_executor/models/npu/test_deepseek_v4.py) and [`test_npu_runtime.py`](../../../tests/unit/v1/worker/test_npu_runtime.py) |
| Role-aware model and weight loading | [`deepseek_v2.py`](../../../afd_plugin/model_executor/models/deepseek_v2.py), [`_weight_utils.py`](../../../afd_plugin/model_executor/models/_weight_utils.py) | [`test_deepseek_v2_construction.py`](../../../tests/unit/model_executor/models/test_deepseek_v2_construction.py), [`test_weight_utils.py`](../../../tests/unit/model_executor/models/test_weight_utils.py), model and accuracy E2E suites |
| GLM-5.x CUDA DSA role boundary | [`deepseek_v32.py`](../../../afd_plugin/model_executor/models/deepseek_v32.py) | [`test_deepseek_v32_construction.py`](../../../tests/unit/model_executor/models/test_deepseek_v32_construction.py), [`test_deepseek_v32_weight_policy.py`](../../../tests/unit/model_executor/models/test_deepseek_v32_weight_policy.py), [GLM-5.3 E2E](../../../tests/e2e/models/glm_5_3/test_glm_5_3.py) |
| DeepSeek V4 CUDA role boundary | [`deepseek_v4.py`](../../../afd_plugin/model_executor/models/deepseek_v4.py) | [`test_deepseek_v4_construction.py`](../../../tests/unit/model_executor/models/test_deepseek_v4_construction.py), [`test_deepseek_v4_proxy.py`](../../../tests/unit/model_executor/models/test_deepseek_v4_proxy.py), [`test_deepseek_v4_weight_policy.py`](../../../tests/unit/model_executor/models/test_deepseek_v4_weight_policy.py) |
| DeepSeek V4 Ascend Hash-id boundary | [`npu/deepseek_v4.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v4.py), [`ffn/npu/remote.py`](../../../afd_plugin/model_executor/ffn/npu/remote.py) | [`test_deepseek_v4_hash_ids.py`](../../../tests/unit/model_executor/test_deepseek_v4_hash_ids.py), [NPU model role tests](../../../tests/unit/model_executor/models/npu/test_deepseek_v4.py), ids-mode cases in [`test_camp2p_token_ids.py`](../../../tests/unit/connectors/test_camp2p_token_ids.py) |
| DeepSeek V4.1 Ascend framework adapter | [`npu/deepseek_v41/model.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v41/model.py), [`npu/deepseek_v41/mega_moe.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v41/mega_moe.py), [`npu/deepseek_v41/state.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v41/state.py), [`npu/deepseek_v41/ubatch.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v41/ubatch.py) | [`test_model.py`](../../../tests/unit/model_executor/models/npu/deepseek_v41/test_model.py), [`test_mega_moe.py`](../../../tests/unit/model_executor/models/npu/deepseek_v41/test_mega_moe.py), [`test_state.py`](../../../tests/unit/model_executor/models/npu/deepseek_v41/test_state.py), [`test_ubatch.py`](../../../tests/unit/model_executor/models/npu/deepseek_v41/test_ubatch.py); host tests for role-specific weights, replay, and microbatch execution |
| DeepSeek V4.1 CUDA DeepEP M2N adapter | [`deepseek_v41.py`](../../../afd_plugin/model_executor/models/deepseek_v41.py) | [`test_deepseek_v41.py`](../../../tests/unit/model_executor/models/test_deepseek_v41.py) |
| Qwen3 MoE role-aware model and weight loading | [`qwen3_moe.py`](../../../afd_plugin/model_executor/models/qwen3_moe.py) | [`test_qwen3_moe_construction.py`](../../../tests/unit/model_executor/models/test_qwen3_moe_construction.py), [`test_qwen3_moe_weight_policy.py`](../../../tests/unit/model_executor/models/test_qwen3_moe_weight_policy.py) |
| Gemma 4 CUDA role boundary | [`gemma4.py`](../../../afd_plugin/model_executor/models/gemma4.py) | [`test_gemma4.py`](../../../tests/unit/model_executor/models/test_gemma4.py) |
| CUDA routed-experts kernels | [`ffn/gpu/routed_experts.py`](../../../afd_plugin/model_executor/ffn/gpu/routed_experts.py) | [`test_routed_experts.py`](../../../tests/unit/model_executor/ffn/gpu/test_routed_experts.py), FFN expert output vs fp32 math in [`test_deepep_m2n_gpu.py`](../../../tests/gpu/test_deepep_m2n_gpu.py) |
| CUDA remote-experts boundary | [`ffn/remote.py`](../../../afd_plugin/model_executor/ffn/remote.py) | [`test_remote.py`](../../../tests/unit/model_executor/ffn/test_remote.py), [`test_deepseek_v2_proxy.py`](../../../tests/unit/model_executor/models/test_deepseek_v2_proxy.py), bit-exact native-kernel parity in [`test_attention_routing.py`](../../../tests/gpu/test_attention_routing.py) |
| Shared FFN-only routed-experts shell | [`ffn/experts_shell.py`](../../../afd_plugin/model_executor/ffn/experts_shell.py), [`qwen3_moe.py`](../../../afd_plugin/model_executor/models/qwen3_moe.py), [`deepseek_v2.py`](../../../afd_plugin/model_executor/models/deepseek_v2.py), [`qwen3_5.py`](../../../afd_plugin/model_executor/models/qwen3_5.py) | [`test_experts_shell.py`](../../../tests/unit/model_executor/ffn/test_experts_shell.py), [`test_qwen3_moe_construction.py`](../../../tests/unit/model_executor/models/test_qwen3_moe_construction.py), [`test_deepseek_v2_construction.py`](../../../tests/unit/model_executor/models/test_deepseek_v2_construction.py), [`test_qwen3_5_routed_experts.py`](../../../tests/unit/model_executor/models/test_qwen3_5_routed_experts.py), bit-exact GPU checkpoint expert-view parity in [`test_experts_shell_gpu.py`](../../../tests/gpu/test_experts_shell_gpu.py) |
| Forward-context adapter | [`forward_context.py`](../../../afd_plugin/forward_context.py) | [`test_forward_context.py`](../../../tests/unit/test_forward_context.py) |
| NPU Async CAM native DBO handoff | [`async_cam_dbo.py`](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_dbo.py), [`npu/ubatch_runner.py`](../../../afd_plugin/v1/worker/npu/ubatch_runner.py) | [`test_async_cam_dbo.py`](../../../tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py), [`test_npu_model_runner_v2.py`](../../../tests/unit/v1/worker/test_npu_model_runner_v2.py) |
| Ascend DeepSeek V4 FFN W8A8 scales | [`npu/deepseek_v4.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v4.py) | [`test_async_cam_layered.py`](../../../tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py) |
| Ascend CAM dispatch layout | [`async_cam_layout.py`](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_layout.py) | [`test_async_cam_dbo.py`](../../../tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py) |
| Ascend stage metadata and RoPE ownership | [`worker/npu/attention_metadata.py`](../../../afd_plugin/v1/worker/npu/attention_metadata.py) | [`test_attention_metadata.py`](../../../tests/unit/v1/worker/npu/test_attention_metadata.py) |
| Ascend external-routing MoE execution | [`npu/deepseek_v4_external_routing_moe.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v4_external_routing_moe.py) | [`test_deepseek_v4_external_routing_moe_cpu.py`](../../../tests/unit/model_executor/models/test_deepseek_v4_external_routing_moe_cpu.py) |
| Ascend CAM orchestration | [`ffn/npu/remote.py`](../../../afd_plugin/model_executor/ffn/npu/remote.py), [`npu/deepseek_v4.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v4.py) | [CAMP2P runner](../../../tests/unit/model_executor/models/test_camp2p_moe_runner.py), [Async CAM runner](../../../tests/unit/model_executor/models/test_deepseek_v4_cam_layout.py), [`test_async_cam_npu.py`](../../../tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py) |

## Model registration

`register_afd()` leaves vLLM's native architecture lookups unchanged and
registers lazy AFD wrapper paths under `AFD`-prefixed aliases.

| Checkpoint architecture | AFD registry alias | Registered AFD class |
| --- | --- | --- |
| `DeepseekForCausalLM` | `AFDDeepseekForCausalLM` | `AFDDeepseekForCausalLM` |
| `DeepseekV2ForCausalLM` | `AFDDeepseekV2ForCausalLM` | `AFDDeepseekV2ForCausalLM` |
| `DeepseekV2RoutedExperts` | `AFDDeepseekV2RoutedExperts` | `AFDDeepseekV2RoutedExperts` (internal FFN-only alias) |
| `DeepseekV3ForCausalLM` | `AFDDeepseekV3ForCausalLM` | `AFDDeepseekV3ForCausalLM` |
| `DeepseekV32ForCausalLM` | `AFDDeepseekV32ForCausalLM` | `AFDDeepseekV3ForCausalLM` |
| `DeepseekV4ForCausalLM` | `AFDDeepseekV4ForCausalLM` | `AFDDeepseekV4ForCausalLM` |
| `DSparkDraftModel` | Unsupported | `AFDDSparkDeepseekV4ForCausalLM` (Async CAM: eager/native decode Graph A, eager/FULL F) |
| `DeepseekV41ForCausalLM` | `AFDDeepseekV41ForCausalLM` | `AFDDeepseekV41ForCausalLM` (NPU framework implementation, or the CUDA DeepEP M2N adapter) |
| `DeepseekV41RoutedExperts` | `AFDDeepseekV41RoutedExperts` | `AFDDeepseekV41RoutedExperts` (internal FFN-only alias, CUDA) |
| `Gemma4ForCausalLM` (through `--hf-overrides`) | `AFDGemma4ForCausalLM` | `AFDGemma4ForCausalLM` |
| `Gemma4RoutedExperts` | `AFDGemma4RoutedExperts` | `AFDGemma4RoutedExperts` (internal FFN-only alias) |
| `GlmMoeDsaForCausalLM` | `AFDGlmMoeDsaForCausalLM` | `AFDGlmMoeDsaForCausalLM` (CUDA: NVIDIA DSA wrapper, Attention role; NPU: DeepSeek V2-derived) |
| `GlmMoeDsaRoutedExperts` | `AFDGlmMoeDsaRoutedExperts` | `AFDGlmMoeDsaRoutedExperts` (internal CUDA FFN-only alias) |
| `Qwen3MoeForCausalLM` | `AFDQwen3MoeForCausalLM` | `AFDQwen3MoeForCausalLM` |
| `Qwen3MoeRoutedExperts` | `AFDQwen3MoeRoutedExperts` | `AFDQwen3MoeRoutedExperts` (internal FFN-only alias) |
| `Qwen3_5MoeForConditionalGeneration` | `AFDQwen3_5MoeForConditionalGeneration` | `AFDQwen3_5MoeForConditionalGeneration` |
| `Qwen3_5MoeRoutedExperts` | `AFDQwen3_5MoeRoutedExperts` | `AFDQwen3_5MoeRoutedExperts` (internal FFN-only alias) |

Only AFD workers switch their worker-local model configuration to the matching
alias before constructing the AFD model runner. Non-AFD workers keep the
checkpoint architecture and resolve to vLLM's native model class.
For CUDA FFN workers and standalone GPU FFN services using a routed-experts
connector, Qwen3 MoE, DeepSeek V2, DeepSeek V4.1, Gemma 4 and Qwen3.5/3.6 select
their internal FFN-only shell alias (`AFDQwen3MoeRoutedExperts` /
`AFDDeepseekV2RoutedExperts` / `AFDDeepseekV41RoutedExperts` /
`AFDGemma4RoutedExperts` / `AFDQwen3_5MoeRoutedExperts`, backed by
`AFDFFNExpertsModel`) instead of the full model wrapper, also when the
configuration names the wrapper's alias (such as `AFDDeepseekV41ForCausalLM`).

The DeepSeek and DeepSeek V2/V3/V3.2 aliases, and the GLM alias on NPU, share
the DeepSeek V2-derived implementation. GLM-5.x on CUDA, DeepSeek V4, DeepSeek
V4.1, Qwen3 MoE, Qwen3.5/3.6 and Gemma 4 each have a separate wrapper around
their matching native architecture. These aliases express known compatible
architecture families; they do not make any wrapper a generic MoE model API.
As for DeepSeek V4, the DeepSeek V4.1 alias resolves to the Ascend adapter on
hosts with `torch_npu` and to the CUDA DeepEP M2N adapter elsewhere.

## Role-aware module construction

Non-AFD workers use the pinned vLLM model implementation directly. When an AFD
worker selects an AFD alias, `AFDDeepseekV2DecoderLayer` constructs only the
components needed for the selected role while retaining layer normalization
needed by the split execution.

| Layer/component | Attention role | FFN role |
| --- | --- | --- |
| Attention module and KV-facing computation | Constructed and executed. | Not constructed. |
| MoE with `compute_gate_on_attention=false` (Ascend) | DeepSeek V2 constructs the native MoE shell without a gate; its experts are a `FusedMoEFactory` runner without expert weights that sends the hidden states. The other models of this family send through `RemoteFFNProxy`. | Native gate and experts are constructed and executed from connector input. |
| MoE with `compute_gate_on_attention=true`, DeepEP M2N (CUDA) | CUDA builds the native `DeepseekV2MoE`, with its gate and shared-expert MLP. Its experts are vLLM's runner, which selects top-k and runs the shared MLP while the routes are in flight; its weightless routed experts send the top-k IDs and weights with the hidden states and return the combined output. With TP > 1 the block is sequence-parallel: each TP rank sends its slice, with the padding rows unrouted, and runs a replicated shared MLP on it; the TP group then all-gathers the output. | Native `DeepseekV2MoE` without shared experts, only the routed experts for Qwen3.5/3.6 (`AFDQwen3_5MoeRoutedExperts`), or the full native block of DeepSeek-V4, whose gate and shared experts stay unused; runs only the routed experts on the dispatched top-k IDs and weights. |
| Dense MLP, normal mode | Not constructed; output is sent after post-Attention normalization. | Constructed and executed from connector input. |
| Dense MLP with `compute_gate_on_attention=true` | Constructed and executed locally because there is no routed MoE handoff. | Not constructed. |
| Embedding, final norm, pipeline placeholders | Created according to the pinned pipeline-rank rules. | Same wrapper lifecycle rules; only role-required parameters are loaded. |

CUDA MoE splits at the remote-experts boundary. Attention builds the native
`DeepseekV2MoE` under `use_remote_experts_factory()` in `ffn/remote.py`, as for
[DeepSeek V4](../gpu/model_adapters.md#deepseek-v4-cuda-boundary); at TP > 1 a config view turns on
vLLM's token split. `build_expert()` builds the block's
experts with vLLM's `FusedMoEFactory`: no expert weights, and the runner named
by the connector's registration. DeepEP M2N registers vLLM's
runner, through a subclass that keeps a shared-experts output per microbatch
whenever vLLM microbatches: Attention runs the gate, top-k selection, and
shared experts as native, and its routed experts send the routes, with the TP
padding rows unrouted. FFN runs only the routed
experts, and combine returns each token's weighted top-k sum, which the runner
scales as native. CUDA Attention-side remote experts currently reject EPLB. On Ascend,
DeepSeek V2/V2-Lite passes the decoder's 2D activation directly to the
CAMP2P MoE runner. FFN runs the complete native MoE. Dense layers use
`RemoteFFNProxy`. Ascend's remote experts keep the weightless AFD quantization
method through post-load processing.

The full AFD model remains decorated with vLLM's compile support. Backend-only
helpers are imported inside the NPU path so CUDA model import does not require
vLLM-Ascend.

On CUDA, each model passes the vLLM features it doesn't support to
`reject_unsupported_features()` in
[`model_utils.py`](../../../afd_plugin/model_executor/models/model_utils.py),
which rejects them before construction with the same message for every model:
speculative decoding and LoRA for the DeepSeek V2/V3 family, Qwen3 MoE and
Qwen3.5/3.6, and LoRA for DeepSeek V4, whose Attention keeps the MTP hidden
states. `validate_gpu_model_runner_v2_config` already rejects pipeline
parallelism, EPLB and the `use_sequence_parallel_moe` config flag for every GPU
model at Worker startup, so the shared check leaves them out.

## Per-model adapter boundaries

Detailed per-model role boundaries, weight-filter rules, speculative/DBO
interactions, and backend restrictions live in the backend design deep dives:

| Model family | Backend | Deep dive |
| --- | --- | --- |
| GLM-5.x (`GlmMoeDsaForCausalLM`) | CUDA | [GLM-5.x CUDA boundary](../gpu/model_adapters.md#glm-5x-cuda-boundary) |
| DeepSeek V4 | CUDA | [DeepSeek V4 CUDA boundary](../gpu/model_adapters.md#deepseek-v4-cuda-boundary) |
| DeepSeek V4.1 | CUDA | [DeepSeek V4.1 CUDA boundary](../gpu/model_adapters.md#deepseek-v41-cuda-boundary) |
| Qwen3 MoE | CUDA | [Qwen3 MoE CUDA boundary](../gpu/model_adapters.md#qwen3-moe-cuda-boundary) |
| Qwen3.5 / Qwen3.6 MoE | CUDA | [Qwen3.5/3.6 MoE CUDA boundary](../gpu/model_adapters.md#qwen3536-moe-cuda-boundary) |
| Gemma 4 MoE | CUDA | [Gemma 4 MoE CUDA boundary](../gpu/model_adapters.md#gemma-4-moe-cuda-boundary) |
| DeepSeek V4 | Ascend NPU | [DeepSeek V4 Ascend boundary](../npu/model_adapters.md#deepseek-v4-ascend-boundary) |
| DeepSeek V4.1 | Ascend NPU | [DeepSeek V4.1 Ascend boundary](../npu/model_adapters.md#deepseek-v41-ascend-boundary) |

## Forward-context contract

The runner installs `AFDForwardContextMetadata` in
`ForwardContext.additional_kwargs["afd_metadata"]`. Model code reads only that
key through `get_afd_metadata_from_forward_context()`; it does not inspect an
ad-hoc `ForwardContext.afd_metadata` attribute. The current metadata supplies
stage/request/token slicing, stage count, optional transaction ID, and a live
connector reference.

Native V2 creates its context inside `execute_model()`.
During that scope, `use_afd_metadata_provider()`
temporarily wraps `vllm.forward_context.create_forward_context`, lets the
runner install the same `additional_kwargs` entry, and restores the original
function in `finally`. This is a scoped compatibility adapter, not a permanent
global provider.

Async CAM reuses native DBO child slices, attention metadata and execution. The generic adapter
installs `afd_metadata` on the native child context; CAM transfer metadata and
TP/SP layout conversion and the single-window receive hook share the
model-side communication boundary in `connectors/npu/async_cam_runtime/async_cam_layout.py`. Metadata ownership and the live connector reference
remain **draft** under [#88](https://github.com/vllm-project/afd-plugin/issues/88)
and [#105](https://github.com/vllm-project/afd-plugin/issues/105).

## Model execution flow

On Ascend, the DeepSeek V2/V2-Lite decoder calls the CAMP2P runner at MoE
layers and `RemoteFFNProxy` at dense layers. Both send the normalized hidden
states, yield for DBO and receive the completed FFN result for that stage.

The Ascend FFN runner calls the causal-LM wrapper's `compute_ffn_output()`, which
dispatches to the selected decoder layer. Normal mode executes that layer's
MLP. Attention-side-gate mode requires connector-produced group/routing and
quantization metadata and executes the Ascend routed-expert path. Async CAM
returns only routed output in `AFDF2ATransferPayload`; Attention owns the
shared MLP with the
[model-specific TP/SP policy](../npu/model_adapters.md#deepseek-v4-ascend-boundary)
and adds its result after restoring the routed token layout. Pending stages
retain separate shared tensors; failed forwards discard pending routing references.

```mermaid
sequenceDiagram
    participant AttentionLayer as Attention-side decoder layer
    participant Gate as Optional Attention-side MoE gate
    participant Connector
    participant FFNLayer as FFN-side decoder layer

    AttentionLayer->>AttentionLayer: Attention and post-Attention normalization
    opt compute_gate_on_attention
        AttentionLayer->>Gate: Compute routing
        Gate-->>AttentionLayer: top-k weights/ids
    end
    AttentionLayer->>Connector: Hidden states, AFDTransferMetadata, routing payload
    Connector->>FFNLayer: compute_ffn_output(layer_idx)
    alt MoE layer
        FFNLayer->>FFNLayer: Routed-expert computation
        AttentionLayer->>AttentionLayer: Shared-expert computation
    else Dense layer in normal split mode
        FFNLayer->>FFNLayer: Dense MLP computation
    end
    FFNLayer-->>Connector: AFDF2ATransferPayload or hidden states
    Connector-->>AttentionLayer: Matching FFN result
    AttentionLayer->>AttentionLayer: Continue residual/layer pipeline
```

DeepSeek V4 Async CAM uses the same model forward for unsplit execution and
native DBO children. Its registered Async CAM runner sends top-k payloads through
`send_async_cam_remote_call()`. Native peer receive hooks reclaim the single CAM window before another send.
Only the resumed owner restores layout, performs TP collectives, and adds its
shared output. Native DBO owns all microbatch boundaries.

Connector ordering, work items, and transport buffers remain owned by
[connector contracts](connector_contracts.md); graph and DBO mechanics remain
owned by [execution platforms](execution_platforms.md).

## Role-aware weight loading

The wrapper follows pinned vLLM mappings for stacked projections, expert
weights, speculative-layer skips, pipeline-missing parameters, KV-scale
renaming, shared-expert placement, and redundant experts. AFD adds role
filtering:

- Attention loads Attention/common parameters and skips FFN expert parameters.
  When gate-on-Attention is enabled, MoE gate weights retain the native
  `.mlp.gate` path and are also loadable on Attention, while dense MLP
  parameters remain loadable for locally executed dense layers.
- FFN loads the MLP/expert and required common parameters and skips unrelated
  Attention parameters. In gate-on-Attention mode it also skips dense MLP
  parameters because those layers execute on Attention.
- With a routed-experts connector (DeepEP M2N), DeepSeek's MoE `shared_experts`
  parameters load on Attention only; FFN builds its MoE without shared experts.
  Qwen3.5/3.6's FFN shell loads only the routed experts, so its gate and gated
  shared expert load on Attention only too.
- Model-specific missing, fused, redundant, and pipeline parameters retain the
  upstream skip/mapping behavior instead of being treated as AFD errors.

Any change to these filters must be compared against the pinned upstream
loader and validated on both roles. A successful load set is not evidence that
the other role can be omitted from model/accuracy E2E coverage.

## Failure and resource ownership

- Missing `afd_metadata` on an AFD path fails explicitly; an AFD model alias is
  not an implicit local-forward fallback.
- AFD paths that require a connector, top-k payload, group list, or native child
  metadata fail when that input is missing.
- DeepSeek V4 over CAMP2P fails when its remote boundary lacks token-aligned
  input IDs or when their count differs from the transfer's token count.
- Unsupported aux-hidden-state capture, unsupported device gate placement or
  gate quantization, and inconsistent shared-expert dimensions fail explicitly.
- The model owns modules, parameters, local intermediates, and layer
  computation. The runner owns forward-context installation and step
  lifecycle. The connector owns communication resources and transfer state.
- A connector reference in forward metadata grants call access for that
  forward only; model code does not initialize or close it.

## Candidate invariants

The following RFC candidates are non-normative while this document is draft:

- `MODEL-INV-001`: model-side AFD metadata is read from
  `ForwardContext.additional_kwargs["afd_metadata"]`.
- `MODEL-INV-002`: role-aware construction and loading omit components not
  executed by that role while preserving pinned upstream parameter mappings.
- `MODEL-INV-003`: model code owns computation only; runner lifecycle and
  connector resource lifetime do not move into the wrapper.

The live connector reference currently present in forward-context metadata is
not declared a long-term model API.

## Upstream relationship and validation requirements

Changes must be compared with the matching pinned vLLM architecture and
forward-context contract. Run model unit tests and the affected GPU/NPU model
and accuracy E2E paths; weight-loading changes require role-specific evidence.
Forward-context mutations require restoration/error-path tests, and an
architecture registration change requires package registration plus checkpoint
load evidence. A unit-only boundary must not be described as
hardware-validated without corresponding device E2E evidence.

## Limitations and open issues

The common metadata and transfer-state contracts remain DeepSeek-oriented.
Qwen3 MoE reuses only their existing remote-experts boundary and does not expand
them into a generic model API. Metadata ownership and transfer state decisions
remain linked to
[#88](https://github.com/vllm-project/afd-plugin/issues/88) and
[#105](https://github.com/vllm-project/afd-plugin/issues/105).

The current `AFDForwardContextMetadata` shape, connector reference, native
child-context adapters, and architecture aliases remain **draft**. They describe the working
pinned implementation and must not be used as an independent extension promise
until the linked issues and owner review are complete.

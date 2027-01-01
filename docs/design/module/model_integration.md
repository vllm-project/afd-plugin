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
  - "vLLM vllm.models.mistral.mistral5.nvidia"
  - "vLLM vllm.model_executor.layers.fused_moe (FusedMoEFactory, MoERunner, RoutedExperts)"
  - "vLLM vllm.forward_context.ForwardContext"
  - "vLLM vllm.model_executor.model_loader"
verified_platform_refs:
  - "DeepSeek V2 Lite GPU and NPU model E2E paths"
  - "DeepSeek V2 Lite DeepEP M2N 2A2F E2E paths (eager, graph, graph + DBO, Attention TP2)"
  - "Qwen3.6 MoE DeepEP M2N 2A2F E2E paths (eager, graph, Attention TP2), also on the standalone FFN service"
  - "Gemma 4 26B-A4B DeepEP M2N 2A2F E2E paths (eager, graph) on the standalone FFN service, with TRITON_ATTN"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
  - "Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) DeepEP M2N E2E paths on single-node H20-3e at vLLM fc695559 (1A2F eager/graph and 2A2F DP2/TP2 graph on the FFN service)"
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
last_reviewed: 2026-12-28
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
| `remote.py` | Build remote experts, send and receive FFN results, and run CUDA P2P and DeepEP M2N | Connector registry, vLLM MoE factory and forward context |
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
contract once. A base pair carries the hooks every adapter serves, and two
opt-in pairs carry the hooks only some connector paths use:

- `AFDModelHooks` is mixed into the inner model, the class that owns
  `self.layers`. It forwards per-layer hooks to the target decoder layer.
- `AFDCausalLMHooks` is mixed into the outer class returned by `get_model()`.
  It forwards every hook to `afd_inner_model()` and declares the transport
  flags the FFN runners read.
- `AFDRoutedExpertsModelHooks` and `AFDRoutedExpertsCausalLMHooks` add
  `get_routed_experts` for routed-experts connectors.
- `AFDRouterLogitsModelHooks` and `AFDRouterLogitsCausalLMHooks` add
  `compute_experts_output` and `get_experts_routing_spec` for a non-routed
  connector with `compute_gate_on_attention`, where Attention sends router
  logits.

| Hook | Pair | Purpose |
| --- | --- | --- |
| `compute_ffn_output(hidden_states, layer_idx, **ffn_inputs)` | Base | Run one layer's FFN stage on the FFN role. `ffn_inputs` carries transport-specific tensors (`input_ids` on CUDA V4, `topk_ids`/`topk_weights` on NPU Attention-side routing, plus `activation_scale` for MXFP8 payloads); the mixin passes them through unchanged and each layer validates its own payload. |
| `get_experts_layer_indices()` | Base | List the MoE layers. Every inner model overrides it; Gemma 4 keeps vLLM's inner model and overrides it on the CausalLM. |
| `get_routed_experts(layer_idx)` | Routed experts | Return one layer's vLLM `RoutedExperts` module, read by the routed-experts FFN runner. |
| `compute_experts_output(hidden_states, layer_idx, router_logits)` | Router logits | Run one layer's routed experts from router logits sent by Attention, called by the GPU FFN runner. |
| `get_experts_routing_spec(layer_idx)` | Router logits | Return the static router width and dtype the GPU FFN runner uses to size the router-logits receive. Each opting-in model implements it. |

`AFDCausalLMHooks` also declares `afd_requires_input_ids = False` and
`afd_requires_attention_routing = False`. A model that needs the transport to
carry a tensor overrides the flag, and the GPU and NPU FFN runners read it as a
plain attribute instead of probing with `getattr`.

| Adapter | Pairs | Why |
| --- | --- | --- |
| DeepSeek V2 family | Base, routed experts, router logits | Serves routed-experts connectors and GPU P2P with the gate on Attention. |
| Qwen3 MoE | Base, routed experts | Gate on Attention only with DeepEP M2N, a routed-experts connector. |
| Qwen3.5/3.6 | Base | With DeepEP M2N, the FFN role is the experts-only shell, which serves the routed experts itself. |
| Gemma 4 | Base, on the CausalLM | DeepEP M2N only; Attention keeps vLLM's inner model, and the FFN role is the experts-only shell, which serves the routed experts itself. |
| Mistral 5 | Base | DeepEP M2N only; Attention runs the Shortcut Latent MoE trunk (overlapping Mixer and Shared Expert with remote routed experts) without DBO, and the FFN role is the experts-only shell (`AFDMistral5RoutedExperts`), which serves the latent routed experts itself. |
| CUDA DeepSeek V4 | Base, routed experts | Gate on Attention only with DeepEP M2N. Its MoE sits under `layer.ffn`, so its inner model overrides `get_routed_experts`. |
| Ascend DeepSeek V4 | Base | Attention-side routing travels as `topk_ids`/`topk_weights` through `compute_ffn_output`. Its inner model keeps a native `get_experts_routing_spec`. |

Each adapter keeps only model-specific hooks (`get_experts_layer_indices`, a
native `get_experts_routing_spec`, a layer-specific `compute_experts_output`,
or CUDA V4's `get_routed_experts` for `layer.ffn`). NPU DSpark retains its own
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
| Mistral 5 CUDA Shortcut Latent MoE boundary | [`mistral5.py`](../../../afd_plugin/model_executor/models/mistral5.py) | [`test_mistral5.py`](../../../tests/unit/model_executor/models/test_mistral5.py), [`test_mistral5.py` E2E](../../../tests/e2e/models/mistral5/test_mistral5.py) |
| CUDA routed-experts kernels | [`ffn/gpu/routed_experts.py`](../../../afd_plugin/model_executor/ffn/gpu/routed_experts.py) | [`test_routed_experts.py`](../../../tests/unit/model_executor/ffn/gpu/test_routed_experts.py), FFN expert output vs fp32 math in [`test_deepep_m2n_gpu.py`](../../../tests/gpu/test_deepep_m2n_gpu.py) |
| CUDA remote-experts boundary | [`ffn/remote.py`](../../../afd_plugin/model_executor/ffn/remote.py), [`gpu/p2p.py`](../../../afd_plugin/connectors/gpu/p2p.py) | [`test_remote.py`](../../../tests/unit/model_executor/ffn/test_remote.py), [`test_p2p_experts_contract.py`](../../../tests/unit/connectors/test_p2p_experts_contract.py), [`test_deepseek_v2_proxy.py`](../../../tests/unit/model_executor/models/test_deepseek_v2_proxy.py), bit-exact native-kernel parity in [`test_attention_routing.py`](../../../tests/gpu/test_attention_routing.py) |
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
| `Mistral5ForCausalLM` | `AFDMistral5ForCausalLM` | `AFDMistral5ForCausalLM` |
| `Mistral5ForConditionalGeneration` | `AFDMistral5ForConditionalGeneration` | `AFDMistral5ForConditionalGeneration` |
| `Mistral5RoutedExperts` | `AFDMistral5RoutedExperts` | `AFDMistral5RoutedExperts` (internal FFN-only alias) |
| `Qwen3MoeForCausalLM` | `AFDQwen3MoeForCausalLM` | `AFDQwen3MoeForCausalLM` |
| `Qwen3MoeRoutedExperts` | `AFDQwen3MoeRoutedExperts` | `AFDQwen3MoeRoutedExperts` (internal FFN-only alias) |
| `Qwen3_5MoeForConditionalGeneration` | `AFDQwen3_5MoeForConditionalGeneration` | `AFDQwen3_5MoeForConditionalGeneration` |
| `Qwen3_5MoeRoutedExperts` | `AFDQwen3_5MoeRoutedExperts` | `AFDQwen3_5MoeRoutedExperts` (internal FFN-only alias) |

Only AFD workers switch their worker-local model configuration to the matching
alias before constructing the AFD model runner. Non-AFD workers keep the
checkpoint architecture and resolve to vLLM's native model class.
For CUDA FFN workers and standalone GPU FFN services using a routed-experts
connector, Qwen3 MoE, DeepSeek V2, DeepSeek V4.1, Gemma 4, Qwen3.5/3.6 and
Mistral 5 select their internal FFN-only shell alias (`AFDQwen3MoeRoutedExperts` /
`AFDDeepseekV2RoutedExperts` / `AFDDeepseekV41RoutedExperts` /
`AFDGemma4RoutedExperts` / `AFDQwen3_5MoeRoutedExperts` /
`AFDMistral5RoutedExperts`, backed by
`AFDFFNExpertsModel`) instead of the full model wrapper, also when the
configuration names the wrapper's alias (such as `AFDDeepseekV41ForCausalLM`).

The DeepSeek and DeepSeek V2/V3/V3.2 aliases, and the GLM alias on NPU, share
the DeepSeek V2-derived implementation. GLM-5.x on CUDA, DeepSeek V4, DeepSeek
V4.1, Qwen3 MoE, Qwen3.5/3.6, Gemma 4 and Mistral 5 each have a separate wrapper around
their matching native architecture. These aliases express known compatible
architecture families; they do not make any wrapper a generic MoE model API.
As for DeepSeek V4, the DeepSeek V4.1 alias resolves to the Ascend adapter on
hosts with `torch_npu` and to the CUDA DeepEP M2N adapter elsewhere.
Mistral 5 and Qwen3.5/3.6 resolve only on CUDA.

## Role-aware module construction

Non-AFD workers use the pinned vLLM model implementation directly. When an AFD
worker selects an AFD alias, `AFDDeepseekV2DecoderLayer` constructs only the
components needed for the selected role while retaining layer normalization
needed by the split execution.

| Layer/component | Attention role | FFN role |
| --- | --- | --- |
| Attention module and KV-facing computation | Constructed and executed. | Not constructed. |
| MoE with `compute_gate_on_attention=false` | CUDA constructs the native MoE shell without a gate; its experts are a `FusedMoEFactory` runner without expert weights that sends the hidden states. NPU sends after post-Attention normalization. | Native gate and experts are constructed and executed from connector input. |
| MoE with `compute_gate_on_attention=true`, CUDA P2P | CUDA keeps the native gate on the shell and passes it to the `FusedMoEFactory` runner, which applies it and sends the router logits with the hidden states. | Expert MLP is constructed and consumes transferred router logits or routed payloads without rerunning the gate. |
| MoE with `compute_gate_on_attention=true`, DeepEP M2N (CUDA) | CUDA keeps the native gate and builds the native shared-expert MLP on the shell. Its experts are vLLM's runner, which selects top-k and runs the shared MLP while the routes are in flight; its weightless routed experts send the top-k IDs and weights with the hidden states and return the combined output. With TP > 1 the shell is sequence-parallel: each TP rank sends its slice, with the padding rows unrouted, and runs a replicated shared MLP on it; the TP group then all-gathers the output. | Native `DeepseekV2MoE` without shared experts, only the routed experts for Qwen3.5/3.6 (`AFDQwen3_5MoeRoutedExperts`), or the full native block of DeepSeek-V4, whose gate and shared experts stay unused; runs only the routed experts on the dispatched top-k IDs and weights. |
| Dense MLP, normal mode | Not constructed; output is sent after post-Attention normalization. | Constructed and executed from connector input. |
| Dense MLP with `compute_gate_on_attention=true` | Constructed and executed locally because there is no routed MoE handoff. | Not constructed and a dense-layer FFN compute request is rejected. |
| Embedding, final norm, pipeline placeholders | Created according to the pinned pipeline-rank rules. | Same wrapper lifecycle rules; only role-required parameters are loaded. |

CUDA MoE splits at the remote-experts boundary. Attention keeps native
`DeepseekV2MoE.forward`, and `build_expert()` in `ffn/remote.py` builds its
experts with vLLM's `FusedMoEFactory`: no expert weights, and the runner named
by the connector's registration. With gate-on-FFN, the P2P runner sends the
hidden states and FFN runs its native internal-router MoE. With
gate-on-Attention, it also applies the gate and sends the router logits; FFN
executes its external-router experts path. DeepEP M2N registers vLLM's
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
parallelism, EPLB and the `use_sequence_parallel_moe` config flag for GPU
models at Worker startup (except DeepEP M2N Attention wrappers listed in
`ATTENTION_DP_TP_MODEL_ARCHITECTURES` that split routed tokens across TP
independently of `use_sequence_parallel_moe`, such as Mistral 5), so the shared
check leaves them out.

### GLM-5.x CUDA boundary

vLLM serves `GlmMoeDsaForCausalLM` on CUDA with its NVIDIA DSA model
(`vllm.models.deepseek_v32.nvidia.model`): DeepSeek V2/V3 orchestration with
MLA plus the lightning indexer, fused embedding/RMSNorm, and an MLP output
left un-reduced until the next layer's fused all-reduce + RMSNorm.
[`deepseek_v32.py`](../../../afd_plugin/model_executor/models/deepseek_v32.py)
gives each role its own model. On Attention, `AFDGlmMoeDsaForCausalLM`
subclasses vLLM's DSA causal LM and copies no constructor. vLLM's
`DeepseekV2MoE` builds its routed experts through DeepSeek-V2's
`FusedMoEFactory` name; while vLLM's constructor runs, that name builds
remote experts with `build_expert()`, given the block's gate and shared
experts (vLLM's MoE runner routes, dispatches and combines). The swap is held
under a lock, applies to the constructing thread only, refuses to run if the
name is already replaced, refuses fused shared experts, and is restored
afterwards; the MTP draft, built later, keeps local experts. A one-pass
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

The wrapper requires `DeepEPM2NAFDConnector` with
`compute_gate_on_attention=true` and rejects Attention TP > 1 (the native
layer would all-reduce the connector's complete rows TP times), PP and
sequence-parallel MoE. The GPU worker preflight
(`validate_gpu_model_runner_v2_config`) rejects P2P, Attention TP > 1 and the
FFN Worker before distributed init, so both roles fail together; the models
repeat these checks at construction. MTP runs natively on the Attention ranks with the
native draft model and its local experts. Under DBO,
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
the target's full-batch buffers. The FFN runs the modular experts kernel vLLM
builds for its `--moe-backend`: MXFP4 routed experts, including
compressed-tensors W4A8 MXFP4, use `humming` (W4A8 on the checkpoint's block-128
FP8 activations, so the payload is FP8), and block-128 FP8 experts use
`deep_gemm`, which also takes the FP8 payload.

### DeepSeek V4 CUDA boundary

`AFDDeepseekV4ForCausalLM` wraps vLLM's NVIDIA DeepSeek V4 implementation and
splits immediately around each decoder FFN. Attention owns Attention, all mHC
residual-stream state and normalization, embeddings/finalization, auxiliary
CUDA streams, and sparse-index buffers. It sends only the normalized
two-dimensional FFN activation plus token-aligned `input_ids` through the
remote experts of vLLM's own `DeepseekV4MoE`. FFN owns the complete native
`DeepseekV4MoE`, including its hash router, and returns the FFN activation.

Attention builds the native `DeepseekV4MoE` under
`use_remote_experts_factory()` in `ffn/remote.py`: for that one constructor
call, and only on its thread, the module's `FusedMoEFactory` name builds the
experts with `build_expert()`. Constructors take the swap one at a time under
a lock, a factory someone else replaced is refused, and the name is restored
afterwards, also when construction fails. The gate and the shared experts are
then dropped, so the block
keeps no parameters and vLLM's own decoder-layer and MoE forward run on
Attention. `AFDRemoteMoERunner` owns metadata creation, stage selection and
send/yield/receive
ordering. mHC broadcast-weight finalization delegates to the native model on
Attention; the FFN role skips it because it owns no mHC parameters.

Over DeepEP M2N, Attention keeps the gate, including the hash table, and the
shared experts: vLLM's runner routes the hash layers by token ID, its router
scales the top-k weights as native, and the routes replace the token IDs in
the send. Attention TP must be 1, because AFD keeps V4's sequence parallelism
off. The FFN runs the routed experts as for any M2N model; see
[routed-experts forward](ffn_runtime.md#routed-experts-forward).

Role-aware weight filtering keeps layer `.ffn` parameters on FFN (over DeepEP
M2N, the gate and the shared experts on both roles) and all other layer-local
and mHC head parameters on Attention; common non-layer paths remain available
to both roles for the native loader lifecycle. The adapter is CUDA-only and
requires synchronous `P2pNcclAFDConnector` with
`compute_gate_on_attention=false` or DeepEP M2N with
`compute_gate_on_attention=true`, and pipeline-parallel size 1. It rejects
LoRA and the `deep_gemm_mega_moe` backend, and the GPU validator rejects
sequence-parallel MoE and EPLB. The P2P
connector validates one-dimensional `torch.int32` input IDs and preallocates
their receive buffers for graph execution. See the
[runtime matrix](../../support.md#tested-runtime-matrix) for tested
CUDA configurations and validation limits.

### DeepSeek V4 Ascend boundary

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
quantization. FFN loads neither a draft head nor embeddings. Each native draft proposal
installs its own AFD metadata and opts out of cross-DP synchronization; native
sampling, rejection, heads and context-KV updates are inherited. The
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

The synchronous 2A2F and 8A8F E2E profiles check concurrent serving.
Async CAM profiles also check answers. The
[950DT results](../../support.md#ascend-950dt-results) cover the synchronous
2A2F smoke case and Async Mega 2A2F, including the default-size GSM8K check
with and without Attention DBO. DSpark, W4A8 and W8A8 still need 910C
device validation on the current stack. See [E2E testing](e2e_testing.md)
and the [layered guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#w4a8-and-w8a8-layered-gmm).

### DeepSeek V4.1 Ascend boundary

[`npu/deepseek_v41/model.py`](../../../afd_plugin/model_executor/models/npu/deepseek_v41/model.py)
wraps vLLM-Ascend's native `AscendDeepseekV41LLMForCausalLM`. V4.1 is a distinct
architecture rather than a V4 variant: it adds source-shared hybrid attention
state, candidate-index buffers, Engram n-gram memory, and bounded decoder
replay. Attention therefore keeps the complete native decoder forward and only
the FFN slot depends on the connector. Synchronous CAMP2P uses a parameter-free
`RemoteFFNProxy` on Attention and the complete native `DeepseekV41MoE` on FFN.
Plain Async CAM is rejected at admission.

For synchronous CAMP2P the CAM exchange matches DeepSeek V4, so
the adapter subclasses
`AFDDeepseekV4MoE` only to widen `forward` with the native
`already_sequence_parallel` argument.
Gate-on-FFN reuses the V4 Hash-id proxy.

Engram tables, candidate buffers, and shared attention state exist only on
Attention. The FFN role declares `has_engram = False`, so the inherited native
`load_weights` drops every `.engram.` path, and role filtering classifies
`engram` paths as Attention-only. Synchronous CAMP2P disables decoder replay on Attention: its custom op cannot carry a cross-role CAM exchange, so each layer runs
eagerly instead. Engram configurations still reject native DBO and
microbatching, matching the upstream engine-level constraint.

For synchronous CAMP2P, weights are filtered once by layer-stage path before
the native loader runs. `attn`/`self_attn` and `engram` load on Attention;
`ffn`/`mlp` parameters load on FFN except gate parameters, which follow
`compute_gate_on_attention` and the vision-only `gate.bias_vl` bias, which is
FFN-only; norms, `hc_*` state, and non-layer paths load on both roles;
`vision.`, `aligner.`, `image_`, and `mtp.` paths are dropped after removing
an optional `model.` prefix for classification. Original names reach the loader
unchanged. An unclassified
layer path raises instead of silently loading on both roles.

The synchronous path requires Ascend NPU, text-only execution through
`--language-model-only`, pipeline-parallel size 1, synchronous CAMP2P and
`compute_gate_on_attention=false`. It rejects Async CAM/Async Mega, EPLB,
prefill/decode context parallelism, speculative decoding, LoRA, and
`cache_config.swa_bounded_replay` during construction. On A5 (4A4F, Engram on,
`FULL_DECODE_ONLY` graph) the full GSM8K set scored 95.75 eager / 95.60 graph
and the 128×8222/32 synthetic run reached 375,661 total token/s with zero failed
requests on the earlier synchronous revision (see the [support matrix](../../support.md)). Numerical parity against the colocated native model and long stability
runs remain unqualified.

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

### DeepSeek V4.1 CUDA boundary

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

### Qwen3 MoE CUDA boundary

`AFDQwen3MoeModel` uses the native `decoder_layer_type` injection hook. The
Attention role constructs native Qwen Attention and normalization modules, and
for MoE layers vLLM's own `Qwen3MoeSparseMoeBlock`, built from a config view
without the shared expert under `use_remote_experts_factory()`, as for
DeepSeek V4. With P2P, it sends hidden states and FFN
runs the complete native MLP or MoE block; `compute_gate_on_attention=false`
is required. With DeepEP M2N, Attention owns gate/top-k and FFN runs routed
experts only; this requires `compute_gate_on_attention=true`, every layer to
be MoE, and no shared expert. With Attention TP > 1 the M2N block is
sequence-parallel, as in DeepSeek's M2N row: each TP rank sends its slice of
the tokens, with the padding rows unrouted, and the TP group then all-gathers
the output. Native weight loading follows role-based filtering.

Both paths are CUDA-only and reject speculative decoding and LoRA during
construction. The GPU validator rejects the `use_sequence_parallel_moe` config
flag, EPLB and pipeline parallelism before that.

### Qwen3.5/3.6 MoE CUDA boundary

`AFDQwen3_5MoeForConditionalGeneration` is a distinct wrapper around vLLM's
native hybrid Qwen3.5/3.6 architecture. Attention owns embeddings, norms, and
linear/full-attention state. Its MoE is vLLM's own `Qwen3NextSparseMoeBlock`,
built under `use_remote_experts_factory()` as for Qwen3 MoE. With P2P it is
built from a config view without the shared expert, then drops the gate and
the shared-expert gate; it sends hidden states only, and FFN owns the gate and
all experts. With DeepEP M2N, as in DeepSeek's M2N row, Attention keeps the
gate and the gated shared expert, sends the routes and runs the shared expert;
the FFN role builds `AFDQwen3_5MoeRoutedExperts`, which holds and loads only
the routed experts, as vLLM's block builds them. At
Attention TP > 1 the block is built from a parallel-config view with vLLM's
token split on, so vLLM builds the shared expert whole and each TP rank runs it
on its own slice. A shared expert that vLLM would fuse into the experts kernel
is refused: the runner runs only the shared expert it is given.

This path is CUDA-only, text-only, and requires `--language-model-only`,
`compute_gate_on_attention=true` with DeepEP M2N and `false` otherwise, and
`pipeline_parallel_size=1`. It rejects multimodal execution, speculative
decoding, and LoRA before language-model construction, and the GPU validator
rejects sequence-parallel MoE and EPLB; NPU model-config resolution fails
before model loading. GDN DBO is unsupported under native hybrid/multimodal
DBO validation; ordinary eager and graph execution remain supported. The
2A1F suite keeps static EP and PP1. Async communication, multi-node,
quantization, and performance remain outside the validated scope.

### Gemma 4 MoE CUDA boundary

`AFDGemma4ForCausalLM` serves the text model of Gemma 4 MoE checkpoints, whose
config names the multimodal class: every role and the native control run with
`--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'`. Each native
decoder layer runs the dense MLP and the MoE branch side by side, and its
router reads the residual, not the experts' input. Attention therefore keeps
vLLM's whole model, constructor and forward. While vLLM's `Gemma4ForCausalLM`
constructor runs, `gemma4.FusedMoEFactory` builds the experts through
`build_expert()` without a gate (`model_computes_router_logits`): they pick
the top-k from the router's logits and send the routes. The FFN role builds
only the experts (`AFDGemma4RoutedExperts`, `gelu_tanh`) and loads the fused
3-D expert tensors. On Attention, `hf_to_vllm_mapper` maps those tensors to
`None`, so vLLM's loader skips them and loads everything else.

This path is CUDA-only and DeepEP M2N only, with Attention TP1: the native MoE
branch has no sequence-parallel split. It rejects P2P, DBO and ubatching,
quantized checkpoints, the dense Gemma 4 sizes, speculative decoding and LoRA
during construction.

### Mistral 5 CUDA boundary

[`mistral5.py`](../../../afd_plugin/model_executor/models/mistral5.py) wraps
vLLM's NVIDIA Mistral 5 Shortcut Latent MoE architecture for CUDA over DeepEP
M2N without DBO. vLLM 0.36.0 gets that architecture from the
[`mistral5` backport](compatibility_and_patches.md#vllm-source-backports). On Attention, `AFDMistral5ForConditionalGeneration` enforces
text-only `--language-model-only` execution and builds `AFDMistral5ForCausalLM`
(or `AFDMistral5ForCausalLM` can be used directly for text-only configs). Each
`AFDMistral5DecoderLayer` replaces `MistralLatentMoE.experts` with weightless
remote experts via `use_remote_experts_factory()` and keeps SM100 sequence-
parallel wide residual disabled.

Because Mistral 5 routes and down-projects directly from the pre-mixer
wide-residual shortcut (`block_input[1]`), each MoE decoder layer executes a
two-phase overlap through opaque custom ops:

1. Before the mixer (`MistralGDPAttention` or `MistralSparseMQAAttention`),
   Attention runs `gate`, `routed_expert_down_proj` (`hidden_size` to
   `moe_latent_size`), top-k selection, and DeepEP M2N dispatch on Attention's
   dedicated lane stream. At Attention TP > 1, tokens are chunked via
   `sequence_parallel_chunk`, padding rows are unrouted, and each TP rank sends
   only its latent slice.
2. While FFN ranks run the routed experts in latent space, Attention executes
   the mixer, wide-residual update, and `shared_experts` on the compute stream.
3. After `shared_experts`, Attention collects the combined latent output (with
   a compiler data dependency on `shared_output` so compilation preserves the
   overlap window), all-gathers across TP when TP > 1, runs
   `routed_expert_norm` and `routed_expert_up_proj`, and writes both updates
   into `ffn_wide_residual`.

`DeepEPM2NAFDConnector` sizes its wire width from `moe_latent_size` when
present and always allocates a dedicated lane stream on Attention so single-
lane Shortcut dispatch and combine stay off the compute stream and rejoin
within each layer for `FULL_DECODE_ONLY` CUDA graph capture. On FFN,
`AFDMistral5RoutedExperts` constructs only the MoE blocks' latent routed
experts (`CLAMPED_RELU2_NO_MUL`, packed MXFP4 or unquantized) and maps
consolidated sublayer checkpoint keys via `blocks_of_sublayers` and
`map_mistral5_weight_name`, while Attention skips `.mlp.experts.*`, vision,
and MTP tensors.

This path is CUDA-only, text-only (`--language-model-only` for multimodal
checkpoints), and DeepEP M2N only with `compute_gate_on_attention=true`.
Attention accepts `DP > 1` combined with `TP > 1` even though vLLM sets
`use_sequence_parallel_moe` automatically for that layout, because
`AFDMistral5DecoderLayer` splits routed tokens across TP directly via
`sequence_parallel_chunk` and keeps `sp_residual` disabled. The FFN runs on the
standalone FFN service only; the GPU worker preflight rejects the `vllm serve`
FFN Worker before distributed init. It also rejects DBO/ubatching, dense-only
checkpoints, missing `moe_latent_size`, speculative decoding, LoRA, and NPU
execution.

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

The FFN runner calls the causal-LM wrapper's `compute_ffn_output()`, which
dispatches to the selected decoder layer. Normal mode executes that layer's
MLP. Attention-side-gate mode requires connector-produced group/routing and
quantization metadata and executes the Ascend routed-expert path. Async CAM
returns only routed output in `AFDF2ATransferPayload`; Attention owns the
shared MLP with the model-specific TP/SP policy above and adds its result
after restoring the routed token layout. Pending stages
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
        Gate-->>AttentionLayer: top-k weights/ids and optional router logits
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
- DeepSeek V4 fails when its remote boundary lacks token-aligned input IDs or
  when those IDs have the wrong shape/dtype for P2P transfer.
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

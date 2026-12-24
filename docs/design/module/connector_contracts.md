---
title: Connector contracts
kind: module
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@ronenkat"
primary_code_paths:
  - "afd_plugin/connectors/**/*.py"
  - "afd_plugin/connectors/npu/bin/**"
  - "afd_plugin/distributed/**/*.py"
related_code_paths:
  - "afd_plugin/v1/worker/**"
  - "afd_plugin/model_executor/**"
  - "afd_plugin/compat/npu/ops.py"
depends_on:
  - "plugin_boundary.md"
  - "execution_platforms.md"
validation_paths:
  - "tests/unit/fakes/**"
  - "tests/unit/connectors/**"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py"
  - "tests/unit/distributed/**"
  - "tests/gpu/**"
  - "tests/npu/test_async_cam_connector.py"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "NPU target: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
  - "vLLM-Ascend target 86f638ed289d480cac305f2a94b1fdbfbe74f3b5"
  - "vLLM vllm.forward_context.DPMetadata"
  - "vLLM vllm.distributed.parallel_state"
  - "PyTorch torch.distributed process-group APIs used by the pinned runtime"
verified_platform_refs:
  - "P2pNcclAFDConnector GPU unit and E2E paths"
  - "DeepEPM2NAFDConnector GPU unit, device, Qwen3 MoE, Qwen3.6 MoE, DeepSeek-V2-Lite and Gemma 4 E2E paths"
  - "Ascend 950DT: V2-Lite CAMP2P and V4-Flash CAMP2P and Async Mega at 401ef2544977, docs/support.md"
related_issues:
  - "#88"
  - "#89"
  - "#105"
  - "#107"
  - "#129"
last_reviewed: 2026-12-28
---

# Connector contracts

## Purpose and boundary

This document owns connector factory behavior, lifecycle, transfer semantics,
control-plane behavior, topology, process groups, payloads, and cleanup. User
installation, launch examples, and deployment recipes remain separate guides.

## Ownership and dependency direction

Connectors consume common configuration and platform operations. Attention,
FFN, and model integration consume connector contracts; connector code must not
depend on role worker implementations.

Async CAM's `npu/async_cam_runtime/` package owns startup, Push/Pull sessions,
FFN executors, and Attention-side DBO handoff and TP/SP payload conversion.
Model adapters choose sequence-parallel behavior and call the boundary helpers;
native vLLM DBO retains scheduling and microbatch ownership.

## Implementation evidence

| Area | Source | Focused validation |
| --- | --- | --- |
| Base surface and lazy factory | [`base.py`](../../../afd_plugin/connectors/base.py), [`factory.py`](../../../afd_plugin/connectors/factory.py) | [P2P factory and construction tests](../../../tests/unit/connectors/test_p2p_connector.py), [metadata contracts](../../../tests/unit/connectors/test_metadata.py) |
| Payloads and control-plane codec | [`metadata.py`](../../../afd_plugin/connectors/metadata.py) | Connector unit tests and [`test_forward_context.py`](../../../tests/unit/test_forward_context.py) |
| CUDA P2P | [`gpu/p2p.py`](../../../afd_plugin/connectors/gpu/p2p.py), [`topology.py`](../../../afd_plugin/distributed/topology.py) | [`test_p2p_connector.py`](../../../tests/unit/connectors/test_p2p_connector.py), [DeepSeek-V2-Lite E2E](../../../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) |
| CUDA DeepEP M2N | [`gpu/deepep_m2n/`](../../../afd_plugin/connectors/gpu/deepep_m2n/), `AFDRoutedExpertsConnector` in [`base.py`](../../../afd_plugin/connectors/base.py) | [`test_deepep_m2n_connector.py`](../../../tests/unit/connectors/test_deepep_m2n_connector.py), [`test_deepep_m2n_nccl.py`](../../../tests/unit/connectors/test_deepep_m2n_nccl.py), [`test_deepep_m2n_nixl_afd.py`](../../../tests/unit/connectors/test_deepep_m2n_nixl_afd.py), [GPU device tests](../../../tests/gpu/README.md), [Qwen3 MoE E2E](../../../tests/e2e/models/qwen3_moe/test_qwen3_moe.py), [DeepSeek-V2-Lite E2E](../../../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) (`test_deepseek_v2_lite_deepep_m2n`) |
| CUDA async NVSHMEM (staged) | [`gpu/async_nvshmem/`](../../../afd_plugin/connectors/gpu/async_nvshmem/) (`GpuAsyncAFDConnector`, not yet factory-registered) | [Unit tests](../../../tests/unit/connectors/gpu/async_nvshmem/test_connector.py), [GPU device tests](../../../tests/gpu/test_async_gpu.py) |
| Ascend CAMP2P | [`npu/camp2p/connector.py`](../../../afd_plugin/connectors/npu/camp2p/connector.py) | [`test_camp2p_connector.py`](../../../tests/unit/connectors/test_camp2p_connector.py), [`test_camp2p_token_ids.py`](../../../tests/unit/connectors/test_camp2p_token_ids.py), [`test_external_routing.py`](../../../tests/unit/connectors/test_external_routing.py), [DeepSeek-V2-Lite E2E](../../../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) |
| Ascend CAM async | [`npu/async_cam.py`](../../../afd_plugin/connectors/npu/async_cam.py), [`Push/Pull sessions`](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py) | [Connector unit tests](../../../tests/unit/connectors/test_async_cam_connector.py), [CAM host contracts](../../../tests/unit/connectors/npu/test_async_cam.py), [fused routing device test](../../../tests/npu/test_async_cam_connector.py), [`test_async_cam_npu.py`](../../../tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py) |
| Ascend Mega (A5) | [`npu/async_mega/`](../../../afd_plugin/connectors/npu/async_mega/) | [`test_connector.py`](../../../tests/unit/connectors/npu/async_mega/test_connector.py), [`test_dispatch.py`](../../../tests/unit/connectors/npu/async_mega/test_dispatch.py), [`test_mega_remote.py`](../../../tests/unit/connectors/npu/async_mega/test_mega_remote.py), [`test_mega_topology.py`](../../../tests/unit/connectors/npu/test_mega_topology.py), [Mega E2E](../../../tests/e2e/models/deepseek_v4_flash/test_mega_npu.py) |
| Process-group construction | [`afd_process_group.py`](../../../afd_plugin/distributed/afd_process_group.py) | Connector initialization tests plus platform E2E paths |

## Factory and construction

`AFDConnectorFactory` stores lazy loaders, so importing the factory does not
import CUDA or Ascend implementations. Built-in names are registered at module
load time. `create_connector(rank, local_rank, vllm_config, afd_config=None)`
parses configuration when needed, resolves the runtime role rank from the
worker's global DP rank and local PCP/TP coordinates, and constructs the
selected class. Every connector receives that resolved role rank and is only
responsible for mapping it into its backend-specific world rank. A loader must
resolve to an `AFDConnectorBase` subclass; duplicate registration is rejected
unless `replace=True`, and unknown names fail before resource initialization.

The registry method is a usable implementation hook, but the complete public
extension contract is **draft**. Configuration still rejects names outside its
separate hard-coded allow-list, so factory registration alone is insufficient
for an external connector.

Each connector class implements `parse_extra_config()` and construction stores
the resulting immutable `ConnectorExtraInfo` as `extra_info`. The factory can
also parse this information without constructing communication resources,
which lets feature validation use the same connector-owned schema.

## Connector-owned configuration

`AFDConfig.connector_extra_config` stores the connector-specific mapping.
Unknown fields fail in the selected connector parser.

| Connector | Accepted connector-specific fields |
| --- | --- |
| `P2pNcclAFDConnector` | None; the mapping must be empty. |
| `DeepEPM2NAFDConnector` | `transport` (default `afdep`, `nccl` or `nixl_afd`, see [`transport.py`](../../../afd_plugin/connectors/gpu/deepep_m2n/transport.py)), `capacity_tokens_per_rank`, `num_lanes`, `bucket_granularity`, `cpu_sync_min_tokens`, `num_sms`, `num_sms_by_bucket`, `num_qps`, `expert_num_sms`, `combine_sm_handoff`, `cpu_timeout_s`, `gpu_timeout_s`, and a nested `network` mapping (`gin`, `hybrid`, `rdma_traffic_class`). All are optional; see the [DeepEP M2N guide](../../gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#connector_extra_config) for defaults. |
| `CAMP2pAFDConnector` | `core_num`, optional `attn_core_num` / `ffn_core_num`, `compute_gate_on_attention`, `quant_mode`, and optional positive `hccl_buffer_size`. Core counts must be positive. Gate placement follows the common `afd.compute_gate_on_attention` field; the connector-local copy is kept for compatibility and does not select the mode. `true` requires DeepSeek-V4 at TP=1; DBO/ubatching also needs Attention DP > 1 with exactly two microbatches. `quant_mode` accepts `0` (BF16 activation) and `4` (E4M3 activation with its E8M0 MX scale); `4` additionally requires the common gate field to be `true`, equal Attention and FFN rank counts between 1 and 32 per side, at least three AIV cores, and an `a2e` operator whose schema takes `x_scale` and `quant_mode`. |
| `CAMAsyncAFDConnector` | `dynamicQuant`, `ffn_mega_moe`, `attn_ranks_per_dp`, and optional positive `hccl_buffer_size`. Attention microbatching uses native DBO configuration. |
| `CAMAsyncMegaAFDConnector` | Optional `attn_ranks_per_dp` (number of Attention ranks per DP replica, TP x PCP). Experimental Ascend A5 eager connector; requires `async_dp=true`, `compute_gate_on_attention=true`, and `enable_fused_mc2=0`. |

The common `afd_process_group_timeout_s` defaults to 120 seconds and controls
AFD rendezvous. `hccl_buffer_size` sizes connector-owned HCCL domains in MB;
for Async CAM window alignment with `HCCL_BUFFSIZE`, see
[communication window configuration](../npu/cam_async_routed_ops.md#communication-window-configuration).

The common `compute_gate_on_attention` field remains on `AFDConfig` and is the
model-routing selector. CUDA P2P supports both values; DeepEP M2N requires
`true`. CAMP2P also parses a connector-local field with that name, retained for
backwards compatibility with older configurations and ignored for routing: the
synchronous NPU runtime selects Attention-side routing from the common field, so
deployments leave the connector-local copy unset. The supported synchronous
shape is `true` on both roles for DeepSeek-V4 at TP=1; native DBO/ubatching is supported when Attention DP > 1 with exactly two microbatches.
CAM async requires the common field to be `true`.

## Current connector modes

| Connector | Platform | World ordering | Control plane | FFN step selection |
| --- | --- | --- | --- | --- |
| `P2pNcclAFDConnector` | CUDA | FFN ranks, then Attention ranks | `P2pNcclAFDControlPlane`; stage DP metadata over a separate NCCL group | `connector.control_plane is not None` |
| `DeepEPM2NAFDConnector` | CUDA | FFN ranks, then Attention ranks | `DeepEPM2NAFDControlPlane`; Attention rank 0 sends each step's binary-packed payload to every FFN rank over a dedicated CPU TCP channel | `connector.control_plane is not None`; the FFN worker selects `GPUFFNRoutedExpertsModelRunner` |
| `CAMP2pAFDConnector` | Ascend | FFN ranks, then Attention ranks | `CAMP2pAFDControlPlane`; stage DP metadata over Gloo plus HCCL data groups | `connector.control_plane is not None` |
| `CAMAsyncAFDConnector` | Ascend | Attention ranks, then FFN ranks | `None`; routing/token metadata travels with CAM dispatch payloads | `connector.control_plane is None` |
| `CAMAsyncMegaAFDConnector` | Ascend (A5) | Attention ranks, then FFN ranks | `None`; layer index and generation travel in the shared Mega window | `connector.control_plane is None`; FFN worker selects `MegaNPUFFNModelRunner` |

The CUDA P2P mapping requires
`num_attention_ranks >= num_ffn_ranks`. Each FFN rank owns a subgroup containing
itself and consecutive Attention peers; the peers are distributed in blocks that
differ in size by at most one, so an integral A/F ratio is not required. DeepEP M2N
accepts any A/F ratio but requires `num_experts` to be divisible by `F`; FFN
rank `g` owns experts `[g * E/F, (g + 1) * E/F)`. CAMP2P also
requires at least as many Attention ranks as FFN ranks; its control and HCCL
groups remain connector-owned. CAM async maps role ranks directly into an
Attention-first world and distributes routed experts across FFN ranks.

These are current implementation facts, not approved long-term extension
contracts. Individual connectors remain sections of this document until they
have independent stable ownership.

## Current base surface

`AFDConnectorBase` defines the lifecycle and data-plane shape below. Its
`control_plane: AFDControlPlane | None` attribute is the explicit runtime
selector: synchronous connectors install a control-plane object during
construction, while CAM async leaves it as `None`.

| Surface | Caller and current responsibility |
| --- | --- |
| `parse_extra_config(raw)` | Connector class parses and validates its closed configuration schema without creating communication resources. |
| `init_afd_connector()` | Owning worker/runner creates backend groups, communicators, operator registrations, and topology-derived state after the device runtime is ready. |
| `is_initialized` | Reports whether backend communication resources are usable. |
| `close()` | Owning runtime releases connector-owned resources during shutdown; cleanup is expected to be safe after partial initialization. |
| `send_attn_output(hidden_states, context, **kwargs)` | Attention sends one layer/stage tensor and `AFDTransferContext`, plus model-owned optional routing logits or token-aligned input IDs. |
| `recv_ffn_output(ref_tensor, ubatch_idx=0, **kwargs)` | Attention receives the matching FFN result using the reference tensor and stage identity. |
| `recv_attn_output(ubatch_idx=0, **kwargs)` | FFN receives an `AFDA2FTransferPayload`. |
| `send_ffn_output(ffn_output, context, **kwargs)` | FFN returns a result using the `AFDTransferContext` from the matching receive. |

`AFDControlPlane` is a separate abstract surface reached through
`connector.control_plane`:

| Surface | Caller and current responsibility |
| --- | --- |
| `update_state_from_dp_metadata(payload)` | Applies local stage shape/graph/warmup state to the owning connector without sending it. |
| `send_dp_metadata_list(payload)` | Moves `AFDControlPayload` from Attention to FFN for control-plane-driven connectors. |
| `recv_dp_metadata_list()` | Blocks on and returns the next control payload that drives an FFN step. |

CAM async additionally exposes connector-driven work-item methods used by the
FFN daemon and a connector-side expert-selection path. Those methods are not
part of the current abstract base and remain **draft**. Issue
[#107](https://github.com/vllm-project/afd-plugin/issues/107) completed the
control-plane separation but did not establish a public work-item protocol.

### Routed-experts connectors

`AFDRoutedExpertsConnector` (in `base.py`) is an abstract subclass of
`AFDConnectorBase` for connectors whose FFN side receives rows already routed
to its local experts: routing (gate and top-k) runs on Attention, and the FFN
runs only its local experts. It extends the base rather than adding to it, so
connectors without routed experts implement none of it.
`DeepEPM2NAFDConnector` is the current implementation.

The connector and the FFN's experts meet in three `metadata.py` types (see
[Payload and metadata ownership](#payload-and-metadata-ownership)): the
connector passes each receive as `RoutedRows` to one layer's `LayerExperts`,
and the runner describes its experts in an `ExpertsSpec` that the connector
checks across ranks.

| Surface | Caller and current responsibility |
| --- | --- |
| `init_afd_connector(*, moe_layer_indices=None, experts_spec=None)` | Collective. Runners call it after weights load with their MoE layers and, on FFN, their `ExpertsSpec`; the handshake checks placement, wire format and kernels across ranks. The keywords are optional, so calls through the base contract stay valid. |
| `max_received_rows` | FFN, after `init_afd_connector`: the largest `(rows, top_k)` of any `RoutedRows`; the runner reserves workspaces for it before warm-up and graph capture. |
| `send_attn_output(hidden_states, context, topk_ids=, topk_weights=)` | Attention dispatches the routed rows; the top-k tensors come from the model's Attention-side router. |
| `recv_attn_output(ubatch_idx)` | FFN receives the rows routed to its local experts. An FFN rank may receive zero rows. |
| `run_experts(payload, experts)` | FFN: runs the layer's `LayerExperts` on the received rows on the caller's stream and returns what `send_ffn_output()` sends. |
| `synchronize_lanes()` | FFN runners join the connector's forked streams at the end of each step, before a CUDA-graph capture ends. |

The FFN worker selects `GPUFFNRoutedExpertsModelRunner` when the configured
connector class is an `AFDRoutedExpertsConnector`. That runner keeps vLLM's
model construction and weight loading, never runs vLLM's MoE layer forward
(router, all-to-all), and runs each layer's vLLM experts kernel
(`FFNRoutedExperts` in `model_executor/ffn/gpu/routed_experts.py`). It builds
the model inside `decomposed_routed_experts()`, so vLLM picks a modular
kernel for every layer from `--moe-backend`. The connector takes the receive
layout from the `ExpertsSpec` alignment: expert-major above 1, token-major
at 1.

## Payload and metadata ownership

The current plugin-owned objects are:

| Object | Current responsibility | Stability |
| --- | --- | --- |
| `AFDDPMetadata` | CPU token counts plus DP/SP-compatible sizing helpers. It adapts upstream-like metadata into a plugin-owned representation. | Wire representation is the candidate contract; helper surface is draft. |
| `AFDControlPayload` | Stage-to-DP-metadata mapping plus graph-capture, replay, warmup, and profile flags. | Candidate control envelope. |
| `AFDTransferMetadata` | Layer, stage, non-negative split lengths, and total-token validation; backend state is paired separately in `AFDTransferContext`. A split length may be `0`: with an expert-routed transport (DeepEP M2N) an FFN rank can receive no rows for a layer while still taking part in the collective. The list itself must not be empty. | **Draft** under [#88](https://github.com/vllm-project/afd-plugin/issues/88). |
| `AFDTransferContext` | Pairs common `metadata` with the backend `states` retained from receive through the matching send. | **Draft** under [#88](https://github.com/vllm-project/afd-plugin/issues/88) and [#105](https://github.com/vllm-project/afd-plugin/issues/105). |
| `AFDTransferState` | Empty base for backend-specific state such as CAMP2P handles or async CAM state. | **Draft** under [#88](https://github.com/vllm-project/afd-plugin/issues/88). |
| `AFDA2FTransferPayload` | Attention-to-FFN hidden states, common metadata, and optional router logits, token-aligned input IDs, or the routed top-k (`topk_ids` with `topk_weights`). A quantized transport also carries `activation_scale`, the E8M0 MX scale, `(tokens, ceil(hidden / 32))`, that describes `hidden_states` row for row. | **Draft** and scheduled for state splitting in [#105](https://github.com/vllm-project/afd-plugin/issues/105). |
| `AFDF2ATransferPayload` | Structured routed/shared FFN outputs where the backend needs both. | **Draft** with the transfer-state work. |
| `RoutedRows` | One receive, with vLLM's DeepEP V2 receive names: `[R, K]` local slot ids `topk_ids` (`-1` inactive; `K = top_k` for token rows, `1` for grouped rows), required `[R, K]` fp32 routing weights `topk_weights`, FP8 scales on the FP8 wire, and for token rows `psum_recv_per_rank` (device prefix sum whose last element bounds the live rows; `None` when every row is live). Grouped rows may give `expert_ends` and `expert_input_alignment` instead of slot ids; `route_ids()` derives the slot ids and `slot_counts()` the per-slot device counts (vLLM's `expert_num_tokens`). A view over the connector's receive state; the experts turn it into vLLM's prepare result (global ids, `ExpertTokensMetadata`). | **Draft**; used only by routed-experts connectors. |
| `LayerExperts` | One MoE layer's experts, `experts(rows, out)`: writes each row's routing-weighted sum over its local experts in BF16 on the caller's stream; graph capturable. | **Draft**; used only by routed-experts connectors. |
| `ExpertsSpec` | An FFN rank's experts, for the handshake: expert ids per layer, the wire format its kernels take, `fp8_use_ue8m0` (vLLM's FP8 scale rounding on the FFN), a kernel descriptor, `expert_alignment` (128 for aligned DeepGEMM groups, 1 for packed Humming groups or token-major), and `grouped_rows` (whether to use expert-major `do_expand=True` receive). | **Draft**; used only by routed-experts connectors. |
| `AFDForwardContextMetadata` | Stage/slice information and a live connector reference used by model execution. | **Draft**; model-facing ownership is unresolved. |

The control-plane codec serializes only plugin-owned primitive data: integer
stage keys, token-count lists, max counts, and graph-capture/replay/warmup/profile boolean
flags. It encodes JSON,
sends a size followed by a `uint8` tensor, and reconstructs
`AFDControlPayload`; it does not serialize a vLLM `DPMetadata` object. Tensor
data-path layout remains connector-specific.

`AFDTransferContext` is passed from receive through compute to the matching
send. The caller must not discard or substitute the matching
`AFDTransferContext.states` value while a backend operation still depends on
it. The concrete contents and ownership of
asynchronous handles are intentionally not declared stable until #88 and #105
are resolved.

Model-specific tensors remain explicit payload fields rather than transfer
state. P2P can send optional router logits and one-dimensional, token-aligned
`torch.int32` input IDs after hidden states. CAMP2P sends the same ids through
the A2E operator's ids channel, which the receiving FFN rank selects with
`recv_input_ids`; both roles derive that mode from the model's
`afd_requires_input_ids` declaration, because the operator only writes the ids
slot in the mode the sender chose. The same slot carries the one payload the
layer speaks: either token-aligned input IDs or the routed top-k, never both, and
the connector rejects a request for both. External routing keeps the expert IDs in
that ids slot and puts the gate weights in the paired scales slot; the receiving
rank selects it with `recv_routing`, derived from the model's
`afd_requires_attention_routing` declaration. FFN requests only the fields its
model declares, concatenates them with the same per-peer token order as hidden
states, and returns them in `AFDA2FTransferPayload`. A CUDA P2P FFN rank posts
the receives for all of its Attention peers, each peer's tensors in wire order,
as one NCCL group, and sends the output slices back as one NCCL group; each
Attention rank still sends and receives its own tensors one at a time. The input-ID path supports
DeepSeek V4's native hash router and has graph-stable receive buffers; it does
not make input IDs mandatory for other models or connectors.

## Lifecycle and sequencing

The current lifecycle is:

```text
constructed -> initialized -> control/state prepared -> data exchanges -> closed
                    |                    ^                    |
                    +--------------------+--------------------+
                               repeated steps
```

```mermaid
sequenceDiagram
    participant Attention
    participant ControlA as Attention control plane
    participant ConnectorA as Attention connector
    participant ControlF as FFN control plane
    participant ConnectorF as FFN connector
    participant FFN

    Attention->>ConnectorA: init_afd_connector()
    FFN->>ConnectorF: init_afd_connector()
    Note over ConnectorA,ConnectorF: Backend groups and communicators become ready
    loop Each layer and stage
        alt control_plane is not None
            Attention->>ControlA: update_state_from_dp_metadata(payload)
            Attention->>ControlA: send_dp_metadata_list(payload)
            ControlA->>ControlF: AFDControlPayload
            FFN->>ControlF: recv_dp_metadata_list()
            ControlF-->>FFN: AFDControlPayload
            FFN->>ControlF: update_state_from_dp_metadata(payload)
            ControlF->>ConnectorF: Update stage/graph state
            Attention->>ConnectorA: send_attn_output(...)
        else control_plane is None (CAM async)
            Attention->>ConnectorA: CAM dispatch payload and routing metadata
        end
        ConnectorA->>ConnectorF: Hidden states and transfer metadata
        ConnectorF->>FFN: AFDA2FTransferPayload or work item
        FFN->>ConnectorF: send_ffn_output(...)
        ConnectorF-->>ConnectorA: FFN result
        ConnectorA-->>Attention: recv_ffn_output(...)
    end
    Attention->>ConnectorA: close()
    FFN->>ConnectorF: close()
```

Construction is device-light; initialization owns backend discovery and
communication setup. Both role runtimes construct their connectors during
device initialization and defer the collective `init_afd_connector()` until
after their model weights are loaded (Attention at the end of
`load_model()`, FFN from `initialize_from_config()`), so Attention and FFN
weight loading overlap across roles before the cross-role rendezvous.
Synchronous connectors receive/apply control metadata before tensor transfer
so they can derive shapes and graph buffers. CAM async does not use that
control plane: dispatch payloads determine layer and token shape, and the FFN
loop blocks on connector work. Closing must happen after work stops and must
clear connector registries, pending queues, communicators, and process groups
owned by that connector.

The data-path sequence for synchronous connectors is Attention send, FFN
receive, FFN compute, FFN send, then Attention receive for each layer/stage.
CAM async may queue Attention-side payload state and completes it in FIFO order
for each stage; the concrete connector validates that required top-k/routing
metadata is present.

## Topology and resource ownership

| Connector | Connector-owned resources | Topology constraints and mapping |
| --- | --- | --- |
| CUDA P2P | AFD process group, PyNccl data communicators, separate NCCL metadata group, compiled custom-op communicator registry, and graph-oriented receive buffers/state. | Requires `A >= F`. One FFN rank is grouped with a consecutive block of Attention ranks in FFN-first ordering; the blocks differ in size by at most one, and hold `A/F` ranks each when `F` divides `A`. |
| CUDA DeepEP M2N | AFD process group, a CPU bootstrap group for the handshake, a CPU transport group when the physical rank order differs from the role order, the connector's NCCL control group, and per lane an afdEP-comm transport buffer with compiled dispatch/combine kernels per bucket (`afdep`), a vLLM `PyNcclCommunicator` over the role world (`nccl`), or a NIXL AFD `ElasticBuffer` (`nixl_afd`). | FFN-first role ordering, any `A/F`, `num_experts % F == 0`, FFN TP 1. With `afdep` and `nixl_afd`, every NVLink domain must hold the same number of ranks, and either the FFN ranks fill the first domains (afdEP-comm FFN prefix) or every domain holds the same number of FFN ranks (afdEP-comm per-domain mode); the transport sees the ranks domain by domain, FFN first in each. With `nccl`, any placement; the lanes see the role world and the FFN receives token-major rows. The startup handshake checks payload format, model shapes, lanes, network settings, the transport's GPU generation (SM90+ for `afdep` and `nixl_afd`, SM80+ for `nccl`), and the FFN expert deployment on every rank before buffers are allocated. Before any communicator exists, `nccl` also gathers every rank's PyNCCL availability and whether its allocator runs with `expandable_segments:True`; a rank that cannot run the transport then fails its peers instead of leaving them blocked. |
| Ascend CAMP2P | AFD process group, one HCCL communication group per ubatch, FFN HCCL state, Gloo metadata group, custom-op state and transfer handles. | FFN-first ordering and `A >= F`; group construction derives each FFN/Attention mapping. |
| Ascend CAM async | Attention-first HCCL group, plugin-owned routed-only CAM operator state, per-stage pending Attention payload queues, and connector work-item state. | Role ranks map into a combined Attention-first world; Compact metadata determines the actual layer and expert interval; counts.sum() gives this chunk’s routed token count. |
| Ascend Async Mega | One shared window and HCCL group per rank, Attention tickets and one fused FFN queue. | Attention-first ordering, static experts, sequential claims across microbatches. |

### Ascend 950 Async Mega shutdown

The Attention rank rejects a close with an outstanding receive. Once the
device is idle it publishes `drained/<world_rank>`. FFN keeps its daemon
active until every Attention rank has published. A failed wait is final,
including on a repeated stop request.

The FFN host then sets a stop word in the first non-Attention slot of its
local control region. Only the claim leader writes the terminal device
cursor, after a final sweep of every DP finds no work. An empty route
can still be pending when Attention finishes. The existing barrier lets all
cores retire the same unclaimed call and queued calls observe the terminal
cursor. After the worker joins, device drain and peer acknowledgement
precede window destruction. A timeout retains the resources. See the
[Mega guide](../../npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#architecture-and-protocol)
for the timeouts and rebuild requirement.

### Ascend 910C Async CAM sessions

`CAMAsyncAFDConnector` owns configuration, topology, the HCCL group, startup,
payload validation and final cleanup decisions. It selects one session at
construction: `PushCAMSession` or `PullCAMSession`, both in
`async_cam_runtime/async_cam_session.py`. Push keeps a FIFO per Attention
stage and separate FFN receive/send calls. Pull owns one in-flight window across
stages, native publish/combine, status/idle/source state and quiet/drain/stopped.
Mega's fused FFN operation owns its receive/compute/send transaction; the public
FFN receive/send methods reject Pull use.

Worker/feature admission follows
[validation ownership](plugin_boundary.md#adding-or-moving-a-check): the
factory validates explicitly supplied `AFDConfig`, connectors map role/world
ranks after admission, FULL Startup adds only the uint16 source-row bound on
top of negotiated envelopes, and payloads, FIFO order, and Pull status keep
their per-step changing-state checks.

The four public transfer methods still enter through the connector. The existing
`AFDAsyncTransferState` definition stays at its original import path;
`comm_args` and `comm_id` expose the selected session's live resources through read-only
properties for the current Mega compute path. `has_pending_attention` provides
the diagnostic pending-state read without exposing the queue.

Pull Session receives Startup, topology and required dimensions/capacity
explicitly, without retaining the connector. Sessions allocate their buffers
after Store negotiation and HCCL setup; initialization failures reach Startup
before the connector is marked ready. Push records routing after a successful
launch; Pull retains window ownership before launch. Combine failures retain
routing/window references. DBO defers the sticky status check to the Attention
step boundary. Graph capture, device completion and service threads remain with
the runner/worker.

`FFNExecutionSession` in `base.py` defines the lifecycle hooks and provides
local-stop/no-drain defaults in one concrete class. Push/Pull sessions inherit
those defaults and override their protocol-specific behavior. The base module
keeps torch and transfer metadata imports under type checking so session imports
remain safe before worker device bootstrap.

The common process-group helper creates a plugin-owned group while temporarily
switching PyTorch's default group so vLLM parallel-state helpers initialize
against it. It currently calls private PyTorch/vLLM symbols and is therefore an
upgrade-sensitive compatibility boundary, not a third-party process-group API.

The worker owns the connector object and calls `close()`. The connector owns
the groups/communicators it creates and the control-plane object it exposes;
the control plane does not have an independent lifetime. Model code may invoke
connector data-path methods through forward metadata but does not own those
resources.

CUDA FFN hidden-state receive buffers are retained only for graph-capture
shapes, keyed by stage, peer, and tensor shape. Eager prefill/mixed batches
allocate receive buffers per call rather than adding every token count to a
persistent cache. Graph-owned addresses remain valid until connector cleanup.
The input-ID cache still records shapes when graphs are enabled, including
eager fallback shapes; it does not yet share the hidden-state retention policy.
See [`test_p2p_connector.py`](../../../tests/unit/connectors/test_p2p_connector.py)
for capture-address reuse and eager-cache regression coverage.

## Failure behavior

- Invalid connector names, subclasses, role ranks, or topology fail before
  communication starts.
- Missing CUDA/Ascend/CAM operators fail at connector initialization with a
  backend-specific runtime error.
- Calls that require initialization, transfer state, routing metadata, or a
  matching tensor shape fail at the concrete connector boundary.
- Callers must branch on `connector.control_plane is None` before using the
  control-plane interface. GPU runners require a non-`None` control plane;
  CAM async instead exposes connector-driven work-item methods.
- FFN daemon loop failures are propagated by the owning runtime; connectors do
  not swallow compute or communication errors.
- Partial initialization must remain closeable. Connector changes must test
  cleanup and retry/reinitialization behavior appropriate to their backend.

## Candidate invariants

The following RFC candidates are non-normative while this document is draft:

- `XFER-INV-001`: control-plane wire data uses plugin-owned payloads rather
  than serialized vLLM-internal metadata objects.
- `XFER-INV-002`: a transfer is identified by layer, stage, and token layout;
  its receive-owned backend state remains associated with the matching send.
- `LIFE-INV-001`: connector initialization and cleanup own all connector-created
  communication resources and do not transfer that lifetime to model code.
- `CAP-INV-001`: runtimes choose control-driven or connector-driven FFN steps
  from the explicit optional `connector.control_plane` interface, not a
  concrete class-name check.

The current metadata/state/payload shape, `AFDControlPlane` surface, and
connector-driven work-item methods are explicitly excluded from stable
contracts.

## Upstream relationship and validation requirements

Changes must validate topology, process-group lifecycle, payload round trips,
and connector-specific cleanup using the unit paths above. A payload change
must update all producers, consumers, codec tests, model handoffs, and both role
runtimes. A process-group change requires review against the pinned PyTorch and
vLLM private symbols. Platform and multi-rank claims require the matching E2E
evidence.

## Limitations and open issues

Whether `AFDConnectorBase` or `AFDControlPlane` is public, how
connector-driven work-item methods should be represented, and how
metadata/state ownership is divided remain open. See
[#88](https://github.com/vllm-project/afd-plugin/issues/88) and
[#105](https://github.com/vllm-project/afd-plugin/issues/105).

Connector-driven work-item methods still live outside the abstract base. The
configuration allow-list is not derived from the factory registry, and
`AFDA2FTransferPayload` combines common data with backend state.
Connector-owned typed configuration implements the decision from
[#89](https://github.com/vllm-project/afd-plugin/issues/89), but it does not by
itself make factory registration a public extension contract.

Operational material: [NCCL P2P guide](../../gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md),
[DeepEP M2N guide](../../gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md),
[CAM P2P guide](../../npu/CAM_P2P_CONNECTOR_USER_GUIDE.md),
[CAM async guide](../../npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md),
[CAM async Mega (A5) guide](../../npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md), and
[connector overview](../../../afd_plugin/connectors/README.md).

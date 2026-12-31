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
  - "tests/npu/afd_async_roundtrip.py"
upstream_refs:
  - "GPU: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "NPU target: vLLM 0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
  - "vLLM vllm.forward_context.DPMetadata"
  - "vLLM vllm.distributed.parallel_state"
  - "PyTorch torch.distributed process-group APIs used by the pinned runtime"
verified_platform_refs:
  - "P2pNcclAFDConnector GPU unit and E2E paths"
  - "DeepEPM2NAFDConnector GPU unit, device, Qwen3 MoE, Qwen3.6 MoE and DeepSeek-V2-Lite E2E paths"
  - "CAMP2pAFDConnector and CAMAsyncAFDConnector Ascend unit and E2E paths"
related_issues:
  - "#88"
  - "#89"
  - "#105"
  - "#107"
  - "#129"
last_reviewed: 2026-11-09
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
| CUDA DeepEP M2N | [`gpu/deepep_m2n/`](../../../afd_plugin/connectors/gpu/deepep_m2n/), `AFDRoutedExpertsConnector` in [`base.py`](../../../afd_plugin/connectors/base.py) | [`test_deepep_m2n_connector.py`](../../../tests/unit/connectors/test_deepep_m2n_connector.py), [GPU device tests](../../../tests/gpu/README.md), [Qwen3 MoE E2E](../../../tests/e2e/models/qwen3_moe/test_qwen3_moe.py), [DeepSeek-V2-Lite E2E](../../../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) (`test_deepseek_v2_lite_deepep_m2n`) |
| Ascend CAMP2P | [`npu/camp2p/connector.py`](../../../afd_plugin/connectors/npu/camp2p/connector.py) | [`test_camp2p_connector.py`](../../../tests/unit/connectors/test_camp2p_connector.py), [`test_camp2p_token_ids.py`](../../../tests/unit/connectors/test_camp2p_token_ids.py), [`test_external_routing.py`](../../../tests/unit/connectors/test_external_routing.py), [DeepSeek-V2-Lite E2E](../../../tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py) |
| Ascend CAM async | [`npu/async_cam.py`](../../../afd_plugin/connectors/npu/async_cam.py), [`Push/Pull sessions`](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_session.py) | [Connector unit tests](../../../tests/unit/connectors/test_async_cam_connector.py), [CAM host contracts](../../../tests/unit/connectors/npu/test_async_cam.py), [fused routing device test](../../../tests/npu/test_async_cam_connector.py), [`test_async_cam_npu.py`](../../../tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py) |
| Ascend Mega (A5) | [`npu/async_mega/`](../../../afd_plugin/connectors/npu/async_mega/) | [`test_connector.py`](../../../tests/unit/connectors/npu/async_mega/test_connector.py), [`test_dispatch.py`](../../../tests/unit/connectors/npu/async_mega/test_dispatch.py), [`test_mega_remote.py`](../../../tests/unit/connectors/npu/async_mega/test_mega_remote.py), [`test_mega_topology.py`](../../../tests/unit/connectors/npu/test_mega_topology.py) |
| [CAM session recovery](#cam-session-recovery) | [Window inspection](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_window.py), [phase synchronization](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py) | [Window tests](../../../tests/unit/connectors/npu/async_cam_runtime/test_async_cam_window.py), [startup tests](../../../tests/unit/connectors/npu/test_async_cam_startup.py), [connector tests](../../../tests/unit/connectors/npu/test_async_cam.py) |
| Process-group construction | [`afd_process_group.py`](../../../afd_plugin/distributed/afd_process_group.py) | Connector initialization tests plus platform E2E paths |

## Factory and construction

`AFDConnectorFactory` stores lazy loaders, so importing the factory does not
import CUDA or Ascend implementations. Built-in names are registered at module
load time. `create_connector(rank, local_rank, vllm_config, afd_config=None)`
parses configuration when needed, resolves the runtime role rank from the
worker's DP rank and local PCP/TP coordinates, applies either the CAM V2
placement or an explicit compact CAM service offset when configured, and constructs the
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
| `DeepEPM2NAFDConnector` | `transport` (default `afdep`, see [`transport.py`](../../../afd_plugin/connectors/gpu/deepep_m2n/transport.py)), `payload_format`, `expert_backend`, `capacity_tokens_per_rank`, `num_lanes`, `bucket_granularity`, `cpu_sync_min_tokens`, `num_sms`, `num_qps`, `expert_num_sms`, `cpu_timeout_s`, `gpu_timeout_s`, and a nested `network` mapping (`gin`, `hybrid`, `rdma_traffic_class`). All are optional; see the [DeepEP M2N guide](../../gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#connector_extra_config) for defaults. |
| `CAMP2pAFDConnector` | `core_num`, optional `attn_core_num` / `ffn_core_num`, `compute_gate_on_attention`, `quant_mode`, and optional positive `hccl_buffer_size`. Core counts must be positive. Gate placement follows the common `afd.compute_gate_on_attention` field; the connector-local copy is kept for compatibility and does not select the mode. `true` requires DeepSeek-V4 at TP=1; DBO/ubatching also needs Attention DP > 1 with exactly two microbatches. `quant_mode` accepts `0` (BF16 activation) and `4` (E4M3 activation with its E8M0 MX scale); `4` additionally requires the common gate field to be `true`, equal Attention and FFN rank counts between 1 and 32 per side, at least three AIV cores, and an `a2e` operator whose schema takes `x_scale` and `quant_mode`. |
| `CAMAsyncAFDConnector` | `dynamicQuant`, `ffn_mega_moe`, `attn_ranks_per_dp`, and optional positive `hccl_buffer_size`. Native attention microbatching requires two stages except for the model-specific V4.1 admission and configured CAM V2 DA window forms (one through three stages). `num_ubatches` is logical; CAM V2 `window_count` is the physical buffer count (one shared or one per DA stage), and `max_inflight` cannot exceed it. |
| `CAMAsyncMegaAFDConnector` | Optional `attn_ranks_per_dp` (positive Attention TP rank count per DP replica). Experimental Ascend A5 eager connector; requires `async_dp=true`, `compute_gate_on_attention=true`, and `enable_fused_mc2=0`. |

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
| `DeepEPM2NAFDConnector` | CUDA | FFN ranks, then Attention ranks | `DeepEPM2NAFDControlPlane`; Attention rank 0 sends each step's payload to every FFN rank over the connector's own NCCL group | `connector.control_plane is not None`; the FFN worker selects `GPUFFNRoutedExpertsModelRunner` |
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
`AFDConnectorBase` for connectors whose FFN side receives routed
(token, local expert) rows: routing (gate and top-k) runs on Attention, and
the FFN runs only its local experts. It extends the base rather than adding
to it, so connectors without routed experts implement none of it.
`DeepEPM2NAFDConnector` is the current implementation.

| Surface | Caller and current responsibility |
| --- | --- |
| `init_afd_connector(*, moe_layer_indices=None, local_experts=None)` | Collective. Runners call it after weights load with the MoE layers they run and, on FFN, each layer's `FFNLocalExperts` as vLLM loaded them. The keywords are optional, so calls through the base contract stay valid. |
| `send_attn_output(hidden_states, context, topk_ids=, topk_weights=)` | Attention dispatches the routed rows; the top-k tensors come from the model's Attention-side router. |
| `recv_attn_output(ubatch_idx)` | FFN receives the rows routed to its local experts. An FFN rank may receive zero rows. |
| `run_experts(payload, weights)` | FFN runs its local experts (`LocalExpertWeights`) on the received rows; the result is what `send_ffn_output()` returns. |
| `synchronize_lanes()` | FFN runners join the connector's forked streams at the end of each step, before a CUDA-graph capture ends. |

The FFN worker selects `GPUFFNRoutedExpertsModelRunner` when the configured
connector class is an `AFDRoutedExpertsConnector`. That runner keeps vLLM's
model construction and expert-weight loading, never runs vLLM's MoE forward,
and pins the FFN MoE backend to one that keeps the `FusedMoE` weight layout.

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
| `LocalExpertWeights` | One FFN rank's experts in vLLM `FusedMoE` layout (`w13` gate-first, `w2`), BF16 or block-128 FP8 with both block scales. | **Draft**; used only by routed-experts connectors. |
| `FFNLocalExperts` | One MoE layer's global expert ids and their `LocalExpertWeights`, as vLLM loaded them. | **Draft**; used only by routed-experts connectors. |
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
| CUDA DeepEP M2N | AFD process group, a CPU bootstrap group for the handshake, a CPU transport group when the physical rank order differs from the role order, the connector's NCCL control group, afdEP-comm transport buffers (one per lane), and compiled dispatch/combine kernels per bucket. | FFN-first role ordering, any `A/F`, `num_experts % F == 0`, FFN TP 1. Every NVLink domain must hold the same number of ranks, and either the FFN ranks fill the first domains (afdEP-comm FFN prefix) or every domain holds the same number of FFN ranks (afdEP-comm per-domain mode); the transport sees the ranks domain by domain, FFN first in each. The startup handshake checks payload format, model shapes, lanes, network settings, SM90+, and the FFN expert deployment on every rank before buffers are allocated. |
| Ascend CAMP2P | AFD process group, one HCCL communication group per ubatch, FFN HCCL state, Gloo metadata group, custom-op state and transfer handles. | FFN-first ordering and `A >= F`; group construction derives each FFN/Attention mapping. |
| Ascend CAM async | Attention-first HCCL group, plugin-owned routed-only CAM operator state, per-stage pending Attention payload queues, and connector work-item state. | Role ranks map into a combined Attention-first world; Compact metadata determines the actual layer and expert interval; counts.sum() gives this chunk’s routed token count. |

`CAMAsyncAFDConnector` owns configuration, topology, the HCCL group, startup,
payload validation and final cleanup decisions. The compact backend selects
`PushCAMSession` or `PullCAMSession`, both in
`async_cam_runtime/async_cam_session.py`. Push keeps a FIFO per Attention
stage and separate FFN receive/send calls. Pull owns one in-flight window across
stages, native publish/combine, status/idle/source state and quiet/drain/stopped.
Mega's fused FFN operation owns its receive/compute/send transaction; the public
FFN receive/send methods reject Pull use.

On Ascend 950, the default [registered-buffer session](../npu/ascend950_afd_async_registered.md)
orders single-slot reuse on device streams across layers and forward steps.
The native operators write their status outputs into the owner's buffers.
Attention leaves these outputs on device for both model and standalone
calls. It drains the last return before destroying the registered windows.
The opt-in CAM V2 PA/DA sessions own their own window and completion rules.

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

## CAM session recovery

On A3, an explicit [recovery configuration](../../configuration.md#fixed-slot-recovery)
selects eager or graph AsyncPush, or TP1/TP2 eager MegaPull. The opt-in applies to
all ranks in the same compact CAM world. Registered-buffer and Persistent
sessions do not implement this switch. Independently numbered Attention services also
run a startup transfer on a cold start. A replacement defers its probe until
the receiver is running on every FFN rank.

### AsyncPush cancellation

Push recovery sessions select the
[native cancellation protocol](../npu/cam_async_routed_ops.md#push-receive-cancellation)
explicitly, so an ordinary one-element placeholder is never polled.

The [worker](execution_platforms.md#npu-worker-recovery) stops admission before
issuing a pinned host-to-device copy of one into the first 32-bit word of
`comm_args` on a dedicated stream. The session retains the source, stream
and destination through device synchronization. Every admitted native call
leaves its submission scope before the worker can complete preparation.
Eager FFN waits for receive completion in that scope and rejects cancelled results
before reading any metadata. Attention still records a refused dispatch in
its stage FIFO and consumes the matching combine with a zero result of the
expected shape. The worker discards this output.

Push recovery negotiates a common transport revision and one execution mode
per role. The existing plan checks Attention feature agreement and homogeneous
loaded FFN precision before CAM traffic. W4A8 and W8A8 use the same
transport and cancellation protocol. Both Push and Pull DSpark peers
agree on the draft count, block size, auxiliary target layers and global
expert range. The loaded FFN table covers that range before CAM traffic.
If either role uses graphs, both validate the vendor capability and
loaded executor plan and watch the new session for failure. Only graph survivors
release graphs while the old communicator and cancellation tensor are live.
With online preparation, the candidate acknowledgement covers communication
resources only. The local graph stays executable until cancellation and device
drain. Reset succeeds before the survivor publishes `quiescent`; a failed
reset signals the new Store and prevents retirement everywhere. Immediate-only
profiles retain the earlier release fence before `candidate`.

Every Attention rank in such a session sends a striped warmup. FULL FFN
consumes one chunk per TP domain, captures, then announces service after
enqueue. Eager FFN consumes this traffic in its ordinary receiver; neither
role waits on FFN capture phases in that case. Only graph Attention performs
native capture and verifies decode replay. The final all-FFN probe never
repeats warmup barriers. No additional Store phase or controller RPC is needed.

### MegaPull cancellation

The same dedicated copy writes one to the existing 64-bit STOP word at
index 104 of the Pull state. Idle FFN selection already reads STOP. On
Attention, lane zero checks STOP while waiting for combine flags. It
publishes status `-10` before the shared barrier. Only the fenced local
session treats this status as cancellation. In a TP2 domain the kernel
zeros a stopped Combine shard; a refused host pair returns the same shaped
zero without CAM work. Both continue through the original gather and sample
before the ordered fence. The first refused pair retains its routing tensors
through retirement. TP2 FFN stops new launches, lets an active source finish
and fences the device without stream abort. A surviving FFN does not consult
the old Store during normal recovery-enabled polling. The quiet/drain
handshake still applies to ordinary shutdown.

An eligible Pull candidate uses the same native initialization as a
replacement, including the device fence, status check and `pull-initialized`.
The [inbox layout](../../../csrc/npu/ascend_kernels/utils/op_kernel/afd_pull_layout.h)
admits only TP1 and TP2. The [cancelled shard](../../../csrc/npu/ascend_kernels/utils/op_kernel/afd_pull_protocol.h)
needed to finish a multi-rank gather is implemented only for TP2.
Recovery signatures distinguish inbox-aware peers before group creation.
The negotiated online capability selects the [FFN-local slots](../npu/async_ffn_runtime.md#opt-in-pull-execution-session)
on cold start and every rebuild. Native init resets local commit lines and
reports the stride in state word 10 before the existing initialization fence.
It owns a separate epoch, state tensor and STOP word. The old fused executor
is not rebound during preparation. After cancellation and device completion
the old Attention publication can be discarded. Before voting quiescent,
reject non-cancellation errors and any unresolved FFN source. Do not replay
an old transaction against a missing peer to clear source state.

### Rebuild and verification

The new Store and group use the change UUID; phase keys also include the
session nonce. All steps share the original deadline. The plan exchange
intersects online capabilities, checks transport revision (`candidate_v2`),
and requires survivors to agree on pause policy and previous epoch. Only
a deterministic FFN plan rejection before group creation allows a fresh
attempt. The Store owner waits for all ranks to acknowledge that rejection.

The connector requires both of these confirmations before destroying a group:

- `candidate`: every rank has initialized its new session. Each survivor
  verifies disjoint old and new [local HCCL windows](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_window.py)
  using the backend communicator names. Replacements validate just the new window.
- `quiescent`: after local engine preparation, submission drain and device
  synchronization, each survivor reports the same nonzero old epoch.
  A replacement reports `replacement` after the launcher confirms predecessor
  exit. Any subset, including a whole role, can be replaced. With no survivor,
  use cold startup. Missing or inconsistent records block retirement.

For online-capable groups, `candidate` precedes `quiescent`. A survivor's
`prepare_online_session` runs on a background stream without capturing
graphs, taking DBO hooks or issuing native TP collectives. Push initializes
the new cancel word from pinned host memory before fencing the stream.
Only the old session serves until cancellation. `activate_online_session`
checks the UUID and execution fence before voting quiescent. Immediate-only
profiles confirm quiescence before group creation and publish `candidate`
last. Replacements follow the negotiated order during normal initialization,
never owning two sessions.

After both confirmations, each survivor destroys its old group once and
releases that session only after successful destruction. Uncertain or late
operations retain outstanding resources; neither shutdown nor duplicate
commands retry an uncertain destruction. A replacement declaration does not
acknowledge the failed device. Neither Store votes nor local range checks
guarantee [remote mapping lifetime](../npu/cam_async_routed_ops.md#push-receive-cancellation).

Each FFN announces service on the new Store. Attention waits for all
receivers, dispatches to every FFN and checks the device event and finite
combine result. All ranks wait for every rank's `probe` key under the new
nonce. For graph recovery, FFN publishes only after all Attention probe keys
exist. `ready` is the default value, not another Store phase.

The startup object latches the first local failure and wakes local waiters before any
Store write. The shared error uses first-writer semantics; the per-rank
signal remains for older peers. Neither peer errors nor broken Store reads
are echoed back. Publication and cancellation failures are secondary errors.
Transfer errors, non-finite outputs and expired deadlines fail the probe.
The finite check runs only during recovery-enabled startup and verification.
Failure at verification leaves admission closed; it cannot restore a retired
group. Mapping lifetime after peer failure remains a transport and driver
dependency; the candidate phase covers participating ranks only.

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

## Registered MegaFFN source capacity and sequence lifetime

Dispatch deduplicates transport payloads per destination rank, but local expert
references still expand TopK. For source window W, local experts R and TopK K,
logical rows are at most W*min(K,R). With alignment B=32, S=W*min(K,R) and
m=min(R,S), the exact worst padded bound is
B*min(m*ceil(W/B), m+floor((S-m)/B)). Every positive expert costs one route for
its first block and B routes for each additional block; no expert receives more
than W rows because duplicate TopK expert IDs are rejected.

Choose the largest W<=capacity whose padded bound fits recv_q_alloc. Since
recv_q=capacity*K, this also bounds logical rows. Different A sources have
separate registered windows. The managed scheduler packs whole sources into
capacity-checked departures; aggregate traffic from all A need not fit one
compute departure. This reasoning depends on that whole-source split contract.

MegaFFN source microbatch IDs occupy 16 bits in the packed source identity.
The source must submit a matching CombineRecv before the next dispatch,
including at ID wrap. Stream dependencies order reuse after the return.
Native non-MegaFFN sequences remain 32-bit. CPU tests in
`tests/unit/connectors/npu/async_cam_runtime/test_afd_async_session.py` cover
padding boundaries, source geometry, pairing and wrap. Device completion
visibility and multi-host reuse require real E2E tests.

# Connector Package Layout

AFD connector implementations are grouped by backend:

- `gpu/`: GPU-only connector implementations.
    - `DeepEPM2NAFDConnector` is implemented by the
      `afd_plugin.connectors.gpu.deepep_m2n` package:
        - `connector.py`: the connector, its `connector_extra_config` schema,
          the startup handshake, the per-stage plan, and its control plane.
        - `transport.py`: the selectable `M2NTransport` interface and registry.
        - `afdep_comm.py`: the default `afdep` (afdEP-comm) transport backend.
        - `nccl.py`: the `nccl` (NCCL point-to-point only, SM80+) transport
          backend.
        - `nixl_afd.py`: the experimental `nixl_afd` (NIXL AFD) transport backend.
        - `layout.py`: rank ordering and expert ownership over the AFD world.
        - `network.py`: NVLink-domain discovery and the GIN/hybrid network
          plan.
        - `capture_edges.py`: CUDA-graph launch-completion capture edges used
          by `combine_sm_handoff`.

      The connector hands the received rows (`RoutedRows`) to the FFN's
      experts in `model_executor/ffn/gpu/routed_experts.py`, which run
      vLLM's experts kernels.
    - `async_nvshmem/`: NVSHMEM symmetric window, CUDA transport building
      blocks, and the staged `GpuAsyncAFDConnector` implementation
      (`connector.py`, backed by the opt-in `_C_gpu_async` extension under
      `csrc/gpu/`; not yet wired into `AFDConnectorFactory`).
- `npu/`: NPU-only connector implementations. `CAMP2pAFDConnector` is implemented
  by `afd_plugin.connectors.npu.camp2p`, `CAMAsyncAFDConnector` is implemented
  by `afd_plugin.connectors.npu.async_cam`, and `CAMAsyncMegaAFDConnector` (A5)
  is implemented by `afd_plugin.connectors.npu.async_mega`.

See [installation](../../docs/installation.md) for the pinned vLLM /
vLLM-Ascend stack and the
[runtime matrix](../../docs/support.md#tested-runtime-matrix)
for tested configurations and backend-specific validation limits.

On the [four-card 950DT runs](../../docs/support.md#ascend-950dt-results),
CAMP2P covered V2-Lite eager, decode graph and two-stage DBO plus a synchronous
V4-Flash graph smoke test. Mega covered V4-Flash TP1 eager with Attention DBO
off and on. These runs used PCP1. Layered Async CAM targets 910C, with
historical A3 results only. Configuration support for other layouts is
separate from device evidence.

Shared connector contracts, metadata containers, factory registration, and
backend-neutral helpers stay in `afd_plugin.connectors`:

- `base.py`: `AFDConnectorBase`, `AFDControlPlane`, and
  `AFDRoutedExpertsConnector`, the abstract subclass for connectors whose FFN
  receives rows already routed to its local experts.
- `metadata.py`: payloads, transfer metadata and context, the control-plane
  codec, and the routed-experts contract types `RoutedRows`, `LayerExperts`
  and `ExpertsSpec`.
- `factory.py`: connector registration and construction.

User guides:
[DeepEP M2N](../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md),
[CAM P2P](../../docs/npu/CAM_P2P_CONNECTOR_USER_GUIDE.md),
[CAM async](../../docs/npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md), and
[CAM async Mega (A5)](../../docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md). Contracts are
described in
[connector contracts](../../docs/design/module/connector_contracts.md).

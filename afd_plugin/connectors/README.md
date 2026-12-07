# Connector Package Layout

AFD connector implementations are grouped by backend:

- `gpu/`: GPU-only connector implementations.
    - `P2pNcclAFDConnector` is implemented by `afd_plugin.connectors.gpu.p2p`.
    - `GpuAsyncAFDConnector` is implemented by
      `afd_plugin.connectors.gpu.async_nvshmem.connector`: Attention-side routing and
      connector-driven local FFN work. See its
      [single-node and cross-node validation](../../docs/design/async_gpu_cross_node_research.md)
      for the validated H20/DeepSeek-V2-Lite-Chat scope.
    - `DeepEPM2NAFDConnector` is implemented by the
      `afd_plugin.connectors.gpu.deepep_m2n` package:
        - `connector.py`: the connector, its `connector_extra_config` schema,
          the startup handshake, the per-stage plan, and its control plane.
        - `transport.py`: the selectable `M2NTransport` interface and registry.
        - `afdep_comm.py`: the default `afdep` (afdEP-comm) transport backend.
        - `layout.py`: rank ordering and expert ownership over the AFD world.
        - `network.py`: NVLink-domain discovery and the GIN/hybrid network
          plan.
        - `experts.py`: FFN expert execution with the `deepgemm` or
          `fused_experts` backend.
        - `deepgemm.py`: the DeepGEMM grouped GEMMs, imported from the copy
          bundled in vLLM (`vllm.third_party.deep_gemm`).
        - `fp8_quant.py`: the fused SiLU, top-k weight and FP8 block-128
          requantization step between the two FP8 expert GEMMs.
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

Shared connector contracts, metadata containers, factory registration, and
backend-neutral helpers stay in `afd_plugin.connectors`:

- `base.py`: `AFDConnectorBase`, `AFDControlPlane`, and
  `AFDRoutedExpertsConnector`, the abstract subclass for connectors whose FFN
  receives routed (token, local expert) rows and runs only its local experts.
- `metadata.py`: payloads, transfer metadata and context, the control-plane
  codec, and the routed-experts weight types `LocalExpertWeights` and
  `FFNLocalExperts`.
- `factory.py`: connector registration and construction.

User guides:
[NCCL P2P](../../docs/gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md),
[DeepEP M2N](../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md),
[CAM P2P](../../docs/npu/CAM_P2P_CONNECTOR_USER_GUIDE.md),
[CAM async](../../docs/npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md), and
[CAM async Mega (A5)](../../docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md). Contracts are
described in
[connector contracts](../../docs/design/module/connector_contracts.md).

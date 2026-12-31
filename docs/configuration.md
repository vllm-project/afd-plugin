# AFD configuration

Pass settings through vLLM `--additional-config` under the `afd` key. Omit
`afd` to disable the plugin. When `--worker-cls` is omitted, AFD selects the
Attention or FFN worker for CUDA or standard Ascend NPU. Explicit worker paths
are accepted for compatibility, but are not stable launch interfaces.

Both roles require `VLLM_USE_V2_MODEL_RUNNER=1`. Attention uses native
ModelRunnerV2; FFN is connector-driven. Send requests only to the Attention API.

## Common fields

```json
{
  "afd": {
    "role": "attention",
    "connector": "P2pNcclAFDConnector",
    "async_dp": false,
    "host": "127.0.0.1",
    "port": 1239,
    "afd_process_group_timeout_s": 120,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 1,
    "compute_gate_on_attention": false,
    "connector_extra_config": {}
  }
}
```

| Field | Default | Meaning and constraint |
| --- | --- | --- |
| `role` | `attention` | `attention` or `ffn`. |
| `connector` | `P2pNcclAFDConnector` | One of the five connectors linked below. |
| `ffn_compute_backend` | `native` | `native` includes compact AsyncPush and MegaPull. `mega_ffn` selects the separate [registered CAM service](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#cam-version-and-split-pada-persistent-service). |
| `mega_ffn_execution_mode` | `persistent` | The only accepted MegaFFN execution mode. |
| `async_dp` | `false` | Must be `true` for CAM async and CAM async Mega, and `false` for synchronous connectors. |
| `host` | `127.0.0.1` | Shared, reachable rendezvous host; placement depends on the connector. |
| `port` | `1239` | Rendezvous port in `1..65535`, separate from the HTTP service ports. |
| `afd_process_group_timeout_s` | `120` | Positive rendezvous timeout in seconds; also bounds the NPU native DBO startup barrier, not device-kernel execution. |
| `num_attention_ranks` | `1` | Positive total Attention worker count, including DP/TP ranks. |
| `num_ffn_ranks` | `1` | Positive total FFN worker count, including DP/TP ranks. |
| `dp_rank_offset` | omitted | Async CAM Attention only. Nonnegative integer, measured in DP replicas. |
| `ep_rank_offset` | omitted | Async CAM FFN only. Nonnegative integer, measured in EP shards. |
| `compute_gate_on_attention` | `false` | Gate placement; allowed values depend on the connector and model. |
| `connector_extra_config` | `{}` | Connector-specific mapping; unknown keys fail in the selected connector parser. |

The example describes Attention in a 2A1F deployment. Set `role` to `ffn` on
FFN; all ranks must agree on rendezvous and topology. Role rank is derived at
runtime and is not a configuration field. Increase the rendezvous timeout when
model loading or rank placement delays group initialization.

Independent numbering is specific to DeepSeek-V4 on A3 with compact Async
CAM and the native FFN compute backend. Registered buffers, CAM V2 PA/DA
placement and Persistent MegaFFN retain their own global numbering.
For independent Async CAM services, an explicit offset (including zero) selects
native DP ranks starting at zero and requires resolved local DP size to equal
DP size. The launcher partitions each global role across services exactly
once. The routed expert count must divide by `num_ffn_ranks`; workers reject
indivisible counts at admission. For PCP=1, Attention uses
`(dp_rank_offset + dp_rank) * tp_size + tp_rank` and FFN uses
`ep_rank_offset + native_ep_rank`. Each service checks that its whole interval
fits. On compact CAM, omitting offsets uses native global DP numbering and requires the role
count to equal DP × TP. See the
[four-service example](../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md#independently-numbered-services).

## Compatibility aliases

`afd_connector`, `afd_role`, `afd_host`, `afd_port`, and `async` map to
`connector`, `role`, `host`, `port`, and `async_dp`. Supplying an alias and its
canonical key together is rejected. Unknown top-level AFD keys are rejected;
put connector-specific settings under `connector_extra_config`.

## Connector-specific settings

Each guide owns its extra fields, topology rules and launch examples:

- [NCCL P2P](gpu/NCCL_P2P_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  extra config must be empty.
- [DeepEP M2N](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#configuration): synchronous CUDA;
  Attention-side routing and FFN TP1.
- [CAMP2P](npu/CAM_P2P_CONNECTOR_USER_GUIDE.md#afd-configuration): synchronous NPU;
  `compute_gate_on_attention` may be `false`, or `true` for DeepSeek-V4 at TP=1
  (omit the legacy connector-local `compute_gate_on_attention` key).
- [CAM async](npu/CAM_ASYNC_CONNECTOR_USER_GUIDE.md#afd-configuration): NPU;
  requires `async_dp=true`, `compute_gate_on_attention=true`, and `dynamicQuant=1`.
  Ascend 950 CAM V2 selects the [AIV count](../csrc/npu/README.md#cam-v2-vector-core-selection)
  automatically from the device and rank layout.
- [CAM async Mega (A5)](npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#configuration-contract): experimental
  Ascend A5; requires `async_dp=true`, `compute_gate_on_attention=true`, and
  `enable_fused_mc2=0` with optional `attn_ranks_per_dp`.

See [supported configurations](support.md) before combining graph, DBO,
parallelism, or quantization settings.

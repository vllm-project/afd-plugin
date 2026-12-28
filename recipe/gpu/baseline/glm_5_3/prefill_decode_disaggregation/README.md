# GLM-5.3 FP8 native prefill/decode on several pods

Native vLLM prefill/decode disaggregation (no AFD) for `zai-org/GLM-5.3`
(block-128 FP8, 756 GB), one role per pod over NIXL. Control for the
[AFD decode recipes](../../../DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md),
which share its prefill. Launcher, `ROLE`s, ports and run settings:
[Multi-pod prefill/decode](../../../common/README.md#multi-pod-prefilldecode).

| Recipe | Deployment |
| --- | --- |
| `multipod_pd_fp8.sh` | Prefill and decode instances, each one DP engine over several pods |
| `multipod_pd_mtp_fp8.sh` | The same with [MTP](#mtp) |

Use the same [vLLM version](../../../../../docs/installation.md#gpu-installation)
as the AFD deployment for the native control.

## Topology

An instance is DP8 over `PODS_PER_INSTANCE` (2) pods of `GPUS_PER_POD` (4)
GPUs, ≈111 GB of weights per rank. Run as many prefill and decode instances as
needed, each with its own `LEADER_HOST`; the proxy takes every leader. For
other pod shapes set both variables, for example `GPUS_PER_POD=8
PODS_PER_INSTANCE=1` for pods of 8 GPUs.

Every rank holds ≈20 GB of replicated weights, its share of 724 GB of routed
experts, and KV for one `MAX_MODEL_LEN` sequence (≈61 KB/token, FP8 cache:
≈16 GB at the default), so choose the DP size for the GPU's memory.

## Settings

| Setting | Prefill | Decode |
| --- | --- | --- |
| Mode | eager | `FULL_DECODE_ONLY`, `CUDAGRAPH_CAPTURE_SIZES` (`1,2,4,8,16`) |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_PREFILL` (8) | `MAX_NUM_SEQS_DECODE` (16) |
| `--max-num-batched-tokens` per DP rank | `MAX_NUM_BATCHED_TOKENS_PREFILL` (8192) | `MAX_NUM_BATCHED_TOKENS_DECODE` (1024) |
| `--gpu-memory-utilization` | `GPU_MEMORY_UTILIZATION_PREFILL` (0.90) | `GPU_MEMORY_UTILIZATION_DECODE` (0.9) |

Both: `--kv-cache-dtype fp8`, `--enable-ep-weight-filter`,
`--enable-prefix-caching`, `--max-model-len` `MAX_MODEL_LEN` (262144), served
name `SERVED_MODEL_NAME` (`glm-5.3`). vLLM picks the experts kernel; pass
`--moe-backend` in `VLLM_ARGS` to override it.

```bash
R=recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_fp8.sh
# each pod of each instance (POD_INDEX 0, 1); decode: the same with ROLE=decode
MODEL_PATH=/models/GLM-5.3 ROLE=prefill POD_INDEX=0 LEADER_HOST=<pod 0> NIXL_HOST=<this pod> bash "$R"
ROLE=proxy PREFILL_HOSTS="<prefill leaders>" DECODE_HOSTS="<decode leaders>" bash "$R"
```

## MTP

GLM-5.3's MTP layer is the draft (`{"method":"mtp"}`); `multipod_pd_mtp_fp8.sh`
turns it on, as does `NUM_SPECULATIVE_TOKENS` > 0 in `multipod_pd_fp8.sh`.

| Setting | Prefill | Decode |
| --- | --- | --- |
| `num_speculative_tokens` | `NUM_SPECULATIVE_TOKENS_PREFILL` (1) | `NUM_SPECULATIVE_TOKENS` (3) |
| `CUDAGRAPH_CAPTURE_SIZES` | eager | `4,8,16,32,64` (1–16 requests) |

- NIXL requires the same draft model on prefill and decode; only the depth may
  differ. The prefill fills the MTP layer's KV.
- Capture sizes count tokens: request sizes × (1 + `NUM_SPECULATIVE_TOKENS`).

## Check

```bash
curl -s http://<proxy>:18305/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0}'
```

Expect Paris, and `vllm:request_success_total` growing on a prefill and a
decode leader's `/metrics`. Agentic traces:
[AgentX](../../../../../tools/benchmarks/agentx/README.md).

## Limitations

- Load-balancing proxy, no prefix-affinity routing; no host KV tier.
- NIXL over NVLink or RDMA only (≈13 GB KV per 219K-token request).

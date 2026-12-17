# GLM-5.3 FP8 native prefill/decode on several pods

Native vLLM prefill/decode disaggregation (no AFD) for `zai-org/GLM-5.3`
(block-128 FP8, 756 GB), one role per pod over NIXL. Control for the
[AFD decode recipes](../../../DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md),
which share its prefill. Launcher, `ROLE`s, ports and run settings:
[Multi-pod prefill/decode](../../../common/README.md#multi-pod-prefilldecode).

| Recipe | Deployment |
| --- | --- |
| `multipod_pd_fp8.sh` | Prefill and decode instances, each one DP engine over several pods (`HW`) |
| `multipod_pd_mtp_fp8.sh` | The same with [MTP](#mtp) |
| `1p1d_dp4tp1.sh` | 1 prefill + 1 decode instance, one DP4 engine per 4-GPU pod |
| `2p2d_dp4tp1.sh` | 2 prefill + 2 decode instances, as `1p1d_dp4tp1.sh` |

Runtime `vllm==0.34.0`. Not validated (no E2E case); GLM-5.3 is not in
[supported configurations](../../../../../docs/support.md).

## `multipod_pd_fp8.sh`

| `HW` | GPUs/pod | Pods/instance | DP/instance | Weights/rank (≈) |
| --- | ---: | ---: | ---: | ---: |
| `gb200` (default) | 4 | 2 | 8 | 111 GB |
| `h100` | 8 | 4 | 32 | 43 GB |

Every rank holds ≈20 GB of replicated weights, its share of 724 GB of routed
experts, and KV for one `MAX_MODEL_LEN` sequence (≈61 KB/token, FP8 cache).

| Setting | Prefill | Decode |
| --- | --- | --- |
| Mode | eager | `FULL_DECODE_ONLY`, `CUDAGRAPH_CAPTURE_SIZES` (`1,2,4,8`) |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_PREFILL` (8) | `MAX_NUM_SEQS_DECODE` (16) |
| `--max-num-batched-tokens` | `MAX_NUM_BATCHED_TOKENS` (16384) | default |
| `--gpu-memory-utilization` | `GPU_MEMORY_UTILIZATION_PREFILL` (0.90) | `GPU_MEMORY_UTILIZATION_DECODE` (0.9) |

Both: `--kv-cache-dtype fp8`, `--enable-ep-weight-filter`, `--moe-backend`
`MOE_BACKEND` (`deep_gemm`), `--enable-prefix-caching`, `--max-model-len`
`MAX_MODEL_LEN` (262144), served name `SERVED_MODEL_NAME` (`glm-5.3`).

```bash
R=recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_fp8.sh
# each pod of each instance (gb200: POD_INDEX 0, 1); decode: the same with ROLE=decode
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

## `1p1d_dp4tp1.sh` and `2p2d_dp4tp1.sh`

One DP4 × TP1 engine per 4-GPU pod (`PODS_PER_INSTANCE=1`, no `LEADER_HOST`)
holds the whole checkpoint: GPUs of ≈190 GB or more. The proxy requires
exactly `PREFILL_INSTANCES` / `DECODE_INSTANCES` leaders (1/1 or 2/2).

| Setting | Prefill | Decode |
| --- | --- | --- |
| Mode | eager | one `FULL_DECODE_ONLY` graph of 8 requests; larger batches run eager |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_PREFILL` (64) | `MAX_NUM_SEQS_DECODE` (32) |
| `--max-num-batched-tokens` | `MAX_NUM_BATCHED_TOKENS` (32768) | default |
| `--gpu-memory-utilization` | `GPU_MEMORY_UTILIZATION_PREFILL` (0.88) | `GPU_MEMORY_UTILIZATION_DECODE` (0.9) |

Both: `--enable-ep-weight-filter`, `--moe-backend` `MOE_BACKEND` (`deep_gemm`),
`--max-model-len` `MAX_MODEL_LEN` (1048576), prefix caching unless
`ENABLE_PREFIX_CACHING=0`, default KV dtype. `ENABLE_MTP=1`: MTP 1/3 as
[above](#mtp); the decode graph becomes 32 tokens.

```bash
R=recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/2p2d_dp4tp1.sh
MODEL_PATH=/models/GLM-5.3 ROLE=prefill NIXL_HOST=<this pod> bash "$R"   # each prefill pod
MODEL_PATH=/models/GLM-5.3 ROLE=decode NIXL_HOST=<this pod> bash "$R"    # each decode pod
ROLE=proxy PREFILL_HOSTS="<prefill 0> <prefill 1>" DECODE_HOSTS="<decode 0> <decode 1>" bash "$R"
```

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
- MTP not validated here (only colocated, on H200).

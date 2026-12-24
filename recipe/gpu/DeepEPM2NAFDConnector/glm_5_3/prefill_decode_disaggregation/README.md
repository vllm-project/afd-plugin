# GLM-5.3 FP8 prefill/decode with an AFD decode on several pods

`zai-org/GLM-5.3` (block-128 FP8) with the native prefill of
[`multipod_pd_fp8.sh`](../../../baseline/glm_5_3/prefill_decode_disaggregation/README.md)
and an AFD decode on `DeepEPM2NAFDConnector`: Attention is the NIXL KV
consumer, the FFN runs on the
[standalone FFN service](../../../../../docs/gpu/STANDALONE_FFN_SERVICE.md)
with the experts kernel vLLM picks for the GPU. One role per pod (`ROLE=prefill|afd|proxy`);
launcher and run settings:
[Multi-pod prefill/decode](../../../common/README.md#multi-pod-prefilldecode).

| Recipe | Deployment |
| --- | --- |
| `multipod_pd_afd_fp8.sh` | 1 prefill instance + AFD decode |
| `multipod_pd_afd_mtp_fp8.sh` | The same with [MTP](#mtp) |
| `multipod_2p_afd_mtp_fp8.sh` | [2 prefill instances](#two-prefill-instances) + 8-GPU AFD decode, MTP |

Runtime `vllm==0.34.0`, afdEP-comm (`afdep` extra; NCCL setup in the
[connector recipes README](../../README.md)). Not validated; the Attention
role stops at startup where the plugin does not admit GLM-5.3 on this connector.

## Topology and decode settings

| `HW` | Prefill instance | AFD `LAYOUT` | Attention / FFN ranks | Experts/FFN rank (≈) |
| --- | --- | --- | ---: | ---: |
| `gb200` (default) | DP8, 2 × 4 GPUs | `0A4F,0A4F,4A0F,4A0F` | 8 / 8 | 91 GB |
| `h100` | DP32, 4 × 8 GPUs | `0A8F,0A8F,8A0F,8A0F` | 16 / 16 | 45 GB |

FFN pods first, equal GPUs per pod
([supported layouts](../../../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#supported-layouts)).
Attention holds no routed experts (`--enable-ep-weight-filter`).

| Setting | Attention | FFN |
| --- | --- | --- |
| Mode | `MODE` (`graph`): `FULL_DECODE_ONLY`, `CUDAGRAPH_CAPTURE_SIZES` (`1,2,4,8,16,24,32`) | follows Attention |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_ATTN` (32) | none |
| `--max-num-batched-tokens` | 4096 | none |
| `--moe-backend` | none | vLLM's `auto`; override in `FFN_ARGS` |

Both: `--kv-cache-dtype fp8`, `--max-model-len` `MAX_MODEL_LEN` (262144),
`--gpu-memory-utilization` `GPU_MEMORY_UTILIZATION_DECODE` (0.9). `DBO=1`:
two micro-batches on decode steps only (prefill threshold > 4096).

## MTP

`multipod_pd_afd_mtp_fp8.sh` (or `NUM_SPECULATIVE_TOKENS` > 0) adds GLM-5.3's
MTP draft; the prefill is the one of the native
[MTP recipe](../../../baseline/glm_5_3/prefill_decode_disaggregation/README.md#mtp)
(same draft-model and capture-size rules).

| Setting | Prefill | Attention | FFN |
| --- | --- | --- | --- |
| `num_speculative_tokens` | `NUM_SPECULATIVE_TOKENS_PREFILL` (1) | `NUM_SPECULATIVE_TOKENS` (3) | none (refused) |
| `CUDAGRAPH_CAPTURE_SIZES` | eager | `4,8,16,32,64,96,128,192,256` (1–64 requests) | follows Attention |
| `--max-num-seqs` per DP rank | 8 | `MAX_NUM_SEQS_ATTN` (64) | none |

The draft and its experts run on Attention. The FFN captures up to 256 tokens
per Attention rank: check its free memory at startup. `DBO=1` works with MTP.

## Two prefill instances

`multipod_2p_afd_mtp_fp8.sh`: `PREFILL_INSTANCES` (2) MTP prefill instances,
each with its own `LEADER_HOST`; the proxy requires all leaders in
`PREFILL_HOSTS`.

| `HW` | Prefill instances | AFD `LAYOUT` | GPUs |
| --- | --- | --- | ---: |
| `gb200` (default) | 2 × DP8, 2 × 4 GPUs | `0A4F,4A0F` | 24 |
| `h100` | 2 × DP32, 4 × 8 GPUs | `0A8F,8A0F` | 80 |

Keep all pods in one NVLink domain where available, so NIXL moves KV over
NVLink.

## Running

Prefill pods run as in the native recipe. AFD pods take `POD_INDEX`, the pod
with FFN rank 0 (`FFN_HEAD_HOST`, also the AFD rendezvous) and the first
Attention pod (`ATTN_HEAD_HOST`):

```bash
R=recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_fp8.sh
for k in 0 1 2 3; do   # one pod each (gb200)
  MODEL_PATH=/models/GLM-5.3 ROLE=afd POD_INDEX=$k FFN_HEAD_HOST=<pod 0> \
      ATTN_HEAD_HOST=<pod 2> NIXL_HOST=<this pod> bash "$R"
done
ROLE=proxy PREFILL_HOSTS="<prefill leaders>" DECODE_HOSTS="<AFD pod 2>" bash "$R"
```

Stop: `POST /stop` to every FFN rank from its pod, then stop Attention.

## Limitations

- As the native recipe: no prefix-affinity routing, no host KV tier, NIXL
  over NVLink or RDMA only.
- MTP only, on Attention; not validated here (only colocated, on H200).
- Attention TP1 only.

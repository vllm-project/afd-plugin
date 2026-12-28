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

Use the [pinned GPU runtime](../../../../../docs/installation.md#gpu-installation)
on every pod. For afdEP-comm and NCCL setup, follow the
[connector prerequisites](../../README.md#prerequisites).

## Topology

Defaults for pods of 4 GPUs:

| Recipe | Prefill | AFD `LAYOUT` | Attention / FFN ranks | Experts/FFN rank (≈) | GPUs |
| --- | --- | --- | ---: | ---: | ---: |
| `multipod_pd_afd_fp8.sh`, `multipod_pd_afd_mtp_fp8.sh` | 1 × DP8, 2 pods | `0A4F,0A4F,4A0F,4A0F` | 8 / 8 | 91 GB | 24 |
| `multipod_2p_afd_mtp_fp8.sh` | 2 × DP8, 2 pods each | `0A4F,4A0F` | 4 / 4 | 181 GB | 24 |

An FFN rank needs GPU memory for its experts plus graphs and buffers, so four
FFN ranks fit only on GPUs with clearly more than 181 GB; with less, use more
FFN ranks. A prefill rank holds ≈111 GB of weights plus KV
([sizing](../../../baseline/glm_5_3/prefill_decode_disaggregation/README.md#topology)).
For other pod shapes set `LAYOUT`, `GPUS_PER_POD` and `PODS_PER_INSTANCE`, for
example `LAYOUT=0A8F,8A0F GPUS_PER_POD=8 PODS_PER_INSTANCE=1` for pods of 8
GPUs. FFN pods come first, with equal GPUs per pod
([supported layouts](../../../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#supported-layouts)).

To compare with the native recipes at the same GPU count, use the same prefill
on both sides, and MTP on both or neither:

| GPUs | Native | AFD |
| ---: | --- | --- |
| 16 | 1 prefill + 1 decode instance | 1 prefill instance + `LAYOUT=0A4F,4A0F` |
| 24 | 1 prefill + 2 decode instances | 1 prefill instance + `LAYOUT=0A4F,0A4F,4A0F,4A0F` |
| 24 | 2 prefill + 1 decode instance | `multipod_2p_afd_mtp_fp8.sh` |

## Decode settings

The prefill's settings are those of the
[native recipe](../../../baseline/glm_5_3/prefill_decode_disaggregation/README.md#settings).

| Setting | Attention | FFN |
| --- | --- | --- |
| Mode | `MODE` (`graph`): `FULL_DECODE_ONLY`, `CUDAGRAPH_CAPTURE_SIZES` (`1,2,4,8,16,24,32`) | follows Attention |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_ATTN` (32) | none |
| `--max-num-batched-tokens` per DP rank | `MAX_NUM_BATCHED_TOKENS_DECODE` (1024) | none |
| `--moe-backend` | none | vLLM's `auto`; override in `FFN_ARGS` |

Both: `--kv-cache-dtype fp8`, `--max-model-len` `MAX_MODEL_LEN` (262144),
`--gpu-memory-utilization` `GPU_MEMORY_UTILIZATION_DECODE` (0.9).

`DBO=1` splits decode steps into two micro-batches. It sets the prefill
threshold to `MAX_NUM_BATCHED_TOKENS_DECODE` + 1, so no prefill step is split.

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
per Attention rank: check its free memory at startup. A denser
`CUDAGRAPH_CAPTURE_SIZES` pads fewer tokens per step and takes more memory on
both roles. `DBO=1` works with MTP.

## Two prefill instances

`multipod_2p_afd_mtp_fp8.sh`: `PREFILL_INSTANCES` (2) MTP prefill instances,
each with its own `LEADER_HOST`; the proxy requires all leaders in
`PREFILL_HOSTS`. AFD pod 0 is the FFN (`FFN_HEAD_HOST`) and pod 1 Attention
(`ATTN_HEAD_HOST`, and the proxy's `DECODE_HOSTS`).

Keep all pods in one NVLink domain where available, so NIXL moves KV over
NVLink.

## Running

Prefill pods run as in the native recipe. AFD pods take `POD_INDEX`, the pod
with FFN rank 0 (`FFN_HEAD_HOST`, also the AFD rendezvous) and the first
Attention pod (`ATTN_HEAD_HOST`):

```bash
R=recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_fp8.sh
for k in 0 1 2 3; do   # one pod each
  MODEL_PATH=/models/GLM-5.3 ROLE=afd POD_INDEX=$k FFN_HEAD_HOST=<pod 0> \
      ATTN_HEAD_HOST=<pod 2> NIXL_HOST=<this pod> bash "$R"
done
ROLE=proxy PREFILL_HOSTS="<prefill leaders>" DECODE_HOSTS="<AFD pod 2>" bash "$R"
```

Stop: `POST /stop` to every FFN rank from its pod, then stop Attention.

## Limitations

- As the native recipe: no prefix-affinity routing, no host KV tier, NIXL
  over NVLink or RDMA only.
- Speculative decoding: MTP only, on Attention.
- Attention TP1 only.

# DeepSeek-V4.1-Flash with DeepEPM2NAFDConnector

DeepSeek-V4.1-Flash recipes, text only. The scripts, layouts, settings,
multi-pod runs and the decode-only benchmark are described once in the
[connector recipes README](../README.md); this page lists what is specific to
the model.

```text
prefill_decode_colocation/
├── 2a4f_eager_dp2tp1.sh          # eager, FFN DP4/TP1, Attention DP2/TP1
├── 2a4f_graph_dp2tp1.sh          # graph, FFN DP4/TP1, Attention DP2/TP1
└── 2a4f_graph_dspark_dp2tp1.sh   # graph + DSpark speculative decoding
prefill_decode_disaggregation/
└── multipod_8p2a4f_graph.sh      # native prefill on 8 GPUs + the 2A4F graph decode
```

The defaults and notes below are for the colocation recipes; see
[Prefill/decode disaggregation](#prefilldecode-disaggregation) for what the
8P2A4F recipe changes.

## Defaults

| Setting | Value |
| --- | --- |
| `LAYOUT` | `2A4F`: FFN DP4 on GPUs 0-3, Attention DP2 on GPUs 4,5 |
| `--max-num-seqs` | 64 per Attention DP rank |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 4096 |
| `CUDAGRAPH_CAPTURE_SIZES` | 8,16,32,64; DSpark: 48,96,192,384 (8 to 64 requests of 6 tokens) |
| Model flags (`SERVE_ARGS`) | `--tokenizer-mode deepseek_v41 --language-model-only --no-swa-bounded-replay --no-enable-prefix-caching` |
| FFN `--moe-backend` (`FFN_ARGS`) | `marlin` |
| Payload | BF16 (no `connector_extra_config`) |

The DeepEP M2N E2E cases
(`afd-dsv41-flash-deepep-m2n-faas-{eager,graph}-2a4f` in
[`tests/e2e`](../../../../tests/e2e/README.md#dsv41-flash-cuda-qualification))
run the same deployment with a smaller budget (8 sequences, 1024 batched
tokens and one 8-token graph) and on the experts kernel vLLM's `auto` picks.

## Notes

- Attention runs vLLM's own V4.1 model: attention, Engram, the router and
  the shared experts. The FFN runs only the routed experts.
- The routed experts are MXFP4, about 269 GiB in total. With four FFN ranks
  each holds about 67 GiB, so 6 GPUs of 80 GB (H100) fit `2A4F`. The FFN count
  must divide the 384 experts.
- Attention keeps the Engram tables (about 190 GiB) in host memory, shared by
  its DP ranks through `/dev/shm`: plan a memory-backed `/dev/shm` of at least
  200 GiB and a pod memory limit above it.
- Attention runs text only (`--language-model-only`), without SWA bounded
  replay; the AFD V4.1 Attention model rejects the rest.
- The FFN runs the experts and their SwiGLU clamp on vLLM's Marlin kernel.
  `FFN_ARGS="--moe-backend auto"` leaves the choice to vLLM: Humming on Hopper,
  which needs humming-kernels.
- Use the DeepGEMM bundled in the vLLM wheel. An installed external
  `deep_gemm` takes precedence, and older builds fail V4.1's indexer during
  CUDA graph profiling.

## DSpark speculative decoding

`2a4f_graph_dspark_dp2tp1.sh` adds `--speculative-config '{"method":"dspark"}'`
on Attention: vLLM's drafter is the checkpoint's `mtp.*` stages (3 stages of
128 routed experts, 5 draft tokens per step). Each Attention rank holds the
whole drafter, about 8 GiB, and drafts on its own; its MXFP4 experts run on
Marlin (`--moe-backend marlin` on Attention). A verify step sends 6 tokens per
request through the FFN, so the CUDA graph sizes cover 8 to 64 requests. The
FFN gets no speculative config. Attention accepts only the drafter stored in
the target checkpoint: leave `model` out of the speculative config, and give
it the target's `--revision` if the target has one.

With vLLM 0.34.0, on `95c3d1f9` plus the DSpark change committed as `a6197d45`
(the same `afd_plugin/` tree and recipe script), H100 runs of this recipe at
1A4F and 2A4F scored 94% on 100 GSM8K questions and accepted 46-47% of drafted
tokens, as plain vLLM with DSpark does. They did not use the defaults above:
each Attention rank ran 128 sequences (`--max-num-seqs 128` and one more graph
size, 768), with prefix caching and a 256K context. The E2E case
`afd-dsv41-flash-deepep-m2n-faas-dspark-graph-2a4f` runs the same deployment
with the E2E budget (8 sequences, one 48-token graph) on the experts kernels
vLLM's `auto` picks, and checks that every Attention rank keeps a share of its
drafts
([`tests/e2e`](../../../../tests/e2e/README.md#dsv41-flash-cuda-qualification)).

## Prefill/decode disaggregation

`multipod_8p2a4f_graph.sh` runs a native vLLM prefill and the decode of
`2a4f_graph_dp2tp1.sh` on 14 GPUs, one role per pod, on the
[multi-pod launcher](../../common/README.md#multi-pod-prefilldecode). Attention
takes the KV over NIXL; the FFN holds none.

Run on H100 80 GB with vLLM 0.36.0, over RoCE between two hosts: 176 of 200 GSM8K
questions (5-shot), against 177 on the native prefill engine alone, correct recall
from prompts of 107K and 965K tokens, and an uncapped AgentX cell
(`inferencex-fast`, concurrency 24) without a failed request. No E2E case runs it.

| `ROLE` | Process | GPUs | Port |
| --- | --- | ---: | ---: |
| `prefill` | native `vllm serve`, DP8/TP1, eager | 8 | 18301 |
| `afd` | FFN DP4 on GPUs 0-3, Attention DP2 on GPUs 4,5 | 6 | 18000 (Attention) |
| `proxy` | vLLM's NIXL proxy, the client endpoint | – | 18305 |

| Setting | Prefill | Attention |
| --- | --- | --- |
| `--max-model-len` | `MAX_MODEL_LEN` (262144) | the same |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_PREFILL` (8) | `MAX_NUM_SEQS_ATTN` (64) |
| `--max-num-batched-tokens` per DP rank | `MAX_NUM_BATCHED_TOKENS_PREFILL` (8192) | `MAX_NUM_BATCHED_TOKENS_DECODE` (4096) |
| Mode | eager | graph, `CUDAGRAPH_CAPTURE_SIZES` (8,16,32,64) |
| Prefix caching | on | on |

vLLM picks the experts kernel of the prefill and of the FFN: the recipe sets no
`--moe-backend`, unlike the colocation recipes.

```bash
R=recipe/gpu/DeepEPM2NAFDConnector/deepseek_v41_flash/prefill_decode_disaggregation/multipod_8p2a4f_graph.sh
export MODEL_PATH=/models/DeepSeek-V4.1-Flash   # the same path on both sides
ROLE=prefill NIXL_HOST=<this pod> bash "$R"     # pod with 8 GPUs
ROLE=afd NIXL_HOST=<this pod> bash "$R"         # pod with 6 GPUs
ROLE=proxy PREFILL_HOSTS=<prefill pod> DECODE_HOSTS=<afd pod> bash "$R"
```

Start the proxy once `prefill.log` and `attn.log` print `Application startup
complete`, and send requests to port 18305 for the model `deepseek-v4.1-flash`
(`SERVED_MODEL_NAME`).

- NIXL compares both sides when they connect and refuses a mismatch: use the same
  `MODEL_PATH`, vLLM version, KV cache type and GPU generation (SM100 stores
  V4.1's KV in another format than SM90). Keep the prefill at TP1, as Attention.
- The prefill holds the Engram tables too, so its pods need the same `/dev/shm`
  and memory as the Attention pod.
- `MAX_MODEL_LEN=1048576` on both sides serves the model's full context; the KV of
  such a request fits on 80 GB GPUs.
- In a pod limited to 4096 processes, set `OMP_NUM_THREADS=1`: the DP8 prefill
  otherwise fails at startup with `Resource temporarily unavailable`.
- On hosts with 4 GPUs (not run yet), run the prefill over two pods (`GPUS_PER_POD=4
  PODS_PER_INSTANCE=2`, `POD_INDEX=0` and `1`, `LEADER_HOST=<prefill pod 0>`) and
  the decode over two pods with 3 GPUs each (`LAYOUT=1A2F,1A2F`, `POD_INDEX=0` and
  `1`, `FFN_HEAD_HOST` and `ATTN_HEAD_HOST` both `<afd pod 0>`). The connector
  rejects `0A4F,2A0F`, whose pods differ in size.
- If an answer looks wrong, first rule out prefix caching: add
  `--no-enable-prefix-caching` to `VLLM_ARGS` in both roles.
- No DSpark: NIXL needs the same drafter on the prefill, which this recipe does
  not set up.

To benchmark it with [AgentX](../../../../tools/benchmarks/agentx/README.md), set
what differs from that benchmark's GLM-5.3 defaults. The presets' uncapped traces
need `MAX_MODEL_LEN=1048576` on the prefill and the decode:

```bash
PRESET=inferencex-fast CONFIG=tools/benchmarks/agentx/configs/afd-low.env HW=h100 \
SERVED_MODEL_NAME=deepseek-v4.1-flash MODEL_PREFIX=dsv41flash PRECISION=fp4 \
SPEC_DECODING=none SERVER_IMAGE=vllm/vllm-openai:v0.36.0 \
PREFILL_GPUS=8 DECODE_GPUS=6 DECODE_EP=4 \
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
URL=http://<proxy pod>:18305 TOKENIZER=/models/DeepSeek-V4.1-Flash \
METRICS_PREFILL="http://<prefill pod>:18301" METRICS_DECODE="http://<afd pod>:18000" \
    tools/benchmarks/agentx/run_agentx.sh
```

At the default 262144 tokens, add
`DATASET=semianalysis_cc_traces_weka_062126_256k MAX_CONTEXT_LENGTH=262144`, after
running `setup.sh` once with `DATASETS` naming that dataset.

## Limitations

- Attention TP must be 1; `ATTN_TP=2` fails at startup.
- The FFN runs on the standalone FFN service only; `FFN_LAUNCH=worker` fails at
  startup.
- No DBO or image input. Speculative decoding is DSpark only.
- See the connector guide for the full list of requirements.

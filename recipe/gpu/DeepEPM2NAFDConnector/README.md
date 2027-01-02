# DeepEPM2NAFDConnector Recipes

Launch scripts for running Attention-FFN Disaggregation (AFD) with
`DeepEPM2NAFDConnector`, the expert-routed M2N connector for Hopper (SM90) and
newer GPUs, with vLLM `v0.36.0`. See
[`docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md`](../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md)
for installation, the configuration contract, the required vLLM settings, and
the placements the connector accepts.

This README covers what every recipe here shares; each model's `README.md`
lists only its defaults and model-specific notes.

## Recipes

Recipe names encode their layout, DP/TP shape, and mode. DeepSeek-V2-Lite and
Qwen3-30B-A3B provide `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` plus
`2a2f_eager_dp1tp2.sh`; DeepSeek-V4.1-Flash provides
`2a4f_{eager,graph,graph_dspark}_dp2tp1.sh` on six GPUs, and
`multipod_8p2a4f_graph.sh`, prefill/decode on several pods.
DeepSeek-V2-Lite also provides
`2p1a1f_{eager,graph}_dbo.sh`, prefill/decode disaggregation with the FFN on
the standalone FFN service. DeepSeek-V4-Flash provides
`2a2f_{eager,graph}_dp2tp1.sh`, and Gemma 4 26B-A4B provides
`2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` for its text model (the graph recipe
adds MTP when `MTP_MODEL_PATH` is set). GLM-5.3 provides
block-128 FP8 multi-pod prefill/decode recipes with an AFD decode. Each model README lists
its exact filenames and defaults.

```text
.
├── deepseek_v2_lite/       # BF16 payload
├── deepseek_v4_flash/      # BF16 payload, MXFP4 experts on Marlin
├── deepseek_v41_flash/     # BF16 payload, MXFP4 experts on Marlin
├── gemma4_26b_a4b/         # BF16 payload, text model
├── glm_5_3/                # FP8 experts, multi-pod prefill/decode
└── qwen3_30b_a3b/          # BF16 payload
```

Each `prefill_decode_colocation` script sets the model, its tuning and mode
flags, and runs the shared [colocation launcher](../common/README.md), which
documents the layout, every setting, and how to run a recipe directly or in a
pod. The `prefill_decode_disaggregation` scripts run on the shared
[disaggregation launcher](../common/README.md#prefilldecode-disaggregation);
see the
[DeepSeek-V2-Lite README](deepseek_v2_lite/README.md#prefilldecode-disaggregation).
GLM-5.3's and DeepSeek-V4.1-Flash's run one role per pod on the
[multi-pod launcher](../common/README.md#multi-pod-prefilldecode); see the
[GLM-5.3 README](glm_5_3/README.md) and the
[DeepSeek-V4.1-Flash README](deepseek_v41_flash/README.md#prefilldecode-disaggregation).

The recipes run the FFN on the
[standalone FFN service](../../../docs/gpu/STANDALONE_FFN_SERVICE.md) by
default; `FFN_LAUNCH=worker` runs it as `vllm serve` instead. See
[FFN launch](../common/README.md#ffn-launch).

## Prerequisites

- SM90 or newer GPUs; recipes ending in `_nccl` use the NCCL transport
  (`transport: nccl`) and run on SM80 or newer. The default `2A2F` layout
  uses 4 GPUs on one host; see the model README for memory needs.
- vLLM `v0.36.0` and the plugin installed in one environment, plus
  afdEP-comm (the `afdep` extra) for every recipe except the `_nccl` ones.
  Block-FP8 checkpoints use the DeepGEMM in the vLLM wheel. See
  [Installation](../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation).
  With `transport: nixl_afd` in `connector_extra_config`, NIXL with AFD mode
  replaces afdEP-comm (same section).
- When afdEP-comm was built against the `nvidia-nccl` wheel, export its
  location before running a script:

  ```bash
  NCCL=$(python -c "import nvidia.nccl; print(nvidia.nccl.__path__[0])")
  export AFDEP_NCCL_ROOT=$NCCL LD_LIBRARY_PATH=$NCCL/lib:${LD_LIBRARY_PATH:-}
  ```

- Free ports `6239` (AFD rendezvous), `6240` (the FFN service's `torchrun`
  world), `18000` (Attention API) and `18001` up to `18000` plus the pod's FFN
  GPUs (the FFN service ranks' management API, or the `vllm serve` FFN's API
  on `18001`); across pods also `13345` (Attention DP RPC) and `13355`
  (`vllm serve` FFN DP RPC).

The scripts call `vllm serve` and `torchrun` directly rather than through
`uv run`, so they use the environment that holds afdEP-comm.

## Layout

`LAYOUT` lists the pods, one `<a>A<f>F` entry each; see
[Layout](../common/README.md#layout) and
[Settings](../common/README.md#settings). Examples for this connector:
`4A2F` (one 6-GPU node), `2A0F,0A2F` and `1A1F,1A1F` (two pods), `4A1F,4A1F`
(two 5-GPU pods). `ATTN_TP=2` runs `2A2F`'s Attention as one DP1 x TP2 engine;
the FFN runs TP 1, and its DP rank (its EP rank) decides which experts it
loads. The connector checks the placement at startup and names the pods'
shapes when it rejects one; the
[supported layouts](../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#supported-layouts)
table lists which placements it accepts (for example `4A0F,0A2F` is not, its
pods differ in size).

## Running

```bash
export MODEL_PATH=/path/model_weights/Qwen3-30B-A3B
bash recipe/gpu/DeepEPM2NAFDConnector/qwen3_30b_a3b/prefill_decode_colocation/2a2f_graph_dp2tp1.sh
```

Send traffic to the Attention server on port `18000` once `attn.log` prints
`Application startup complete`. The first start on a host compiles transport
and experts kernels, so it is slower than later starts. Raise
`CUDAGRAPH_CAPTURE_SIZES` together with `--max-num-seqs`, so decode batches
stay in a captured size. Across pods, pass the fabric's NCCL settings (for
example `NCCL_IB_HCA`) through the environment; see
[Running directly](../common/README.md#running-directly) for hosts without
Kubernetes.

## Deploying on Kubernetes

The **`deploy-afd-k8s`** skill (`.agents/skills/deploy-afd-k8s/SKILL.md`)
deploys a recipe as one pod per `LAYOUT` entry; see
[Running in a pod](../common/README.md#running-in-a-pod). The image must
contain afdEP-comm; the `vllm/vllm-openai` image already includes the
experts kernels.

`prefill_decode_disaggregation` recipes are out of scope for the skill; run
those locally instead.

## Checking a deployment

```bash
curl -s http://127.0.0.1:18000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL_PATH"'","prompt":"The capital of France is","max_tokens":12,"temperature":0}'
```

The answer should name Paris. For an accuracy check, run the matching E2E case
(`afd-deepep-m2n-*`); see
[`tests/e2e`](../../../tests/e2e/README.md#deepep-m2n-scenarios).

## Decode-only benchmark

`DECODE_BENCH` attaches the decode-only benchmark's KV connector
(`AFDDecodeBenchConnector`) to Attention and takes its
`kv_connector_extra_config` as JSON (`{}` is enough). The connector reports
every prompt token but the last as externally computed, so requests skip
prefill and decode at a context of the full prompt length over unwritten KV.
The connector lives in `tools/benchmarks`, which is not in the wheel: run from
the repository root or set `AFD_REPO`.

```bash
export MODEL_PATH=/path/model_weights/Qwen3-30B-A3B
DECODE_BENCH='{}' \
    bash recipe/gpu/DeepEPM2NAFDConnector/qwen3_30b_a3b/prefill_decode_colocation/2a2f_graph_dbo_dp2tp1.sh

INPUT_LEN=1024 OUTPUT_LEN=256 NUM_PROMPTS=2000 \
    MAX_CONCURRENCY=64 REQUEST_RATE=inf RESULT_DIR=/tmp/results/decode_bench \
    tools/benchmarks/request_generator.sh
```

Drive the Attention port (18000). The benchmark works in every layout and
mode; the connector is
[`tools/benchmarks/decode_bench.py`](../../../tools/benchmarks/decode_bench.py),
and [`tools/benchmarks/README.md`](../../../tools/benchmarks/README.md) covers
the benchmark settings and running it against vanilla vLLM.

## Configuration notes

- Both roles set `compute_gate_on_attention: true` and run with
  `--enable-expert-parallel` and `--enable-ep-weight-filter` (in each
  recipe's `SERVE_ARGS`), so each FFN rank reads only its own experts.
- The connector derives its dispatch buckets from the CUDA graph capture
  sizes and compiles one transport kernel set per bucket at startup. The
  dispatch capacity is the larger of `--max-num-batched-tokens` and the
  largest capture size, so lowering `--max-num-batched-tokens` shrinks the
  transport buffers.
- With DBO the connector uses two lanes; DBO must be on for both roles.
- `expert_num_sms` and `num_sms` split SMs between vLLM's DeepGEMM experts
  and the transport kernels; pass them with `M2N_EXTRA_CONFIG`. See
  [`connector_extra_config`](../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#connector_extra_config).
- `FULL_DECODE_ONLY` is the only CUDA graph mode.

# Standalone GPU FFN service

Run a registered CUDA routed-experts model in independent F-only processes
with `torchrun -m afd_plugin.ffn_faas serve --backend gpu-deepep-m2n`. The
service loads the FFN model (see [Models](#models)), reuses vLLM's native
loader and the existing DeepEP M2N FFN runtime, and constructs no vLLM
Worker, upstream ModelRunner, EngineCore, scheduler, KV cache or Attention
layers. Attention keeps its existing `vllm serve` launch, model, connector
and DBO path.

## Supported configuration

| Supported | Rejected at startup |
| --- | --- |
| A registered CUDA routed-experts model in BF16, with block-FP8 (128×128) weights, the MXFP4 experts of DeepSeek-V4-Flash or V4.1 (`--moe-backend auto` or `marlin`), or GLM-5.3's compressed-tensors MXFP4 experts (`--moe-backend auto`: Humming on SM90, TRT-LLM on SM100); see [Models](#models) | Unregistered models, other quantization, Qwen3 with dense layers or shared experts |
| `DeepEPM2NAFDConnector`; the payload format follows the experts kernel (BF16 rows for MXFP4 experts on Marlin) | P2P, afdEP-direct, flexible placement |
| F TP=1, EP over all F ranks, linear expert placement | EPLB, elastic EP, redundant experts, PP/CP, LoRA, speculative decoding (V4.1's DSpark runs on Attention alone) |
| Eager, FULL_DECODE_ONLY CUDA graphs, DBO with two lanes (eager and graph) | Other graph modes, more than two micro-batches |
| SM90 or newer (H100, H200, GB200) with the default `afdep` transport; SM80 or newer (for example A100, L4) with `transport: nccl` | GPUs older than the selected transport accepts |

The routed experts must divide evenly across the F ranks. One F rank, which
holds every expert, also works; the DeepSeek-V2-Lite 2P1A1F recipes run one.

### Models

The model registry picks the FFN model, as on the Worker path: an FFN-only
shell when the architecture has one, otherwise its role-aware AFD model.
Routing, shared experts and dense layers run on Attention.

| Architecture | FFN model | F allocates |
| --- | --- | --- |
| `Qwen3MoeForCausalLM` (every layer MoE, no shared experts) | `AFDQwen3MoeRoutedExperts`, an FFN-only shell | `model.layers.<i>.mlp` only: gate and routed experts |
| `Qwen3_5MoeForConditionalGeneration` (Qwen3.5/3.6, text-only with `--language-model-only`, no DBO) | `AFDQwen3_5MoeRoutedExperts`, an FFN-only shell | `model.layers.<i>.mlp.experts` only: routed experts |
| `DeepseekV2ForCausalLM` (DeepSeek-V2-Lite) | `AFDDeepseekV2RoutedExperts`, an FFN-only shell | `model.layers.<i>.mlp` only on MoE layers: gate and routed experts |
| `DeepseekV4ForCausalLM` (DeepSeek-V4-Flash, Attention TP1) | `AFDDeepseekV4ForCausalLM`, the role-aware model | each layer's native MoE block (gate, shared experts and routed experts), plus the embedding, final norm and LM head |
| `DeepseekV41ForCausalLM` (text-only, service only) | `AFDDeepseekV41RoutedExperts`, an FFN-only shell | `model.layers.<i>.ffn.experts` only: routed experts |
| `Gemma4ForCausalLM` (through `--hf-overrides`, Attention TP1, no DBO) | `AFDGemma4RoutedExperts`, an FFN-only shell | `model.layers.<i>.experts` only: routed experts |
| `GlmMoeDsaForCausalLM` (GLM-5.x, service only; validated with GLM-5.3 MXFP4xFP8 on GB200) | `AFDGlmMoeDsaRoutedExperts`, an FFN-only model | `model.layers.<i>.mlp` only on MoE layers: router and routed experts, no shared experts |
| `Mistral5ForCausalLM`, `Mistral5ForConditionalGeneration` (text-only, service only, no DBO; needs the [vLLM backport](../installation.md#mistral-5-backport)) | `AFDMistral5RoutedExperts`, an FFN-only shell | `model.layers.<i>.mlp.experts` only on MoE layers: latent routed experts |

DeepSeek-V4 F holds the gate and shared experts of vLLM's native block but
never runs them.

## Architecture

```text
CPU service / host runner -> FFNBackend
  DeepEPM2NFFNBackend (ffn_faas/platforms/gpu/backend.py)
    GPUFFNEnvironment: GPU, F-only NCCL world and vLLM EP group
    AFD routed-experts model selected by the model registry
    GPUFFNRoutedExpertsModelRunner: the Worker path's FFN runner
      DeepEPM2NAFDConnector: handshake, control plane, lanes, experts
```

Two worlds per deployment: the `torchrun` F-only world (vLLM's world, DP and
EP groups, used only to build FusedMoE and place experts) and the AFD M2N
world `[F0 .. Fn-1, A0 .. Am-1]` the connector creates at `--host:--port`.
Each F step runs `GPUFFNModelRunner.execute_connector_driven_step()`, the same
method the Worker-path `AFDFFNWorker` loop calls, so the data path, buckets,
lanes, graphs and DBO order are identical to a `vllm serve` FFN. See the
[FFN runtime design](../design/module/ffn_runtime.md#runtime-selection).

Both the standalone FFN service and the DeepEP M2N `vllm serve` FFN load the
experts-only shell when the model has one, so F does not allocate the
embedding, final norm and LM head (about 1.16 GiB per rank for Qwen3-30B-A3B
and 0.78 GiB per rank for DeepSeek-V2-Lite). The Qwen3.5/3.6 shell also leaves
out the gate and shared expert (about 0.27 GiB per rank for Qwen3.6-35B-A3B).

## Launch

The [DeepEP M2N recipes](../../recipe/gpu/DeepEPM2NAFDConnector/README.md)
start F this way by default (`FFN_LAUNCH=faas`); the launcher's
[FFN launch](../../recipe/gpu/common/README.md#ffn-launch) section maps their
`vllm serve` FFN flags to the service. By hand, start Attention's `vllm serve`
with `--shutdown-timeout 10` as the recipes do (see [Shutdown](#shutdown)),
and F as below. Example: 2A2F, graph and DBO on one node, Attention on GPUs 0
and 1, F on GPUs 2 and 3:

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$MODEL_PATH" \
  --data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel \
  --additional-config '{"afd":{"role":"attention","connector":"DeepEPM2NAFDConnector",
      "host":"127.0.0.1","port":6239,"num_attention_ranks":2,"num_ffn_ranks":2,
      "compute_gate_on_attention":true,"afd_process_group_timeout_s":600}}' \
  --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096 \
  --max-cudagraph-capture-size 64 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,32,64]}' \
  --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 8 \
  --shutdown-timeout 10 --host 127.0.0.1 --port 18000 &

CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port=29500 \
  -m afd_plugin.ffn_faas serve "$MODEL_PATH" --backend gpu-deepep-m2n \
  --data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel \
  --additional-config '{"afd":{"role":"ffn","connector":"DeepEPM2NAFDConnector",
      "host":"127.0.0.1","port":6239,"num_attention_ranks":2,"num_ffn_ranks":2,
      "compute_gate_on_attention":true,"afd_process_group_timeout_s":600,
      "connector_extra_config":{}}}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-dbo --status-port 29700
```

Three ports: the `torchrun` master port (F-only world), the AFD rendezvous
`afd.port` (equal to Attention's) and the management port base.

With F ranks on several nodes or pods, start one `torchrun` per node holding F
ranks. Each passes `--nnodes` (those nodes), its `--node-rank` in F rank order
and `--nproc-per-node` (its F ranks), and they share one `--master-addr`, the
node holding F rank 0. That node also hosts the M2N rendezvous, so `afd.host`
names it on every rank of both roles. Each rank listens on the management port
base plus its local rank. The connector's
[placement rules](DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#supported-layouts) apply
unchanged, but not the per-pod `--data-parallel-size-local`,
`--data-parallel-address`, `--data-parallel-start-rank` or `--headless` flags
of a [multi-pod `vllm serve`](DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#multi-pod-deployment):
every service rank keeps the total `--data-parallel-size` and takes its DP rank
from `RANK`.

Engine options use vLLM's native engine CLI, as for the
[NPU service](../npu/STANDALONE_FFN_SERVICE.md); the AFD topology, rendezvous
and connector options go in `--additional-config`, exactly as a `vllm serve`
FFN would pass them. The executor defaults to `external_launcher`, and the GPU
backend also defaults `--skip-tokenizer-init` and `--enable-ep-weight-filter`.
The model is a local checkpoint or a Hugging Face model ID, which vLLM
downloads as for `vllm serve`; a missing absolute path is a usage error.

| Option | Meaning |
| --- | --- |
| `afd.host`, `afd.port` | AFD rendezvous; equal to Attention's |
| `afd.num_attention_ranks`, `afd.num_ffn_ranks` | equal to Attention's; `WORLD_SIZE`, `--data-parallel-size` and `afd.num_ffn_ranks` must agree |
| `afd.connector_extra_config` | `DeepEPM2NAFDConnector` options |
| `afd.afd_process_group_timeout_s` | M2N rendezvous timeout (default 120) |
| `--tensor-parallel-size 1 --enable-expert-parallel` | required: EP spans all F ranks |
| `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` or `--enforce-eager` | required: F graph or eager mode; other graph modes are rejected |
| `--enable-dbo` | two DeepEP lanes; required exactly when Attention runs `--enable-dbo` |
| `--receiver-shutdown-timeout` | host receive-loop join on stop (default 5 s) |

F takes no Attention TP, batch size, model length or capture sizes: it adopts
Attention's TP size, dispatch capacity and bucket ladder in the M2N handshake,
and graph keys come from Attention's control payloads.

### Configuration parity

The handshake fails on both roles when they disagree:

| Must agree | Attention | F |
| --- | --- | --- |
| Rank counts, AFD host/port | `afd` config | `afd` config |
| `network`, `bucket_granularity`, `cpu_sync_min_tokens` | `connector_extra_config` | `connector_extra_config` |
| `num_lanes` | `--enable-dbo` | `--enable-dbo` (an explicit `num_lanes` must agree) |
| `capacity_tokens_per_rank` | derived or explicit | adopted, or explicit and equal |
| Hidden size, experts, top-k, weight format | checkpoint | the same checkpoint files |

`--moe-backend`, `expert_num_sms`, `combine_sm_handoff`, `num_sms`,
`num_qps` and the DeepEP timeouts are F-local tuning knobs.

### Startup ordering

Attention joins the M2N rendezvous at the end of its model load; F joins after
its expert load. Independently started services must pair within
`afd_process_group_timeout_s` on both roles, or both fail. Raise it on both
sides to cover the expected start skew (600 s above).

## Management and readiness

Each local F rank serves `--status-port + LOCAL_RANK` (`0` chooses a free
port; each rank prints its address at start).

- `/status`: phase, `loaded_experts`/`total_experts` (this rank's experts over
  all layers; vLLM's loader reports no per-expert progress, so both values are
  reported together after loading), `parameter_bytes`, `local_expert_first`/
  `local_expert_last`, `experts_kernel` (the vLLM experts kernel class the
  MoE layers run), `payload_format` (the wire in use, once paired),
  `m2n_paired`, `attn_tp_size`,
  `capacity_tokens_per_rank`, `num_buckets`, `network_hybrid`,
  `compute_ep_world_size`, `num_lanes`, `graph_mode`, `dbo` and
  `completed_batches` (one per control payload, including warmup, capture
  and replay steps).
- `/ready`: paired with Attention and receiving. CUDA graphs are captured
  later, driven by Attention's own capture; gate client traffic on
  Attention's health endpoint, which comes up only after that.
- `/health`: host liveness.

## Shutdown

`POST /stop`, SIGINT and SIGTERM set a stop flag. An idle F cancels its
blocked control receive (the control plane aborts its own NCCL group), its
receive loop exits, and it releases CUDA graphs, DeepEP lanes, the F-only
groups and the experts, in that order.

Releasing a DeepEP lane is a barrier over every M2N rank, so F finishes its
release only when Attention also shuts down (within the DeepEP GPU timeout,
120 s by default). Recommended order:

1. drain client traffic;
2. `POST /stop` to every F rank;
3. stop Attention right away;
4. F exits 0 with `resources_released=true` in its status.

Step 3 needs Attention started with a shutdown timeout, such as the recipes'
`--shutdown-timeout 10`, so its workers can release the lanes with F. With
vLLM's default of 0, stopping Attention kills its workers at once. With the
`afdep` transport, F, already releasing after its stop (step 2), then loses its
peers in the lane release and reports `failed` with `resources_released=false`.
`nccl` has no transport timeout; see its
[limitations](DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#requirements-and-limitations).

A step that is in flight when the stop arrives completes first; it needs
Attention to finish the same step. If Attention dies or stops before F gets a
stop, F is still waiting in its control receive, which cannot complete: once
`afd_process_group_timeout_s` passes, PyTorch's NCCL watchdog aborts the F
ranks (SIGABRT, so no status file is written) and `torchrun` exits non-zero.
A failure F detects itself (for example a DeepEP timeout in a step) reports
`failed` with `resources_released=false` and exits non-zero. A restarted Attention needs a
new M2N world, so restart F with it. Hot restart, reconnect and graceful
in-flight drain are not supported.

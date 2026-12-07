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
| A registered CUDA routed-experts model in BF16, or with block-FP8 (128×128) weights; see [Models](#models) | Unregistered models, other quantization, Qwen3 with dense layers or shared experts |
| `DeepEPM2NAFDConnector` with `payload_format: bf16` for BF16 weights, or `fp8_block128_fp32` for block-FP8 weights | P2P, afdEP-direct, flexible placement, a payload that doesn't match the weights |
| F TP=1, EP over all F ranks, linear expert placement | EPLB, elastic EP, redundant experts, PP/CP, LoRA, speculative decoding |
| Eager, FULL_DECODE_ONLY CUDA graphs, DBO with two lanes (eager and graph) | Other graph modes, more than two micro-batches |
| SM90 or newer (H100, H200, GB200) | Pre-Hopper GPUs |

The routed experts must divide evenly across the F ranks.

### Models

The model registry picks the FFN model, as on the Worker path: an FFN-only
shell when the architecture has one, otherwise its role-aware AFD model.
Routing, shared experts and dense layers run on Attention.

| Architecture | FFN model | F allocates |
| --- | --- | --- |
| `Qwen3MoeForCausalLM` (every layer MoE, no shared experts) | `AFDQwen3MoeRoutedExperts`, an FFN-only shell | `model.layers.<i>.mlp` only: gate and routed experts |
| `Qwen3_5MoeForConditionalGeneration` (Qwen3.5/3.6, text-only with `--language-model-only`, no DBO) | `AFDQwen3_5MoeForConditionalGeneration`, the role-aware model | each layer's native MoE block: gate, gated shared expert and routed experts |
| `DeepseekV2ForCausalLM` (DeepSeek-V2-Lite) | `AFDDeepseekV2RoutedExperts`, an FFN-only shell | `model.layers.<i>.mlp` only on MoE layers: gate and routed experts |

Qwen3.5/3.6 F holds the gate and shared expert of vLLM's native block but never
runs them (about 0.27 GiB per rank for Qwen3.6-35B-A3B).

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
Qwen3-MoE and DeepSeek-V2 experts-only shells, so F does not allocate the
embedding, final norm and LM head (about 1.16 GiB per rank for Qwen3-30B-A3B
and 0.78 GiB per rank for DeepSeek-V2-Lite).

## Launch

Keep the Attention half of an existing recipe under
`recipe/gpu/DeepEPM2NAFDConnector/qwen3_30b_a3b/` or `deepseek_v2_lite/`
unchanged and replace only the FFN half. Example: 2A2F, graph and DBO on one
node, Attention on GPUs 0 and 1, F on GPUs 2 and 3:

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$MODEL_PATH" \
  --data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel \
  --additional-config '{"afd":{"role":"attention","connector":"DeepEPM2NAFDConnector",
      "host":"127.0.0.1","port":6239,"num_attention_ranks":2,"num_ffn_ranks":2,
      "compute_gate_on_attention":true,"afd_process_group_timeout_s":600}}' \
  --max-num-seqs 64 --max-num-batched-tokens 4096 --max-model-len 4096 \
  --max-cudagraph-capture-size 64 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,32,64]}' \
  --enable-dbo --dbo-decode-token-threshold 2 --dbo-prefill-token-threshold 8 \
  --host 127.0.0.1 --port 18000 &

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
| `payload_format`, `network`, `bucket_granularity`, `cpu_sync_min_tokens` | `connector_extra_config` | `connector_extra_config` |
| `num_lanes` | `--enable-dbo` | `--enable-dbo` (an explicit `num_lanes` must agree) |
| `capacity_tokens_per_rank` | derived or explicit | adopted, or explicit and equal |
| Hidden size, experts, top-k, weight format | checkpoint | the same checkpoint files |

`expert_backend`, `expert_num_sms`, `combine_sm_handoff`, `num_sms`, `num_qps` and the DeepEP
timeouts are F-local tuning knobs.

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
  `local_expert_last`, `payload_format` (as the connector parsed it, from the
  end of loading), `m2n_paired`, `attn_tp_size`,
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

A step that is in flight when the stop arrives completes first; it needs
Attention to finish the same step. If Attention dies or stops without F,
F's pending control receive cannot complete: once
`afd_process_group_timeout_s` passes, PyTorch's NCCL watchdog aborts the F
ranks (SIGABRT, so no status file is written) and `torchrun` exits non-zero.
A failure F detects itself (for example a DeepEP timeout in a step) reports
`failed` with `resources_released=false` and exits non-zero. A restarted Attention needs a
new M2N world, so restart F with it. Hot restart, reconnect and graceful
in-flight drain are not supported.

## Async NVSHMEM backend (`--backend gpu-async`)

`GpuAsyncAFDConnector` also runs in standalone F-only processes with
`--backend gpu-async`.

- **Validated configuration**: `DeepSeek-V2-Lite` (`DeepseekV2ForCausalLM`,
  single-node validated; two-node service qualification is pending).
  `DeepseekV3ForCausalLM` and `DeepseekV4ForCausalLM` are admitted by the
  backend settings contract but have not yet been validated on the standalone
  service. Requires `async=true`, `compute_gate_on_attention=true`,
  F `TP=1` with `--enable-expert-parallel`, linear expert placement, modular
  MoE backends, and `--enforce-eager` or `FULL_DECODE_ONLY` padded expert graphs
  (with or without `--enable-dbo`). Speculative decoding is rejected.
- **Pre-rendezvous graph capture**: `AsyncGPUFFNBackend` loads the model, enters
  `WARMUP` to run `GPUAsyncFFNModelRunner.prepare_for_serving()`, and only
  then joins the cross-role NVSHMEM rendezvous in `initialize_afd_connector()`.
- **Launch example (2 FFN ranks)**:

```bash
export VLLM_PLUGINS=afd VLLM_USE_V2_MODEL_RUNNER=1
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29500 \
  -m afd_plugin.ffn_faas serve "$MODEL_PATH" --backend gpu-async \
  --data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel \
  --additional-config '{"afd":{"role":"ffn","connector":"GpuAsyncAFDConnector",
      "async":true,"compute_gate_on_attention":true,"host":"127.0.0.1",
      "port":6281,"num_attention_ranks":2,"num_ffn_ranks":2}}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-dbo --status-port 29700
```

- **Shutdown and drain.** By default the async host allows
  `afd.afd_process_group_timeout_s` for drain, one
  `connector_extra_config.recv_poll_timeout_ms` receive poll, and a 5 s grace
  period before isolating the process. Set `--receiver-shutdown-timeout` to
  override the total in seconds. Stop Attention first (or signal F via `POST /stop` alongside stopping
  Attention) so F's `receiver_exited()` can run `drain()` and
  `session.finish_receiver()` until every Attention rank publishes its
  shutdown terminal before releasing graphs, NVSHMEM windows, and compute
  groups.

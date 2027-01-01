# CUDA GPU device tests

Opt-in GPU device tests for `DeepEPM2NAFDConnector`, `GpuAsyncAFDConnector`, Attention-side CUDA MoE
routing parity, and the standalone GPU FFN service (`--backend gpu-deepep-m2n`).
They run on real GPUs without full model checkpoints or a `vllm serve`
deployment. PR/merge CI runs `test_attention_routing.py` and
`test_expert_ids_gpu.py` on one L4 GPU
(`.buildkite/cuda/test-{ready,merge}.yml`), and weekly CI runs the full DeepEP
M2N suite and `test_ffn_faas_gpu.py` on four H100 GPUs
(`.buildkite/cuda/test-weekly.yml`).

| File | Needs | Purpose |
| --- | --- | --- |
| `test_deepep_m2n_gpu.py` | pytest, up to 4 SM90+ GPUs on one node | Dispatch, expert compute and combine checked against references, in eager mode, with two lanes (DBO), under `torch.compile`, and after CUDA-graph replay |
| `test_deepep_m2n_nccl_gpu.py` | pytest, up to 4 SM80+ GPUs on one node (FP8 cases SM89+) | Dispatch, expert compute and combine on the `nccl` transport checked against references: eager, two lanes, DBO, CUDA-graph replay, `torch.compile`, and NCCL over shared memory and TCP sockets |
| `test_expert_ids_gpu.py` | pytest, 1 GPU, vLLM | The routed-experts FFN's Triton local -> global expert id kernel matches the torch rule (live-row counts, sentinel ids, int32/int64) and replays in a CUDA graph |
| `test_capture_edges.py` | pytest, 1 GPU, `cuda-bindings` | The launch-started capture edge (`capture_edges.py`, used by `combine_sm_handoff`): added to the capturing stream, kept across an event wait, consumed by the gate kernel so the stream can allocate, and the graph replays correctly |
| `deepep_m2n_harness.py` | - | Multi-process harness: rank spawning, deterministic inputs, references, checks, scenarios, and benchmark scenarios |
| `test_attention_routing.py` | pytest, 1+ GPU, vLLM | Bit-for-bit parity between AFD's Attention-side CUDA MoE output and native vLLM across DeepSeek-V2, Qwen3 MoE, and Qwen3.5/3.6; vLLM's `require_decomposed_backend` keeps the native kernel modular on every GPU |
| `test_experts_shell_gpu.py` | pytest, 1 GPU, vLLM, safetensors | Bit-for-bit parity between `AFDFFNExpertsModel` expert views and role-aware FFN CausalLM models loaded through vLLM's `DefaultModelLoader` |
| `test_ffn_faas_gpu.py` | pytest, 4 SM90+ GPUs, safetensors | End-to-end GPU smoke test for `torchrun -m afd_plugin.ffn_faas serve --backend gpu-deepep-m2n` against synthetic Attention ranks, including eager, CUDA graph, `/stop`, and peer-crash teardown |
| `test_async_gpu.py` | pinned CUDA vLLM/Torch, NVSHMEM 3.4.5, up to 4 NVLink GPUs | Ten transport/startup cases plus four missing-reply deadline cases: stages, replay, bounded header memory, mapping, precision and independent producers |
| `run_async_gpu_multinode.py` | CUDA/NVSHMEM extension, two nodes with two GPUs each | The same affine oracle over remote RMA: graph counters, precision, independent producers and collective close |
| `__init__.py` | - | Package marker |

## Async GPU checks

The async GPU tests need no DeepEP or DeepGEMM. Run inside a four-GPU allocation:

```bash
python -m pytest -s -v tests/gpu/test_async_gpu.py
```

All fourteen cases must pass with zero skips in a four-GPU allocation. The four
deadline cases use disposable processes because a device timeout deliberately
traps the CUDA context. They cover mapped and native NVSHMEM waits, both eager
and graph replay. With two GPUs, only the three/four-GPU transport cases skip.
The transport cases use real CUDA transport and an affine expert oracle.
Startup checks hide the optional bridge without changing the installed files:
local peers still replay graphs, while an injected unmapped peer on one rank
forces every rank to free/finalize NVSHMEM before rejecting the configuration.
The requirements and harness descriptions below cover DeepEP M2N.

For remote RMA, build the [CUDA/NVSHMEM extension](../../csrc/gpu/README.md) on
both hosts. Run the following from each checkout with the same reachable
`AFD_HOST` (node 0) and connector port. Set `NODE_RANK=0` on the first host
and `NODE_RANK=1` on the second. Each process uses its local visible GPU index.

```bash
export NVSHMEM_REMOTE_TRANSPORT=ibrc NVSHMEM_SYMMETRIC_SIZE=1G
python -m tests.gpu.run_async_gpu_multinode --node-rank "$NODE_RANK" \
    --host "$AFD_HOST" --port 6281 --mode graph --replays 64
```

The default 2A2F run uses two GPUs per node. For hybrid local/remote graph
replay add `--interleave-roles`. Other 2A2F cases use `--mode independent`,
`varying` or `cross_rank_precision`. To exercise 1A1F, pass
`--attention-ranks 1 --ffn-ranks 1` with `--mode eager`, `graph` or
`precision`. Each case prints `passed` once per rank. These are correctness tests, not benchmarks.

## DeepEP M2N requirements

These apply to `test_deepep_m2n_gpu.py` (the `afdep` transport); the `nccl`
transport has its own [requirements](#nccl-transport-requirements).

- Hopper (SM90) or newer GPUs on one node. Every case needs at most 4 GPUs;
  cases that need more GPUs than are visible skip, and every case skips below
  SM90.
- vLLM with the plugin installed and afdEP-comm (the `afdep` extra); NIXL
  with AFD mode for `AFD_DEEPEP_M2N_TRANSPORT=nixl_afd`. The FFN
  ranks run vLLM's Triton experts and, in the `deepgemm` cases, vLLM's
  DeepGEMM experts on both receive layouts (SM100: token-major only); those
  cases skip where vLLM does not support
  DeepGEMM. See
  [Installation](../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation)
  in the connector guide.
- `test_deepep_m2n_gpu.py` has 30 cases (two of them need no GPU). DeepEP,
  Triton and DeepGEMM compile kernels on first use, once per topology, payload format and
  transport configuration, so a run with cold JIT caches is much slower than
  a rerun with warm ones.

## Run

```bash
# Full DeepEP suite
pytest -sv -m gpu tests/gpu/test_deepep_m2n_gpu.py

# One format of the experts' weights
pytest -sv -m gpu tests/gpu -k bf16
pytest -sv -m gpu tests/gpu -k fp8

# DBO (two lanes) or CUDA graph cases
pytest -sv -m gpu tests/gpu -k "lanes or dbo"
pytest -sv -m gpu tests/gpu -k "graph"

# Connector tests on another transport (default afdep; nccl has its own suite)
AFD_DEEPEP_M2N_TRANSPORT=nixl_afd pytest -sv -m gpu tests/gpu/test_deepep_m2n_gpu.py
# (the combine_sm_handoff cases skip: the handoff stays off with nixl_afd)

# One case
pytest -sv "tests/gpu/test_deepep_m2n_gpu.py::test_transport_and_vllm_experts[2F2A-fp8]"
```

## NCCL transport requirements

- vLLM with the plugin installed, and up to 4 GPUs on one node.
- Cases skip below SM80, FP8 cases below SM89, and the DeepGEMM case where
  vLLM does not support DeepGEMM. On 4x L4 every case but DeepGEMM runs.

```bash
pytest -sv -m gpu tests/gpu/test_deepep_m2n_nccl_gpu.py
```

Use `CUDA_VISIBLE_DEVICES` to choose the GPUs. The CPU-only unit gate
(`pytest tests/unit -m "not gpu and not vllm_runtime"`) does not collect these
tests.

## What the harness checks

`run_ranks` spawns one process per AFD rank (FFN ranks first, then Attention
ranks), each on its own GPU. Every rank builds the connector through
`AFDConnectorFactory` from a fake `vllm_config` (128 experts, top-k 8, hidden
size 2048), initializes it, runs a scenario, and writes its result to
`rank<N>.json` under the test's temporary directory.

Inputs and routing are deterministic, so every rank can regenerate every
Attention rank's tokens:

- FFN ranks check the received rows exactly: per-expert counts, then every row
  and top-k weight bit for bit.
- FFN ranks check the expert output (vLLM's `TritonExperts` through
  `FFNRoutedExperts`) against an fp32 reference.
- Attention ranks check the combined output against a dense MoE reference.
- Any non-finite output or error fails the check.

The tolerances in `deepep_m2n_harness.py` are about 1.3 times the worst values
seen on H100 and follow the experts' weights. FP8 experts are checked against
references with the same FP8 inputs and weights; the combined FP8 output is
checked end to end against the BF16 model. The wire format is not asserted: it
follows the kernel and the GPU (DeepGEMM: FP8 rows on SM90, BF16 on SM100).

| Test | Covers |
| --- | --- |
| `test_transport_and_vllm_experts` | Standard cases (even, uneven, decode, empty, mixed; with and without host sync) for `2F2A` in BF16 and FP8, and `1F3A` in FP8 |
| `test_attention_tp_peers_dispatch_disjoint_slices` | Attention TP2 (`2F`, one DP rank of two TP peers, FP8): each TP peer dispatches its slice, every route arrives exactly once |
| `test_hot_ffn_rank_routing` | Every top-k choice on FFN rank 0's experts (the worst-case receive size) |
| `test_two_lanes_dbo_order` | Two lanes with different token counts per lane, including an empty lane |
| `test_dbo_pipeline_eager_lanes_do_not_wait_for_each_other` | vLLM's DBO order, eager: one lane's combine does not wait for the other lane's experts |
| `test_dbo_graph_capture_reuses_sent_rows` | vLLM's DBO order captured and replayed, and the FFN capture memory does not grow with the layer count; repeated with `combine_sm_handoff` (every later expert pass gated on the other lane's combine kernel) |
| `test_cuda_graph_capture_and_replay` | One graph per bucket (1, 8, 64, 256), several MoE layers per graph |
| `test_torch_compile_attention_side` | Dispatch and combine as custom ops under `torch.compile` |
| `test_failed_init_reports_and_closes` | A mismatched bucket granularity fails the handshake, and every rank reports and closes |
| `test_peer_exit_fails_within_timeout` | A rank exiting mid-step makes the others fail through the transport timeouts |
| `test_close_cancels_a_blocked_control_receive` | Closing the control plane cancels an FFN receive blocked on it and leaves the lanes' bootstrap group usable |
| `test_capture_edges.py` (3 tests) | The launch-started edge between two streams in one capture, the gate kernel that lets the stream allocate after it, and an empty capture tail outside capture |
| `test_non_finite_output_fails_the_numerical_checks` | The harness itself rejects NaN and infinite errors (no GPU needed) |

## How these tests differ from E2E

These tests exercise the connector alone with synthetic weights and a fake
vLLM config. They do not load a model, start `vllm serve`, or check accuracy.
The model-level E2E cases (`afd-deepep-m2n-*`, Qwen3-30B-A3B with GSM8K) are in
[`tests/e2e`](../e2e/README.md#deepep-m2n-scenarios).

## Results, skips and timeouts

- A failing rank's traceback appears in the assertion message, prefixed with
  its world rank and role. With `-s`, each rank also prints its metrics
  (worst errors and timings).
- A skip means too few visible GPUs, a GPU older than the suite's minimum
  compute capability (SM90 for `test_deepep_m2n_gpu.py`, SM80 for
  `test_deepep_m2n_nccl_gpu.py`, or SM89 for that suite's FP8 cases), or
  missing optional support (DeepGEMM cases where vLLM does not support
  DeepGEMM, or `combine_sm_handoff` cases under `nixl_afd`).
- Each run is killed after 900 seconds (`RANK_TIMEOUT_S`); ranks still alive
  then are reported as timed out. A timeout usually means a rank did not reach
  a collective, for example after a failed peer. The first run on a node can
  be slow while kernels compile.

## Benchmark scenarios

`deepep_m2n_harness.py` also provides `benchmark_scenario` (eager per-layer
time, with a dispatch, experts and combine breakdown for one lane),
`graph_benchmark_scenario` (per-layer time of a replayed CUDA graph) and
`local_moe_baseline` (single-GPU vLLM `fused_experts` with all experts local).
No test calls them; pass them to `run_ranks` from a script. `bench_output_path()`
returns the output file, `deepep_m2n_bench.json` by default, or the path in
`AFD_DEEPEP_M2N_BENCH_OUT`.

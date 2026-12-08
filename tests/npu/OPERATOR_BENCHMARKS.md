# NPU operator benchmarks

Standalone performance harnesses for Ascend NPU operators under `tests/npu/`.
See [NPU validation](README.md) for environment setup, runtime contract checks,
and numerical precision suites.

## Async CAM communication benchmark

```bash
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_performance.py --measure-mode both \
  --warmup 2 --iterations 10 --output .cache/async-cam-performance.json

timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
  tests/npu/afd_async_performance.py --measure-mode cycle \
  --warmup 5 --iterations 50 --dtype bf16 --dynamic-quant 1 \
  --output .cache/async-cam-cycle.json
```

An untimed precision round must pass before warmup. Warmup samples are excluded
from measured summaries. `both` runs separate `send` and `recv` schedules:

- `send`: receivers announce readiness before senders launch. Sender staggering
  and a receive guard are configured by `--sender-stagger-ms` and
  `--receiver-guard-ms`. Summaries include dispatch-send and combine-send.
- `recv`: senders announce readiness before native launch, then receivers wait
  `--receiver-delay-ms`. Only receive operators are synchronously timed;
  unmeasured sends are not synchronized before receivers can post.
- `cycle`: all four operators are measured without artificial delays. This is
  a serialized harness round with a synthetic expert transform.

Readiness describes a host about to launch, not a confirmed running kernel.
Delays apply only to the first call of each phase so later chunks drain freely.
Use a separate device-profiler run to establish whether peer waits or sender
overlap remain; this harness does not claim pure transfer or kernel latency.

| Metric | Boundary |
| --- | --- |
| `host_ms` | Native call through NPU synchronization, including launch and waits |
| `event_ms` | NPU stream events around the native call, including device waits |
| `lifecycle_ms` | Whole round including CPU metadata, transforms, control and delays |

CPU oracle work is excluded from measured rounds. Per-op intervals exclude the
expert transform and deliberate scheduling delay. Each dispatch-receive and
combine-send chunk is one sample; unequal chunk counts must not be treated as
equal request counts. JSON includes raw samples, per-rank mean/median/p95/min/max,
and the per-iteration maximum across ranks for complete-round latency. The p95
uses the nearest-rank definition. There is no inferred bandwidth or model
throughput claim.

Successful JSON reports are written after normal process-group teardown.

## Layered computation operator benchmark

`gmm_layered_performance.py` measures the two layered routed-expert operators on
the DeepSeek V4 Flash W4A8 / EP4 FFN path:

| Operator | Role |
| --- | --- |
| `gmm_swiglu_quant_v2_layered` | W13 grouped GEMM, SwiGLU, per-token quant |
| `grouped_matmul_layered` | W2 grouped GEMM, bfloat16 output |

Geometry is derived from the model rather than configured as an arbitrary grid:
`M = top-k * T / EP` from the per-rank source batch, and
`C = 262144 * BATCH_SIZE_FACTOR` from the host tiling. `C` appears in every
tensor shape and so participates in the tiling cache key; `M` reaches the kernel
only through `group_list` and does not. They are swept separately and reported
together with their ratio. `M/C == 1` exactly is unreachable, because `M` carries
a factor of three while `C` must be a power of two - but that does not cap
utilisation near the default sweep. Only `C` is constrained to a power of two, so
a source batch that is not one can land just under capacity: `--source-tokens
43690 --capacity 65536` gives `M = 65535` and `M/C = 0.99998`, still under the
uint16 bound. Each reported row states the utilisation it ran at.

```bash
# Plan only; no torch, no torch_npu, no device.
python3 tests/npu/gmm_layered_performance.py --dry-run

# Check the concatenated baseline, then measure and archive the report.
LOCAL_RANK=0 python3 tests/npu/gmm_layered_performance.py \
  --validate-baseline --report
```

It is a script, not a pytest module, so `AFD_RUN_ASCEND_OP_RUNTIME` does not
gate it and `SOC_VERSION=910c` belongs to the build rather than the run. The
only variable it reads is `LOCAL_RANK`, which selects the device and defaults
to 0. `--source-tokens` and `--capacity` are the run-time geometry inputs; no
environment variable feeds them.

`--only w13,w2,chain` selects the operators, `--distribution` chooses the routing
shape (`balanced` for steady-state load, `skewed` to introduce idle experts and
group-size spread), and `--layer-mode` chooses between repeating one layer and
rotating the whole list. Rotation is what a model forward does; its total is
reported divided by the layer count, so both modes are per-layer.

`--execution-mode eager,aclgraph` selects the launch paths and defaults to both,
because they answer different questions and only the pair separates them:

| Mode | What it measures |
| --- | --- |
| `eager` | Each operator call goes to the device as it is issued |
| `aclgraph` | One measured unit is captured into a reusable `NPUGraph`, then each sample replays it |

The report's execution-mode table puts the two side by side. Its speedup is the
graph's own contribution, distinct from the fusion contribution in the results
table, since both columns recompute the same weights on the same input with the
same layer selection. Both aggregation tables carry a Geometry column: a run may
sweep several `--source-tokens` or `--capacity` values that share every other
attribute, and keying without the geometry would let the last workload overwrite
the earlier ones. `aclgraph` warms up outside the capture and restores the
input before each start event, so neither one-time tiling nor the copy lands
inside a measured interval. Capturability is not assumed: the capture succeeding
on 910C is the evidence that neither binding nor either op_api entry reads a
tensor back to the host. What this harness does not do is compare the two paths
numerically - it times them - so graph-versus-eager agreement remains a precision
question.

Both paths reach the deployment as a walk over the layer list, so `rotate` is the
row that describes a real step. Eager issues one call per layer back to back, and
the deployment's captured graph is replayed once per layer, also back to back;
either way a step pays one timed unit's fixed cost per `L` layers, so a layer
costs `c + f / L`. The `single` pair instead charges a full `f` to every layer,
which is the cost of an isolated call rather than of a step, so it overstates the
gain. On 910C for `w13` the `rotate` pair reports about 1.03x.

How the graph is captured does not change that: one graph holding the whole list
replayed once and a one-layer graph replayed `L` times both cost `L * c + f`,
because only the first replay pays the pipeline fill and the rest hide behind it.
This harness captures the first form, the deployment uses the second.

What the graph removes is precisely the per-unit fixed cost: across the two
launch paths the decomposition table's `f` collapses while its per-call `c`
barely moves. Treat the graphed `f` as having fallen to the measurement floor
rather than as a precise ratio, since it is a difference of two nearly equal
numbers.

A results ratio below 1 does not mean the kernel is slower, and W2 is the case
that shows why. Under eager its steady-state figure is slightly under 1.00, but
the decomposition puts the two sides' per-call `c` within a fraction of a percent
of each other while the layered side carries the larger fixed term; nearly all of
the difference is that term over the layer count. Under a graph, W2 returns to
parity with its `c` still matching. Read a ratio as "is this configuration
faster", not "is this kernel faster".

W2 is compared against the fused built-in `npu_grouped_matmul`. W13 has no usable
fused counterpart, because that operator derives its output width from the
weight's own last dimension rather than unpacking packed int4, so its baseline is
the concatenation `npu_grouped_matmul` -> `npu_swiglu` -> `npu_dynamic_quant`.
`--validate-baseline` drives both that concatenation and the fused operator with
byte-identical tensors and checks that they agree before any timing run.

Both operators use the A8W4 MSD path, which may rewrite the activation buffer it
was handed. Each timed unit therefore gets a restored input, materialized and
synchronized before the start event so the copy never enters a measured interval.

Results print to the screen. `--report` additionally writes
`layered_computation_operator_benchmark.md`, which covers both operators in one
file.

It is a single-process script, not a `torchrun` one: it issues no collective, so
there is no rank layout to agree on. It loads the extension through the same
weaker check the other layered tests use, which requires the two compute
operators but not the four `afd_async_*` communication operators. `LOCAL_RANK`
selects the device and defaults to 0. It reads no `BATCH_SIZE_FACTOR` from the
environment - `--capacity` is the input and the factor is derived from it - so a
value exported for a CAM run does not perturb it.

# A5 async Mega device qualification

## DeepGEMM 4A4F

Use the [A5 build](../../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
on eight available devices. Launch from the repository root with a fresh
output directory for each command. The caller manages device availability.
These checks default to H5120/I2304/E384/K6 and need no model service.
All cases use four A ranks followed by four F ranks. `--tp` sets the
number of A ranks per DP (1, 2 or 4).

Check the [link requirements and operator settings](../configuration.md#ascend-950-megamoe-operator-settings)
on every rank. Each result records the selected operator options and compiled slot capacity.

### Runtime dimensions

Use the same installed wheel for both Flash shapes. The following runs exercise
the 256-expert layout across the bucket threshold and a second 384-expert
specialization in the same JIT cache. Use the same geometry flags for
`tests.npu.mega_performance`. The small layer bank keeps this check short.

```bash
for spec in "4096 2048 256" "5120 2304 384"; do
  read -r hidden intermediate experts <<< "$spec"
  torchrun --standalone --nproc-per-node=8 -m tests.npu.mega_precision \
    --hidden "$hidden" --intermediate "$intermediate" --experts "$experts" \
    --top-k 6 --layers 2 --tp 1 --tokens 5121 --capacity 8192 --uneven \
    --check-routing --iterations 1 --output "results/routing-$experts"
done
```

For a build with `AFD_MAX_MBT=131072`, check the Send bucket limit before JIT
compilation. Each slot holds 65536 rows. With top-k 16 the layout requires
1048576 routes per slot and 264448 UB bytes per AIV, exceeding both limits.

```bash
AFD_DG_SEND_BUCKET=1 python - <<'PY'
from afd_plugin.connectors.npu.async_mega import ops

try:
    ops.precompile_async(arch=3510, shape=ops.MegaShape(3072, 2048, 256, 16))
except ValueError as exc:
    assert "1048576 routes per slot and 264448 UB bytes per AIV" in str(exc)
else:
    raise AssertionError("Oversized Send bucket accepted")
PY
```

### Precision and merge membership

```bash
export AFD_DG_COMBINE_TRANSPORT=urma AFD_DG_SOURCE_ORDER=interleaved
unset AFD_DG_MERGE_LIMIT
precision() {
  torchrun --standalone --nproc-per-node=8 -m tests.npu.mega_precision \
    --layers 2 --uneven "$@"
}
precision --tp 1 --check-merge --tokens 4 --iterations 4 --output results/merge
precision --tp 2 --tokens 8 --iterations 2 --output results/cp2
precision --tp 4 --tokens 8 --iterations 2 --empty-member --output results/cp4
```

`--check-merge` selects merge limit 8. Its four rounds publish
two slots on one DP, one slot per DP, both slots on all DPs, then two
different layers. All Sends complete before the first claim. Every owner
must fill each claim up to the limit from one layer. The runner compares
per-owner receipts against the input routes including generation, lane,
layer and rows, then checks every returned row against the CPU reference.
The output records each actual claim. These barriers are for correctness only.

For a delayed publisher, add `--check-idle` to ordinary precision or
performance runs. On the first round A1 waits for every F to return idle.
This delays one DP at CP1 and one group member at CP2 or CP4. Use a fresh
output directory per run. For example:

```bash
for cp in 1 2 4; do
  precision --tp "$cp" --check-idle --tokens 8 --iterations 2 --output "results/idle-$cp"
done
```

To check the Send threshold and Recv reduction, run the following from a
clean environment with the default operator settings. Each A rank needs
a slot capacity of at least 5121 rows.

```bash
precision --check-routing --tp 1 --tokens 5121 --capacity 8192 --iterations 1 --output results/routing
```

The four A ranks process 5121, 5120, 5119 and 5118 rows. The first two
use buckets and the last two send directly. The control uses MTE Dispatch,
single-plane URMA Combine, direct Send and final reduction. Both runs
use the same weights, seeds, layer and merge limit of one. Each A compares
all output rows with both the CPU reference (`accuracy`) and the control
(`vs_direct`). Both comparisons must pass the same error limits.
This is a precision check. Use the timing runner for performance results.

Each F submits all expected calls before reading their receipts together.
Idle returns are counted and replaced within the round timeout. Per-call
statistics include only useful claims. Round times include any idle waits
and retries. Use `--check-reinit` to reuse the same Store with a changed
clamp and one delayed rank before the measured run.

### Single-slot timing

Use a 4A4F build for these commands. Timing and ordinary CP1 precision
select merge limit 1. For 32K, build with `AFD_MAX_MBT=65536` and set
both `--tokens` and `--capacity` to 32768.

```bash
unset AFD_DG_MERGE_LIMIT
torchrun --standalone --nproc-per-node=8 -m tests.npu.mega_performance \
  --layers 1 --tokens 4096 --capacity 4096 --output results/dg-perf
python -m tests.npu.mega_report results/dg-perf/result.json \
  --output results/dg-perf/summary.md
```

Direct runs produce **diagnostic** timing reports. To qualify a run, launch
the benchmark under `tests.npu.mega_device_guard` and pass its completed
`--reservation path/to/reservation.json` to `tests.npu.mega_report`.
The report requires an unprofiled, successful run and successful guard
evidence with the same nonempty marker. This also applies to schema 2
results saved before this change.

The CPU reference includes the unweighted shared FP8 expert and applies
route weights before the second MXFP8 quantization. Performance preflight
checks up to 32 rows per A by default. Reported event times include peer
waits and exclude input packing, CPU checks, preflight and warmup.

## Legacy CANN qualification

The following service cases, guard and historical results apply to upstream
[`b5454a3a`](https://github.com/vllm-project/afd-plugin/blob/b5454a3a36349a5e0b781eea2f7fc7fd1e6cff93/docs/npu/MEGA_QUALIFICATION.md).
For the current connector use the [DSV4.1 Flash recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md).

## Environment and shared-machine reservation

For legacy model E2E only, follow the
[upstream reservation procedure](https://github.com/vllm-project/afd-plugin/blob/b5454a3a36349a5e0b781eea2f7fc7fd1e6cff93/docs/npu/MEGA_QUALIFICATION.md#environment-and-shared-machine-reservation).
The standalone DeepGEMM commands above run directly with `torchrun`.

## Model E2E matrix

For the [four-card functional run](../../tests/e2e/README.md#four-card-ascend-950dt),
run each deployment under a fresh guard. For a persistent service template, use the
[4A4F deployment recipe](../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/README.md).
The pytest entry below starts and cleans up its own services.

```bash
export AFD_E2E_BACKEND=npu
export AFD_NPU_E2E_MODEL=/models/DeepSeek-V4-Flash

python -m tests.npu.mega_device_guard \
  --devices 0,1,2,3 --reserve 0,1,2,3,4,5,6,7 \
  --reservation TEAM-20261201-PM --timeout-seconds 28800 \
  --output results/mega-e2e-reservation \
  -- python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_mega_npu.py::test_deepseek_v4_flash_mega[mega-2a2f-tp1-dbo]' \
  --basetemp=results/mega-e2e-artifacts
```

Use a fresh `--basetemp`: pytest clears it at startup. Select one case per
reservation. 4A4F cases require eight visible devices.

| IDs | Layout and switches |
| --- | --- |
| `mega-2a2f-tp1`, `mega-2a2f-tp1-dbo` | A DP2/TP1, F EP2, DBO off/on |
| `mega-4a4f-tp1`, `mega-4a4f-tp1-dbo` | A DP4/TP1, F EP4, DBO off/on |
| `mega-4a4f-tp2`, `mega-4a4f-tp2-dbo` | A DP2/TP2, F EP4, DBO off/on |
| `mega-4a4f-tp2-fc1`, `mega-4a4f-tp2-dbo-fc1` | TP2 with FlashComm1, DBO off/on |

Cases use eager MRV2, native quantization, attention-side routing/shared experts
and one FFN lane. Native fused MC2, prefix caching and experimental DSA overlap
are disabled. Context 8192 and batch-token budget 4096 stay fixed across cases.

Each deployment runs single-request multi-token decode, two concurrent answer
rounds with different operands, GSM8K (300 samples, minimum 85%), and
a first-token prefill benchmark. All 65 decode requests specify a single
line of integers before the arithmetic question. The reply must contain
exactly eight copies of the sum separated by single spaces and finish with
`stop`. An extra equation or explanation fails the check. DBO cases require actual completed two-stage Attention execution
through the existing MRV2 probe during concurrent/prefill phases. Startup
exercises profile initialization; repeated live layers exercise layer selection
and sequence reuse. Prolonged serving remains a separate soak qualification.

The default benchmark uses 64 random requests, seed 603, 4096 input tokens,
one output token and RPS 3. Overriding the count, rate or dataset via
`AFD_MEGA_BENCH_*` is frozen at task resolution and marks the run `debug`
(noncanonical) with recorded overrides. To reuse the recipe's frozen workload
for debug/comparison runs, set:

```bash
export AFD_MEGA_BENCH_DATASET=/datasets/subset512_strat.jsonl
export AFD_MEGA_BENCH_REQUESTS=512
export AFD_MEGA_BENCH_RPS=3
```

The task records the command, custom dataset SHA256, detailed vLLM result and
client log; every request must complete. Mega E2E acceptance follows
`E2E-INV-006` without inheriting the legacy Async CAM cleanup exception:
functional phase completion, physical device release and graceful shutdown are
evaluated separately, and a non-graceful (`forced`/`abnormal_exit`) shutdown
fails the qualification gate while retaining all run artifacts. Reuse that
command against a native service for a matched baseline. Hold total cards,
context, token budget, model, rate and dataset fixed, and record the native
topology. No unmeasured performance acceptance ratio is imposed.

## Evidence status

On the [current four-card stack](../support.md#ascend-950dt-results), both
`mega-2a2f-tp1` and `mega-2a2f-tp1-dbo` passed all five phases and graceful
shutdown. The DBO run recorded 18 two-stage steps on each Attention rank
in each concurrent decode round and 33 per rank during prefill. The guard
observed the four assigned cards throughout each run, with no foreign
processes or telemetry errors. Final device process lists were empty and
no owned workers remained alive. Whole-domain exclusivity was not established,
so these results do not qualify performance.

The other six model cells, standalone operator precision, matched timing
and long-duration soak still need device evidence. The Linux ARM64 runner
suite passed all 79 tests on this stack. Record the AFD commit, runtime,
checkpoint, command, reservation and raw results for each run.

### Historical checks

The recipe's 2026-11-27 0.34 run recorded 512/512 first-token requests on 2A2F
with DBO; an older standalone run recorded split/native MXFP8 agreement. Those
runs motivate this harness and do not qualify the new implementation. The old
script's unconditional PASS and UMDK source-selected call are replaced here.

Host checks passed for CLI validation, independently decoded CPU arithmetic and
failure detection, all eight resolved case commands/collection, Ruff, mypy,
SPDX, spelling and Markdown. The existing host E2E runner suite reported
29 passed and 20 failed on macOS: process-group liveness checks returned EPERM
and Linux `/proc` inventory was unavailable.

The first A5 run on 2026-12-01 used the original FP32-only gate. Both small-shape
Attention ranks failed at about 5.5% relative L2. CPU replay of the quantized
contract reproduced all three published error metrics for both ranks; output
tensors were not attached, so this establishes metric agreement, not elementwise
device agreement. The performance command produced 30 timed rounds, but its
reservation was invalid; those measurements remain diagnostic. The corrected
oracle, ownership guard and full precision loop need a new A5 run.

Host checks for the schema-2 correction reproduced the recorded small-shape
metrics, checked known FP8 rounding/saturation values and exercised both weight
formats and layer selection. Deterministic process fixtures reproduced the
old exit race and checked ownership rejection, bounded draining and preservation
of failed telemetry. Report checks excluded warmup and rejected invalid or
unmatched reservations. Ruff, mypy, SPDX, spelling, Markdown and both dry-run
entries passed. These checks cover CPU arithmetic and host control flow;
they do not qualify NPU execution or resource isolation on the target machine.

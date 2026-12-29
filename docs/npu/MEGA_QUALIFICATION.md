# A5 async Mega device qualification

## DeepGEMM 4A4F

Install the [A5 build](../../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
and run the standalone modules directly from the repository root on eight
available devices. Choose a fresh output directory for each run.

```bash
torchrun --standalone --nproc-per-node=8 -m tests.npu.mega_precision \
  --layers 1 --tokens 16 --iterations 1 --output results/dg-precision
torchrun --standalone --nproc-per-node=8 -m tests.npu.mega_performance \
  --layers 1 --tokens 4096 --capacity 4096 --output results/dg-perf
python -m tests.npu.mega_report results/dg-perf/result.json \
  --output results/dg-perf/summary.md
```

Both modules use 4A4F, H5120/I2304/E384/K6. `--tp` is the number of
A ranks per DP (1, 2 or 4). Capacity cannot exceed the built slot size.
The report checks the operator status, timing mode, complete timed rounds,
rank order and finite timings. It excludes preflight and warmup samples.
The caller manages device availability for standalone runs.

The harness uses one slot and disables dynamic merging to keep one FFN call
per DP on each F. The reference includes the unweighted shared FP8 expert
and applies route weights before the second MXFP8 quantization. Event
times include peer waits and exclude input packing and CPU checks.

## Legacy CANN qualification

The following commands, geometry and results apply to upstream `b5454a3a`.
The DeepGEMM framework connector is pending.

Device-test follow-up to [PR #603](https://github.com/vllm-project/afd-plugin/pull/603).
The standalone harness exercises the bundled `afd_async_atten_send`,
`afd_async_mega_ffn` and `afd_async_atten_recv`. Model cases exercise
`CAMAsyncMegaAFDConnector`. Four-operator Async CAM tests remain separate.

## Files and placement

| Location | Purpose |
| --- | --- |
| `tests/npu/mega_precision.py` | Three-operator numerical acceptance |
| `tests/npu/mega_performance.py` | Precision preflight, warmup and device timings |
| `tests/npu/mega_common.py` | Window, layer banks, role launches and reports |
| `tests/npu/mega_reference.py` | Independent CPU weight decoding and expert arithmetic |
| `tests/npu/mega_device_guard.py` | Reservation locks, monitoring, timeout and invalidation |
| `tests/npu/mega_report.py` | Regenerate standalone timing tables from formal rounds |
| `tests/npu/test_mega_harness.py` | CPU-only checks for CLI, guard, report and optional-torch reference |
| `tests/e2e/models/deepseek_v4_flash/mega_cases.py` | Mega-only deployments and acceptance phases |
| `tests/e2e/models/deepseek_v4_flash/test_mega_npu.py` | Opt-in entries using the existing Case runner |

Operator tests follow the placement of `afd_async_precision.py` and
`afd_async_performance.py`. Model tests reuse service lifecycle, MRV2 evidence
and GSM8K evaluation. Shared E2E declarations recognize Mega's launch order,
`async_dp` and asynchronous Attention DBO layouts. The
[Mega drain protocol](../design/module/connector_contracts.md#ascend-950-async-mega-shutdown)
is specific to the three-operator connector.

## Environment and shared-machine reservation

Use the [pinned Ascend stack](../installation.md#ascend-npu-installation)
and the [A5 build](CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#build-and-operator-dependencies)
containing all three operators.
Standalone tests import the packaged runtime directly; external UMDK,
ops-transformer and model weights are unnecessary. E2E needs the native
DeepSeek-V4-Flash checkpoint. Run from the repository root with fresh output
directories. `--dry-run` and collection need no NPU.

Agree an exclusive time window with other users. Reserve the **whole shared
communication domain**, including idle cards, to exclude fabric contention.
`--devices` selects active physical cards; `--reserve` lists all reserved cards.
Slurm is unnecessary. Model E2E runs require the reservation launcher.

The launcher takes sorted per-card `flock` locks, checks idle state, then polls
`npu-smi` throughout execution. It records ownership by the run marker and
`/proc/PID/stat` start time before and after inventory queries. Previously
verified workers may disappear during a query; their stale device records are
recognized for a bounded grace period. PID reuse, unknown PIDs, unreadable
identities, failed telemetry, timeout or leftover workers invalidate the run.
After command exit, `--drain-timeout` (default 30 seconds) allows owned workers
and stale device records to disappear. Success requires an empty final device
inventory and no live owned workers. It terminates only this run's
process group and marked descendants. Commands, inventories, reservation ID
and status are recorded. **Both reservation and inner test reports must pass.**

All users must share the same lock directory/mount. An administrator can
provide a group-writable directory through `--lock-dir`; the default is
`/tmp/afd-npu-reservations`. The directory PIDs under `--proc-root` must match
`npu-smi`. Use the host PID namespace, or mount host `/proc` read-only at
`/host/proc` and pass `--proc-root /host/proc`; the container user must be able
to read worker identities and run markers there. A private container's ordinary
`/proc` cannot provide missing host PIDs. No process-name whitelist is used.
Failed samples, PID classifications and known start times are saved in
`inventory.jsonl` and `reservation.json:last_snapshot`. Unknown inventories
fail closed. Locks are
cooperative and periodic sampling can miss short jobs, so the agreed exclusive
reservation remains necessary. Keep invalid results; do not silently retry or
select the fastest samples.

For the older CANN standalone commands and numerical contract, see the
[qualification guide at `b5454a3a`](https://github.com/vllm-project/afd-plugin/blob/b5454a3a36349a5e0b781eea2f7fc7fd1e6cff93/docs/npu/MEGA_QUALIFICATION.md#standalone-precision).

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

# CAM V2 timestamp Poll on Ascend 950

The receiving AIV packs per-expert counts into ordered 112-byte records with a SIMT warp. Poll records the first observation time for each window. The device Scheduler selects the next transaction. Use a fresh results directory, an arm name such as simt, and the same CANN version, owner and input for every build. Each build must export the timestamp Poll and the reference Scheduler.

## Measuring

Choose four or eight free devices numbered from zero. Set the device list, AFD extension
file, op API library, OPP root and a fresh results directory for each build.
For each configuration run the following from the repository root. Use a unique
ASCII session identifier of at most 32 characters. Keep the raw profiler logs.

```bash
set -euo pipefail
export EP_HCCL_NET_LAYER=1 AFD_CAM_V2_A5_ROLE_WINDOWS=1 GLOO_SOCKET_IFNAME=lo
export ASCEND_RT_VISIBLE_DEVICES="$cards"
export ASCEND_CUSTOM_OPP_PATH="$vendor"
export AFD_CAM_V2_OPAPI_LIB_PATH="$vendor/op_api/lib/libafd_async_opapi_v2.so"
dir="$results/$arm"
mkdir -p "$dir/prof"
cmd=(python3 -B -m torch.distributed.run --standalone "--nproc-per-node=$world"
     tests/e2e/operators/cam_v2_poll_performance.py --extension "$extension"
     --session "mq-$$-$arm" --warmup 20 --samples 100)
printf -v application '%q ' "${cmd[@]}"
rc=0
msprof --task-time=l0 --ai-core=on --output="$dir/raw" --application="$application" \
    > "$dir/torchrun.log" 2>&1 || rc=$?
echo "$rc" > "$dir/exit.rc"
test "$rc" = 0
i=0
while IFS= read -r -d '' csv; do
    cp "$csv" "$dir/prof/op_summary_$((++i)).csv"
done < <(find "$dir/raw" -name 'op_summary*.csv' -type f -print0)
```

After collecting each build on the same device group, run

```bash
python3 tests/e2e/operators/summarize_cam_v2_poll_performance.py "$results" "$world" simt
```

Each A sends BF16 rows with H=4096, K=6, unit weights, and 256 active experts on F.
Tokens are striped across F. Hot routes touch the same six local experts. Spread routes
rotate the six experts with a source-specific offset. Both use DA window 0 and two
alternating layer IDs. The fixture checks Ready before calling timestamp Poll, then
issues Scheduler, DR and CS on the same stream. It checks all 14 words of the packed
records, selection, timestamps, owner status and the CR output. The summary rejects
partial runs even if msprof returned success.

Read device durations in microseconds. Each stage reports the median across per-device
p50 or p95 values plus the rank range. The local column sums Poll, Scheduler and DR
for each sample before computing percentiles. The span column measures Poll start to
DR end including gaps. DS runs on other devices with separate clocks. Do not add its
percentiles to the F percentiles or treat any column as model latency.

## Reference Scheduler comparison

The baseline uses the device scheduler from `36159993f80b9508da46d5573bcc752a6cc2f247`.
The candidate validates the ordered Poll records and writes the selected
departures in parallel. It checks a conservative bound on expert padding
before attempting exact admission. If the bound is too large, it uses the
same per-expert calculation and candidate order as the baseline. The fast
path does not change the admission policy. Both versions publish the count
after all selected rows have been written.

On Ascend 950 with CANN 9.3, we changed only the reference Scheduler device
object out of 13 V2 objects. The extension, V2 op API library and inputs were
identical. For each topology, rebuild the V2 OPP with the baseline header
and with the current header. Run the current test script with each OPP, using
`arm=original` and `arm=fast` in the same results directory. Use a separate
results directory for each topology. The current script checks the departure
count and all seven words of each published entry against the route oracle.

~~~bash
python3 tests/e2e/operators/summarize_cam_v2_poll_performance.py "$results" "$world" original fast
~~~

Each cell gives p50 / p95 in microseconds. There are 20 warmups and 100
measured tasks per rank and case. "Local" is the sum of the three device
tasks. "Span" includes time between them. Both start after Ready.

| Devices | Tokens/A | Routes | Scheduler original | Scheduler fast | Local original | Local fast | Span original | Span fast |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 4 | 32 | hot | 17.78 / 18.13 | 8.61 / 8.98 | 56.52 / 57.81 | 47.30 / 48.67 | 74.90 / 80.28 | 77.79 / 85.56 |
| 4 | 32 | spread | 227.03 / 228.28 | 28.39 / 28.75 | 276.29 / 278.34 | 77.49 / 78.99 | 279.15 / 283.53 | 83.95 / 89.10 |
| 4 | 512 | hot | 17.84 / 18.24 | 8.66 / 8.95 | 61.43 / 62.83 | 52.30 / 53.77 | 78.63 / 83.47 | 81.85 / 87.44 |
| 4 | 512 | spread | 303.42 / 304.00 | 35.91 / 36.23 | 355.42 / 356.92 | 87.93 / 89.07 | 357.64 / 362.72 | 91.11 / 95.88 |
| 8 | 32 | hot | 31.84 / 32.28 | 10.52 / 10.87 | 77.99 / 79.47 | 56.71 / 57.88 | 81.29 / 85.02 | 80.73 / 87.85 |
| 8 | 32 | spread | 228.06 / 229.26 | 29.80 / 30.12 | 282.16 / 284.70 | 84.17 / 85.45 | 283.04 / 286.98 | 85.53 / 93.95 |
| 8 | 512 | hot | 31.95 / 32.40 | 10.55 / 10.88 | 83.03 / 84.44 | 61.65 / 62.92 | 86.70 / 90.60 | 85.35 / 93.50 |
| 8 | 512 | spread | 304.43 / 304.94 | 37.30 / 37.63 | 362.89 / 364.26 | 95.69 / 96.97 | 363.07 / 364.54 | 96.05 / 101.96 |

Spread routes show the largest reduction. With four devices and hot routes,
the Scheduler used less device time but the measured span increased slightly.
For example, at 32 tokens/A the median span increased from 74.90 to 77.79 µs.
Do not infer a uniform service-level improvement from device task durations.

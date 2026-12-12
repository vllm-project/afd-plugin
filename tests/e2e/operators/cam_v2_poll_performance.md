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

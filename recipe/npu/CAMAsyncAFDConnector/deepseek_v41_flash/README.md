# DeepSeek V4.1 Flash prefill with Ascend 950 CAM V2

Choose either PA-only below or [split PA and DA with a shared FFN](#split-pa-and-da-with-a-shared-ffn).
Both layouts use eight devices. The split layout assigns two of the four
Attention devices to decode.

The PA-only layout uses four Attention NPUs (two data-parallel replicas with
two prefill context ranks each) and four expert-parallel FFN NPUs. All services
use TP1 and eager ModelRunnerV2. Only PA enables dual batch overlap
(DBO). The two microbatches share the same single-stream FFN service.
Use the text-only V4.1 checkpoint with 5,120 hidden channels, 384 routed
experts, top-6 routing and MXFP4 expert weights. This example excludes
speculative decoding, prefix caching, multimodal inputs and graph capture.

Use DP2/PCP2/TP1 for PA-only. The V4.1 PA DP4/PCP1 layout with one
rank per DP has returned early EOS on staggered multi-token requests, even
with DBO off. The V2 native PA path rejects that layout at startup. This
restriction is specific to V4.1. Both peers must use the default
`ffn_compute_backend="native"`. Even with DBO disabled, PA replay with
PCP > 1 or multiple TP1 DPs requires CPU-offloaded, DP-shared Engram tables
with `embedding_across_dp` disabled. This includes DP2/PCP1/TP1. Preflight
applies the check across nodes because it cannot yet determine which DPs
share a host. Private tables can require synchronized token counts that
independently scheduled DPs do not provide.

## Before starting

Install the [pinned vLLM and vLLM-Ascend pair](../../../../docs/installation.md#ascend-npu-installation)
and run the [V4.1 Attention import check](../../../../docs/installation.md#environment)
in the worker environment. The workers check the installed source revisions.
For local wheels, set `AFD_ASYNC_VLLM_WHEEL_SHA256` and
`AFD_ASYNC_VLLM_ASCEND_WHEEL_SHA256` to the digests of the corresponding
pinned builds. For the layered FFN operators set `AFD_CANN_MX_SRC` to the
[matching CANN 9.2 AscendC sources](../../../../csrc/npu/ascend_kernels/SOURCE_NOTES.md)
for the main vendor and the wheel, using a CANN 9.3 compiler and runtime.
With `CANN_92_ROOT` set to the CANN 9.2 installation root that contains
`opp`, export this before following the build instructions.

```bash
export AFD_CANN_MX_SRC="${CANN_92_ROOT:?}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc"
test -f "$AFD_CANN_MX_SRC/grouped_matmul/op_kernel/grouped_matmul_apt.cpp" || exit 1
```

Build and load the [V2 wheel and OPP](../../../../csrc/npu/README.md#optional-ascend-950-cam-operator-v2)
from one revision. Use the same installation and V2 library on all ranks.
Provide a working HCCL interface and enough shared host memory for both
Engram tables (about 189 GiB per Attention service on the FP8 checkpoint, plus runtime
headroom). In a container, check the shared memory mount as well as the
host memory limit.

Run the following in **both** Bash terminals from the project root. Set
`MODEL_PATH` to the checkpoint directory before running the commands.

```bash
set -o pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the V4.1 Flash checkpoint}"
: "${AFD_CAM_V2_OPAPI_LIB_PATH:?Load the CAM V2 OPP first}"
test -r "$AFD_CAM_V2_OPAPI_LIB_PATH" || exit 1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_PLUGINS=ascend,ascend_model,afd,ascend_kv_connector
export AFD_FORCE_SPAWN_MULTIPROCESSING=1 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TASK_QUEUE_ENABLE=1
unset ASCEND_LAUNCH_BLOCKING AFD_FORCE_BALANCED_TOPK_IDS BATCH_SIZE_FACTOR
python -c 'from afd_plugin.compat.npu.afd_async_mxfp_stack import check_afd_async_mxfp_stack; print(check_afd_async_mxfp_stack())' || exit 1
bind=false
log_dir=$(mktemp -d)
echo "Service logs in $log_dir"
common=(
    --served-model-name dsv41-flash --host 127.0.0.1 --api-server-count 1
    --data-parallel-address 127.0.0.1 --shutdown-timeout 120
    --tensor-parallel-size 1 --pipeline-parallel-size 1 --decode-context-parallel-size 1
    --enable-expert-parallel --tokenizer-mode deepseek_v41 --quantization deepseek_v4_fp8
    --dtype bfloat16 --enforce-eager --no-async-scheduling --swa-bounded-replay
    --max-model-len 16384 --enable-chunked-prefill --no-enable-prefix-caching
    --block-size 128
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true,"embedding_across_dp":false}'
    --limit-mm-per-prompt '{"image":0}'
)
afd_config() {
    printf '{"enable_cpu_binding":%s,"enable_flashcomm1":false,"enable_fused_mc2":0,
      "multistream_dsv4_dsa_overlap":false,"afd":{"role":"%s","async":true,
      "connector":"CAMAsyncAFDConnector","host":"127.0.0.1","port":12499,
      "num_attention_ranks":4,"num_ffn_ranks":4,"compute_gate_on_attention":true,
      "connector_extra_config":{"dynamicQuant":0,"attention_topology":"pa",
      "cam_v2_pd_role":"%s","attn_ranks_per_dp":2,"hccl_buffer_size":2048,
      "registration_timeout_s":2400}}}' "$bind" "$1" "$2"
}
```

## CPU placement and thread reuse

DBO reuses two host threads per Attention worker, one for each stage.
They start on the first split forward. Each step gets fresh contexts and
input metadata. A step below threshold uses the ordinary forward even if
the threads already exist. With DBO off no stage threads are created.
Thread reuse keeps thread-local caches warm. It does not pin a thread to
a CPU or change any FFN worker affinity.

Choose **one** placement policy for both services. Keep it unchanged when
comparing DBO settings.

- Leave `bind=false` to inherit the launcher's allowed CPUs. This is also
  the setting for external worker placement.
- For the manual benchmark policy, run `npu-smi info -t topo` and intersect
  each NPU's local CPU range with the CPUs granted to the job. Assign each
  of the eight workers eight distinct logical CPUs, using disjoint subsets
  where NPUs share a NUMA node. Use a launcher cpuset or the example below
  **after startup and before warmup**. If the allocation is smaller, record
  the actual masks and use them for both runs.
- For platform-managed placement, set `bind=true` in both terminals before
  launch. This sets the top-level `enable_cpu_binding` option in
  `--additional-config`. Check the platform policy first. Some versions also
  manage system polling threads. Use external placement on shared hosts.

For manual placement, get each worker PID from your own launch logs and
match it to its physical NPU. Use the same PID namespace as the worker.
Set `worker_pid` and `cpus` for that worker only. Repeat for all eight.

```bash
: "${worker_pid:?Set the verified worker PID}" "${cpus:?Set its local CPU list}"
taskset --all-tasks --cpu-list --pid "$cpus" "$worker_pid" || exit 1
grep -h '^Cpus_allowed_list:' /proc/"$worker_pid"/task/*/status | sort | uniq -c
```

Repeat the readback after warmup and during measurement. Check all threads,
including the two DBO threads, against the assignment. For platform-managed
placement, inspect the worker logs for binding failures and verify the main
and auxiliary thread masks separately.

## Start the services

Start FFN in terminal 1 and then Attention in terminal 2. FFN waits for its
peers during registration, so start both services before checking readiness.

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8001 --data-parallel-rpc-port 18101 --gpu-memory-utilization 0.85 \
    --data-parallel-size 4 --data-parallel-size-local 4 --prefill-context-parallel-size 1 \
    --enable-ep-weight-filter --no-enable-dbo --max-num-seqs 1 --max-num-batched-tokens 1024 \
    --additional-config "$(afd_config ffn shared_ffn)" 2>&1 | tee "$log_dir/ffn.log"
```

Start with DBO disabled. Choose one `overlap` setting for each run. Restart
both services between configurations so that all ranks start with fresh
window generations. Within one launch, the threshold applies separately
to each forward. A long prompt can still run in small chunks.

```bash
overlap=(--no-enable-dbo)
# Exercise two microbatches even on small inputs.
# overlap=(--enable-dbo --dbo-prefill-token-threshold 8 --dbo-decode-token-threshold 2)
# Example threshold for a larger per-DP budget. Tune it for your workload.
# overlap=(--enable-dbo --dbo-prefill-token-threshold 4608 --dbo-decode-token-threshold 2)
budget=4096
max_seqs=2
force_eplb=false
attention_cfg=$(afd_config attention pa | python -c '
import json, sys
config = json.load(sys.stdin)
config["enable_force_eplb"] = json.loads(sys.argv[1])
print(json.dumps(config))
' "$force_eplb")
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8000 --data-parallel-rpc-port 18100 --gpu-memory-utilization 0.85 \
    --data-parallel-size 2 --data-parallel-size-local 2 --prefill-context-parallel-size 2 \
    "${overlap[@]}" --max-num-seqs "$max_seqs" --max-num-batched-tokens "$budget" \
    --long-prefill-token-threshold "$budget" --additional-config "$attention_cfg" \
    2>&1 | tee "$log_dir/attention.log"
```

With PCP2, a balanced 4,096-token step on one DP gives each Attention
rank about 2,048 tokens. A threshold of 4,608 therefore keeps this step
intact. To compare longer steps, set `--max-model-len 33024` in both
terminals, then use `budget=32768` and `max_seqs=10` on Attention.
For TP1, 32,768 is also the maximum configured budget. PCP groups the
members of a DP but does not multiply the source window capacity.
Check KV cache and host memory headroom before increasing the budget.
Compare DBO settings at the same budget and concurrency.

After at least two split steps, look for `CAM V2 PA DBO threads started`
and `reused` in the Attention log. The same two thread IDs should appear
for a given worker PID. At shutdown check for `closed` with the same IDs.
A DP that only runs short steps may never create these threads.

If a stage fails or times out, the worker wakes its peer and allows up to
one additional second for both stage threads to exit. If they drain, the
original error propagates. Otherwise the worker exits with status 70 to
avoid releasing resources still in use. Restart the affected A/F worker
group. Normal shutdown still drains in-flight work.

## Split PA and DA with a shared FFN

Use three terminals on one host. In each terminal set up the common
environment and `common` array from [Before starting](#before-starting).
Use the function below in place of `afd_config`. This example uses
MooncakeHybridConnector for KV transfer. Install Mooncake and set the
HCCL and Gloo interfaces to the host's reachable interface. Leave
`P2_V41_DBO` unset. The two PA workers share a pair of CPU Engram tables.
DA shares its own pair. Allow about 378 GiB of shared memory for these
tables plus space for worker IPC and other allocations. A large host RAM
limit alone does not increase the container's `/dev/shm` limit.
The single-container run used `--shm-size=530g`. Host RSS plus shared
memory peaked near 413 GiB, excluding additional file cache.

Start PA at `--gpu-memory-utilization 0.80` and keep DA and FFN at 0.85.
To exercise 32K prompts, set `--max-model-len 33024`
in `common` for all services, use `pa_comm_round_tokens=32768` on all
peers and set PA to `--max-num-batched-tokens 32768`. Keep
`--long-prefill-token-threshold 4096` on PA and leave the DA limits
unchanged. The 4,096 cap applies to each request per step. A 32K prompt
spans several steps, and the scheduler can still batch up to 32K tokens
per PA worker. Use the PA sequence limit for the tested runtime.

- With torch 2.10.0 and Ascend rebuilt from `7dcdb690`, use
  `--max-num-seqs 10`. Raising the per-request cap to 32K led to early
  EOS on one 5,120-token raw copy prompt in a 20-request batch.
- For comparison on the torch 2.13.0 image with its `1b11e4f57`
  extension, `--max-num-seqs 8` avoided early EOS on concurrent
  128-token copy prompts seen with ten sequences. A longer raw prompt
  still ended early on a repeat run.

For chat traffic use the checkpoint's chat template. Repeated raw copy
prompts can end early even in native runs with AFD and DBO disabled.
Keep the raw checks when comparing configurations.

In the [950DT stress runs](../../../../docs/support.md#tested-runtime-matrix)
PA reserved about 50 GiB per card for KV. The rebuilt stack had about
5 GiB of free HBM at the highest sampled PA usage with DBO enabled.
At 0.85 the minimum sampled free space varied from about 0.8 to 3.1 GiB
across the two runtime builds.
At the vLLM default of 0.92 one card had only 32 MiB left and the allocator
retried allocations. Check device memory separately from host Engram use.
Recheck HBM when disabling PA DBO. With the same 32K budget, one unsplit
run at 0.80 left only 9 MiB on one PA device. Lower the PA utilization
or token budget before repeating a control run on a busy host.

On an Ascend 950DT with pairwise Layer 0 links, make all four Attention
devices visible to both services. HIXL discovers peer endpoints from
the visible set. Hiding the DA devices from PA or vice versa can cause
`EndpointMatcher` failures on the first KV read. The pinned Ascend CLI
narrows visibility when parsing `--device-ids`. The
[Attention launcher](serve_mixed_attention.py) applies vLLM's worker
assignment after parsing, preserving the common visible set. Only include
devices allocated to this deployment.

```bash
unset P2_V41_DBO
attention_launcher=recipe/npu/CAMAsyncAFDConnector/deepseek_v41_flash/serve_mixed_attention.py
export VLLM_HOST_IP="${HCCL_IF_IP:?Set HCCL_IF_IP to the host IPv4 address}"
export TP_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:?Set HCCL_SOCKET_IFNAME}"
mixed_config() {
    printf '{"enable_cpu_binding":false,"enable_flashcomm1":false,"enable_fused_mc2":0,
      "multistream_dsv4_dsa_overlap":false,"afd":{"role":"%s","async_dp":true,
      "connector":"CAMAsyncAFDConnector","host":"127.0.0.1","port":12499,
      "afd_process_group_timeout_s":1200,
      "num_attention_ranks":4,"num_ffn_ranks":4,"ffn_compute_backend":"native",
      "compute_gate_on_attention":true,"connector_extra_config":{"dynamicQuant":0,
      "cam_version":"v2","attention_topology":"mixed","num_pa_dps":2,
      "cam_v2_pd_role":"%s","attn_ranks_per_dp":1,"hccl_buffer_size":2048,
      "pa_comm_round_tokens":4096,"registration_timeout_s":2400}}}' "$1" "$2"
}
kv_config() {
    printf '{"kv_connector":"MooncakeHybridConnector","kv_role":"%s","kv_port":%s,
      "kv_connector_extra_config":{"prefill":{"dp_size":2,"tp_size":1},
      "decode":{"dp_size":2,"tp_size":1},"use_layerwise":false}}' "$1" "$2"
}
attn=(--data-parallel-size 2 --data-parallel-size-local 2
      --prefill-context-parallel-size 1)
```

Start the three services before waiting for health checks. FFN serves
both Attention groups. Only PA enables DBO. Use `--no-enable-dbo` in
place of PA's three DBO flags for the control run.

```bash
# Terminal 1, shared FFN EP4
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8001 --data-parallel-rpc-port 18101 --gpu-memory-utilization 0.85 --data-parallel-size 4 \
    --data-parallel-size-local 4 --prefill-context-parallel-size 1 \
    --enable-ep-weight-filter --no-enable-dbo --max-num-seqs 1 --max-num-batched-tokens 1024 \
    --additional-config "$(mixed_config ffn shared_ffn)" 2>&1 | tee "$log_dir/ffn.log"

# Terminal 2, PA DP2
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python "$attention_launcher" "$MODEL_PATH" "${common[@]}" "${attn[@]}" \
    --attention-device-ids 0 1 --port 8000 --data-parallel-rpc-port 18100 --gpu-memory-utilization 0.80 \
    --enable-dbo --dbo-prefill-token-threshold 8 --dbo-decode-token-threshold 2 \
    --max-num-seqs 4 --max-num-batched-tokens 4096 --long-prefill-token-threshold 4096 \
    --kv-transfer-config "$(kv_config kv_producer 32610)" \
    --additional-config "$(mixed_config attention pa)" 2>&1 | tee "$log_dir/pa.log"

# Terminal 3, DA DP2
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python "$attention_launcher" "$MODEL_PATH" "${common[@]}" "${attn[@]}" \
    --attention-device-ids 2 3 --port 8002 --data-parallel-rpc-port 18102 --gpu-memory-utilization 0.85 \
    --no-enable-dbo \
    --max-num-seqs 4 --max-num-batched-tokens 512 --long-prefill-token-threshold 512 \
    --kv-transfer-config "$(kv_config kv_consumer 32710)" \
    --additional-config "$(mixed_config attention da)" 2>&1 | tee "$log_dir/da.log"
```

Use the same frozen prompts as [the PA replay](#replay-the-same-token-ids).
In a client terminal set `driver`, `cases` and `RUN`, generate the cases
file and set `DA_LOG` to the path of terminal 3's `da.log` (INFO level).

```bash
curl -fsS http://127.0.0.1:8000/health || exit 1
curl -fsS http://127.0.0.1:8002/health || exit 1
: "${DA_LOG:?Set DA_LOG to the DA log path}"
for mode in copy stagger load; do
    python "$driver" --mode "$mode" --cases "$cases" --output "$RUN/pd-$mode.json" \
        --url http://127.0.0.1:8000 --decode-url http://127.0.0.1:8002 \
        --decode-log "$DA_LOG" || exit 1
done
```

For the 32K configuration, freeze a separate file. Only the two long
prompts change length. The four short prompts and all reference IDs stay
the same. Each copy round now sends 66,048 input tokens.

```bash
long_cases="$RUN/pd-32k-cases.json"
python "$driver" --mode freeze --model-path "$MODEL_PATH" --long-prompt-tokens 32768 \
    --cases "$long_cases" || exit 1
python "$driver" --mode copy --cases "$long_cases" --output "$RUN/pd-32k.json" \
    --url http://127.0.0.1:8000 --decode-url http://127.0.0.1:8002 \
    --decode-log "$DA_LOG" || exit 1
```

Check both producer engine IDs, nonempty KV block lists and a successful
KV transfer per request in the DA log. HTTP success and external KV hit
counters alone can mask a failed read. Verify the two stage thread IDs
per active PA worker in the PA log.
The client passes the full original prompt to DA. V4.1 may truncate PA's
input, so the continuation check uses DA's generated tokens.
Keep early EOS failures in the report. Inspect each
request's `ids`, `scores` and `finish_reason` separately from `kv_reads`.
After the last request, send SIGTERM to all three API servers together.
Check for eight owner releases and four drained FFN receivers. Inspect
the worker logs for shutdown timeouts and faults even if the API
processes exit with code zero.

## Replay the same token IDs

In a third terminal, use the same `MODEL_PATH` and the installed tokenizer.
Create the input file once and keep it for all comparisons. Use a new
`RUN` directory for each server restart. The script records the input
SHA-256, each request ID, prompt length, reference IDs and output IDs.

```bash
driver=tests/e2e/models/deepseek_v41_flash/cam_v2_pa.py
cases="$PWD/v41-frozen.json"
if ! test -f "$cases"; then
    python "$driver" --mode freeze --model-path "$MODEL_PATH" --cases "$cases" || exit 1
fi
RUN=$(mktemp -d)
echo "$RUN"
curl -fsS http://127.0.0.1:8000/health || exit 1
for i in warmup 1 2 3 4 5; do
    python "$driver" --mode load --cases "$cases" --output "$RUN/load-$i.json" || exit 1
done
for i in 1 2 3 4; do
    python "$driver" --mode copy --cases "$cases" --output "$RUN/copy-$i.json" || exit 1
done
python "$driver" --mode stagger --cases "$cases" --delays-ms 65,180,380,590 \
    --repeats 2 --output "$RUN/stagger.json" || exit 1
```

- **Request mix.** Ten concurrent prompts of 5,120 tokens on DP0 and ten
  of 1,536 tokens on DP1 request one token each. Check 20 responses and
  66,560 input tokens. Divide the input count by wall time from client
  submission through the last completion. Report the median of the five
  measured runs. Record the warmup separately because it can include JIT.
- **Correctness.** Each DP receives a 4,096-token request followed by two
  concurrent 128-token requests. Each prompt names one of two records.
  Verify all 96 generated IDs per round, 384 in total, against the frozen
  continuations with real routing. The prompts
  reproduce the public workload structure and use newly generated filler.
  The client exposes per-token log probabilities for same-input comparisons.
- **Staggered submissions.** Within each DP, submit B first and start A
  relative to B's submission, without waiting for B's response. Each delay
  runs on both DPs twice. Expect 32 requests, 320 matching output IDs and
  16 records in `submission_gaps` with both request IDs and requested and
  observed client timing in milliseconds. These are not device arrival times.
  Compare the `cases_sha256`, ordered prompt names, `ids` and `scores` of
  matching runs. Report first-token and later score differences separately.
  Identical greedy IDs do not imply equal log probabilities.
- **Shutdown.** Keep both terminal logs. After the last response, send
  SIGTERM to both API servers. Check both exit codes, eight distinct owner
  releases and no failed workers. Test in-flight shutdown separately with
  `--mode inflight` (one 15,360-token request) and record whether it completed
  before shutdown. A successful health check alone cannot validate draining.

## Measure throughput and test the threshold

For separate throughput runs, set `force_eplb=true` before building
`attention_cfg` to turn on the top-level Attention option
`enable_force_eplb`. Verify the expert ID histogram on each source
with a separate diagnostic sample immediately before DispatchSend.
Sample a real warmup request after the service is ready. The startup
profiling pass may also use synthetic IDs. The client cannot observe
the device histogram. Replay the load cases with the same CPU affinity and
worker policy. These runs check lengths and use synthetic routing, so
they cannot establish output accuracy.

```bash
RUN=$(mktemp -d)
for i in warmup 1 2 3 4 5; do
    python "$driver" --mode load --performance-only --cases "$cases" \
        --output "$RUN/load-$i.json" || exit 1
done
```

To exercise both paths in one service, restart with the 33,024 model limit,
`budget=32768`, `max_seqs=1`, `force_eplb=true` and threshold 4,608.

```bash
RUN=$(mktemp -d)
python "$driver" --mode switch --performance-only --cases "$cases" \
    --output "$RUN/switch.json" || exit 1
```

The client sends one prompt per DP at each of 128, 8,192, 512, 16,384,
1,024, 4,096, 2,048 and 32,768 tokens, in that order. It checks all 16
responses and lengths. Verify the execution path separately on each
Attention rank with a device trace of the prefill steps. For this model,
expect 40 DispatchSend calls for an unsplit step and 61 (21 layers with
two stages and 19 with one nonempty stage) for the 16,384- and 32,768-token
steps. Exclude warmup and record any chunking. The client timing alone
cannot establish which steps split.

## How the two stages share a window

The runner splits the scheduler batch into two parts before PCP partitioning.
Each part owns its state, Engram indices, local row counts and replay
metadata. Both ranks of a DP must publish the same generation and layer,
including a rank with no routed rows. Only real token rows contribute
expert routes. When bounded replay drops a stage across the entire PCP group,
the two microbatches keep their handoff order and the group skips the empty
send without advancing its communication sequence. A different DP can progress
independently.

When one stage yields, its peer can schedule the pending CombineRecv before
reusing the PA window. The result must be visible on the original caller's
compute stream. The FFN service still handles one complete transaction at
a time. The DBO flag admits interleaved execution. Actual overlap and its
throughput benefit depend on the workload and require a device trace.

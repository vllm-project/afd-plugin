# DeepSeek-V4-Flash on A5 with Async Mega

> **A5 operator migration**  The legacy CANN Async Mega service and its
> qualification commands apply to the upstream `b5454a3a` checkout. This branch
> removes that native ABI. This V4-Flash recipe still requires the legacy version.

Single-host, eight-NPU deployment using `CAMAsyncMegaAFDConnector` and the three
operators bundled in AFD. The primary example assigns four cards to Attention
DP4/TP1 and four to FFN EP4. Both roles use eager MRV2; Attention enables DBO,
while FFN uses the connector's single lane and shared communication window.

## Source and validation scope

The launch flags are adapted from `afdplugin-recipe` at
[`b6bd823`](https://gitcode.com/NovaX/afdplugin-recipe/tree/b6bd823), specifically
`a5_megamoe_recipe/run_megamoe_attention.sh`, `run_megamoe_ffn.sh` and
`a5_prefill_ttft/run.sh`.

| Evidence | Scope |
| --- | --- |
| [Historical 4A4F run](https://gitcode.com/NovaX/afdplugin-recipe/blob/b6bd823/a5_prefill_ttft/REPORT.md) | DP4/TP1, EP4, DBO, 16K batch-token budget, 64K context; 512/512 first-token requests. This predates the current bundled implementation and vLLM 0.34 migration. |
| [vLLM 0.34 run](https://gitcode.com/NovaX/afdplugin-recipe/blob/b6bd823/docs/results/vllm034-512-dbo16k-20261127/README.md) | 2A2F, DBO, 16K/64K, 512/512 first-token requests on CANN 9.2.1, using the site's `hccl_ub` launcher. |
| These eight-card examples | Launch configuration and host checks only. Repeat A5 validation on the current main baseline, including TP2/FlashComm1 and multi-token decode. |

The migration removes machine-specific source paths, automatic broad process
cleanup and the external UMDK vendor. It uses `async_dp`, explicit role RPC
ports and the current plugin-owned operators. CANN initialization stays with
the caller. The source repository does not include the `hccl_ub` wrapper;
retain the site's required HCCL setup when reproducing that environment.

## Prerequisites

- Eight free Ascend 950/A5 NPUs in one MTE supernode, Linux, Bash,
  util-linux `setsid`, `curl` and Python.
- The [pinned A5 runtime](../../../../docs/installation.md#ascend-npu-installation).
  Initialize CANN in the current shell. These eight-card launch templates
  have no hardware evidence on this pair. The
  [four-card results](../../../../docs/support.md#ascend-950dt-results)
  cover a different layout.
- Build both the native extension and OPP following the
  [Mega guide](../../../../docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md#build-and-operator-dependencies).
- Native DeepSeek-V4-Flash checkpoint with MXFP4 routed experts and BF16
  activations. These scripts let the checkpoint select quantization; they do
  not pass `--quantization ascend`. DSpark/speculative decoding and graph
  capture are outside these examples.

## Eight-card launch

Run from the AFD repository root after activating the installed runtime:

```bash
export MODEL_PATH=/models/DeepSeek-V4-Flash
export COMM_IP=192.0.2.10   # Replace with this machine's communication IP.
export NIC_NAME=eth0       # Replace with the interface owning COMM_IP.
export ATTN_DEVICES=0,1,2,3
export FFN_DEVICES=4,5,6,7
export LOG_DIR=/tmp/mega-4a4f-run1  # Must be fresh.
RECIPE=recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/prefill_decode_colocation

bash "$RECIPE/4a4f_eager_dbo_dp4tp1.sh" --dry-run
bash "$RECIPE/4a4f_eager_dbo_dp4tp1.sh"
```

The foreground supervisor submits Attention followed immediately by FFN,
waits for the Attention API, then remains attached. Waiting for Attention
health before submitting FFN would block communicator initialization.
Commands, role logs and PIDs are saved in `LOG_DIR`. Ctrl-C or
`kill -TERM $(cat "$LOG_DIR/supervisor.pid")` stops both owned process groups;
after `STOP_TIMEOUT`, remaining members receive KILL. Check `npu-smi` for
escaped worker processes before reusing cards. There is no global `pkill` or
cleanup of another run's processes.

| Setting | Default |
| --- | --- |
| Attention / FFN cards | `0,1,2,3` / `4,5,6,7` |
| Attention / FFN TP | `1` / `1`; Attention DP4 and FFN EP4 |
| `DBO` | `1`; Attention thresholds decode 2, prefill 8 |
| `MAX_MODEL_LEN` / `MAX_BATCHED_TOKENS` | `65536` / `16384` |
| `MAX_NUM_SEQS` / `MEMORY_UTILIZATION` | `16` / `0.7` |
| `FLASHCOMM1` | `0` on Attention; FFN always off |
| `ATTN_PORT` / `FFN_PORT` / `AFD_PORT` | `8200` / `8201` / `6457` |
| `ATTN_DP_RPC_PORT` / `FFN_DP_RPC_PORT` | `12401` / `12501` |
| `API_HOST` / `MODEL_NAME` | `127.0.0.1` / `dsv4` |
| `HCCL_BUFFSIZE` / `LCCL_BUFFER_SIZE` | `1024` / `512` MiB; Mega sizes its registered window from topology/capacity |
| `HCCL_NPU_SOCKET_PORT_RANGE` | `60000-61000`; coordinate with other jobs |
| `ENABLE_CPU_BINDING` | `true` |
| `STARTUP_TIMEOUT` / `STOP_TIMEOUT` | `1800` / `120` seconds |

For Attention DP2/TP2 plus FlashComm1 on the same eight cards, use a fresh log
directory and run `4a4f_eager_dbo_dp2tp2.sh`. This variant fixes Attention TP2
and FlashComm1=1; FFN stays EP4/TP1 with FlashComm1 off. Set `DBO=0` only for an
explicit control run. Environment variables above can override the defaults;
record changes to context, batch-token budget and memory allocation with results.

## Shared-machine performance runs

Agree an exclusive reservation for all eight cards and their shared
communication domain. Run the service and benchmark within that reservation.
The [reservation guard](../../../../docs/npu/MEGA_QUALIFICATION.md#environment-and-shared-machine-reservation)
can supervise this foreground recipe from a separate terminal:

```bash
python -m tests.npu.mega_device_guard \
  --devices 0,1,2,3,4,5,6,7 --reserve 0,1,2,3,4,5,6,7 \
  --reservation TEAM-RUN1 --output /tmp/mega-4a4f-reservation1 \
  --timeout-seconds 28800 -- bash "$RECIPE/4a4f_eager_dbo_dp4tp1.sh"
```

Use the same physical IDs in the guard and role variables. This service-only
command stays running until stopped: planned termination is not a passing
automated test. For a bounded acceptance run with a passing reservation report,
use the eight-card pytest cases in the qualification document.

## Readiness, decode smoke and prefill measurement

In another terminal, first check `/health`, then generate more than one token:

```bash
curl --fail-with-body --max-time 300 http://127.0.0.1:8200/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"Count from one to ten."}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

Inspect answer content, finish reason, continued service health and both role
logs; readiness alone does not verify decode or DBO execution. The automated
[Mega E2E matrix](../../../../docs/npu/MEGA_QUALIFICATION.md#model-e2e-matrix)
adds repeated concurrent answer checks, GSM8K, DBO evidence and TTFT measurement.
It starts its own service; stop this recipe before using the same cards.

For the recipe's frozen 512-request prefill workload, supply the JSONL file
from the original experiment and use a fresh result directory:

```bash
export DATASET=/datasets/subset512_strat.jsonl
mkdir -p /tmp/mega-4a4f-bench1
sha256sum "$DATASET" > /tmp/mega-4a4f-bench1/dataset.sha256
vllm bench serve --backend vllm --host 127.0.0.1 --port 8200 \
  --endpoint /v1/completions --model dsv4 --tokenizer "$MODEL_PATH" \
  --tokenizer-mode deepseek_v4 --trust-remote-code \
  --dataset-name custom --dataset-path "$DATASET" --skip-chat-template \
  --disable-shuffle --num-prompts 512 --custom-output-len 1 \
  --request-rate 3 --num-warmups 2 --seed 603 --temperature 0 \
  --extra-body '{"add_special_tokens":false}' \
  --percentile-metrics ttft,e2el --metric-percentiles 50,90,99 \
  --save-result --save-detailed --result-dir /tmp/mega-4a4f-bench1 \
  --result-filename benchmark.json
```

Require `completed=512` and `failed=0`, record dataset hash, commands, runtime
and plugin commits, and retain both role logs. Output length 1 measures TTFT;
it provides no multi-token decode accuracy evidence. Performance comparisons
also require clean reservation telemetry and matched workloads.

# DeepSeek V4.1 Flash on Ascend A5 with async Mega

> **Legacy CANN recipe**  These commands require the original connector at
> `b5454a3a`. This branch provides [standalone DeepGEMM operators](../../../../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
> while the framework port is pending.

This example uses one A5 node with eight NPUs. Attention uses devices 0–3
with DP2, prefill CP2 and two DBO microbatches. FFN uses devices 4–7 with
EP4 and a single execution stream. Each Attention DP has two PCP ranks, so
both roles set `attn_ranks_per_dp=2`.

This eight-card template targets the [pinned A5 stack](../../../../docs/installation.md#ascend-npu-installation)
and the native MXFP4 expert checkpoint. It has no device run on this pair.
Install the A5 operators and configure HCCL for the node before starting
the services. See the [Mega connector guide](../../../../docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md).

In both Bash terminals, set `MODEL_PATH` to the checkpoint directory and run:

```bash
common=(
    --served-model-name dsv41-flash --host 127.0.0.1 --api-server-count 1
    --data-parallel-address 127.0.0.1
    --tensor-parallel-size 1 --pipeline-parallel-size 1 --decode-context-parallel-size 1
    --enable-expert-parallel --tokenizer-mode deepseek_v41 --quantization deepseek_v4_fp8
    --dtype bfloat16 --enforce-eager --no-async-scheduling --swa-bounded-replay
    --max-model-len 16384 --enable-chunked-prefill --no-enable-prefix-caching
    --block-size 128 --gpu-memory-utilization 0.85
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
    --limit-mm-per-prompt '{"image":0}'
)
afd='{"enable_cpu_binding":false,"enable_flashcomm1":false,"enable_fused_mc2":0,
      "multistream_dsv4_dsa_overlap":false,"afd":{"role":"ROLE","async_dp":true,
      "connector":"CAMAsyncMegaAFDConnector","host":"127.0.0.1","port":12499,
      "num_attention_ranks":4,"num_ffn_ranks":4,"compute_gate_on_attention":true,
      "connector_extra_config":{"attn_ranks_per_dp":2}}}'
```

Start FFN in the first terminal:

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8001 --data-parallel-rpc-port 18101 \
    --data-parallel-size 4 --data-parallel-size-local 4 --prefill-context-parallel-size 1 \
    --enable-ep-weight-filter --no-enable-dbo --max-num-seqs 1 --max-num-batched-tokens 1024 \
    --additional-config "${afd/ROLE/ffn}"
```

Start Attention in the second terminal:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8000 --data-parallel-rpc-port 18100 \
    --data-parallel-size 2 --data-parallel-size-local 2 --prefill-context-parallel-size 2 \
    --enable-dbo --dbo-prefill-token-threshold 8 --dbo-decode-token-threshold 2 \
    --max-num-seqs 2 --max-num-batched-tokens 4096 --long-prefill-token-threshold 4096 \
    --additional-config "${afd/ROLE/attention}"
```

Once Attention is ready, send a text completion to its API:

```bash
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"dsv41-flash","prompt":"The capital of France is","max_tokens":1,"temperature":0}'
```

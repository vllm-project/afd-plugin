# DeepSeek V4.1 Flash on Ascend A5 with async Mega

This example uses one Ascend 950 node. Attention uses DP4CP1 on devices
0–3 with FlashMLA, Engram, bounded replay and two DBO microbatches.
FFN uses EP4 on devices 4–7 with one ordered stream per owner. Install the
[same build](../../../../csrc/npu/README.md#ascend-950-asynchronous-megamoe)
on both roles with `AFD_MAX_MBT=65536` for 32K per microbatch.

This eight-card template targets the [pinned A5 stack](../../../../docs/installation.md#ascend-npu-installation)
and the native MXFP4 expert checkpoint. The [online results](../../../../docs/support.md#deepseek-v41-flash-asyncmega-on-eight-950dt-devices)
cover a smaller runtime token budget and a different memory utilization.
Install the A5 operators and configure HCCL for the node before starting
the services. See the [Mega connector guide](../../../../docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md).
Keep the image's `DG_JIT_CACHE_DIR` search path on both roles. If you need
a separate writable cache, prepend its directory to the existing path.

In both Bash terminals, set `MODEL_PATH` to the checkpoint directory and run:

```bash
export VLLM_PLUGINS=ascend,afd VLLM_USE_V2_MODEL_RUNNER=1
export AFD_DG_MERGE_LIMIT=1 AFD_DG_COMBINE_TRANSPORT=urma
common=(
    --served-model-name dsv41-flash --host 127.0.0.1 --api-server-count 1
    --data-parallel-address 127.0.0.1
    --tensor-parallel-size 1 --pipeline-parallel-size 1 --decode-context-parallel-size 1
    --enable-expert-parallel --tokenizer-mode deepseek_v41 --quantization deepseek_v4_fp8
    --dtype bfloat16 --enforce-eager --swa-bounded-replay --language-model-only
    --max-model-len 32896 --enable-chunked-prefill --no-enable-prefix-caching
    --block-size 128 --gpu-memory-utilization 0.92
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
    --attention-backend FLASHMLA_MEGA_ATTN_DSV41 --sparse-indexer-topk-backend deep_select
)
afd='{"enable_cpu_binding":false,"enable_flashcomm1":false,"enable_fused_mc2":0,
      "multistream_dsv4_dsa_overlap":false,"afd":{"role":"ROLE","async_dp":true,
      "connector":"CAMAsyncMegaAFDConnector","host":"127.0.0.1","port":12499,
      "num_attention_ranks":4,"num_ffn_ranks":4,"compute_gate_on_attention":true,
      "connector_extra_config":{"attn_ranks_per_dp":1}}}'
```

Start FFN in the first terminal:

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8001 --data-parallel-rpc-port 18101 \
    --data-parallel-size 4 --data-parallel-size-local 4 --prefill-context-parallel-size 1 \
    --no-async-scheduling --enable-ep-weight-filter --no-enable-dbo --max-num-seqs 1 --max-num-batched-tokens 1024 \
    --additional-config "${afd/ROLE/ffn}"
```

Start Attention in the second terminal:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve "$MODEL_PATH" "${common[@]}" \
    --port 8000 --data-parallel-rpc-port 18100 \
    --data-parallel-size 4 --data-parallel-size-local 4 --prefill-context-parallel-size 1 \
    --enable-dbo --dbo-prefill-token-threshold 8 --dbo-decode-token-threshold 2 \
    --async-scheduling --async-scheduling-depth 2 --max-num-seqs 4 --max-num-batched-tokens 65536 \
    --additional-config "${afd/ROLE/attention}"
```

Keep these commands unchanged for accuracy. For a balanced benchmark only,
enable [synthetic routing](../../../../docs/configuration.md#synthetic-routing-on-ascend)
in the Attention configuration.

Once Attention is ready, send a text completion to its API:

```bash
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"dsv41-flash","prompt":"The capital of France is","max_tokens":1,"temperature":0}'
```

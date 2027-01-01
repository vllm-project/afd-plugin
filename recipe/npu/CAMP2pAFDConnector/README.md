# CAMP2pAFDConnector NPU Recipes

Launch templates for synchronous Ascend NPU serving over `CAMP2pAFDConnector`.
See [installation](../../../docs/installation.md#ascend-npu-installation) for
the pinned Ascend stack,
[CAM P2P connector user guide](../../../docs/npu/CAM_P2P_CONNECTOR_USER_GUIDE.md)
for topology, DBO, and `connector_extra_config` contracts, and
[950DT results](../../../docs/support.md#ascend-950dt-results) for hardware
evidence. For reproducible tested 4-card layouts, use the
[four-card 950DT E2E commands](../../../tests/e2e/README.md#four-card-ascend-950dt).

## Single-node `4A2F` graph and DBO template

This template uses six NPUs on one host. Replace `/path/to/model` and add any
model-specific vLLM options required by the checkpoint.

It uses native ModelRunnerV2 and loads both the Ascend and AFD plugins on each
role. Start FFN first, then start Attention in a second shell before waiting
for readiness. Each role needs its peer to complete initialization.

The FFN service uses devices `4,5`:

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 VLLM_PLUGINS=ascend,afd \
vllm serve /path/to/model \
  --host 127.0.0.1 \
  --port 8001 \
  --data-parallel-size 2 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --max-num-batched-tokens 16 \
  --max-num-seqs 16 \
  --compilation-config '{
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [16]
  }' \
  --enable-dbo \
  --dbo-decode-token-threshold 2 \
  --dbo-prefill-token-threshold 12 \
  --ubatch-size 2 \
  --additional-config '{
    "afd": {
      "role": "ffn",
      "connector": "CAMP2pAFDConnector",
      "host": "127.0.0.1",
      "port": 6239,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 2,
      "compute_gate_on_attention": false,
      "connector_extra_config": {
        "ffn_core_num": 8,
        "hccl_buffer_size": 2048,
        "quant_mode": 0
      }
    }
  }'
```

The Attention service uses devices `0,1,2,3`:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 VLLM_PLUGINS=ascend,afd \
vllm serve /path/to/model \
  --host 127.0.0.1 \
  --port 8000 \
  --data-parallel-size 4 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --max-num-batched-tokens 8 \
  --max-num-seqs 8 \
  --compilation-config '{
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [8]
  }' \
  --enable-dbo \
  --dbo-decode-token-threshold 2 \
  --dbo-prefill-token-threshold 12 \
  --ubatch-size 2 \
  --additional-config '{
    "afd": {
      "role": "attention",
      "connector": "CAMP2pAFDConnector",
      "host": "127.0.0.1",
      "port": 6239,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 2,
      "compute_gate_on_attention": false,
      "connector_extra_config": {
        "attn_core_num": 8,
        "hccl_buffer_size": 2048,
        "quant_mode": 0
      }
    }
  }'
```

## Single-node `4A4F` gate-on-Attention template (DeepSeek-V4, TP=1, unverified)

This unverified eight-card template uses synchronous CAMP2P, DeepSeek-V4, TP=1,
BF16 transport (`quant_mode: 0`), no DBO and no ubatching, four Attention ranks
on devices `0-3` and four FFN ranks on devices `4-7`.

Set `afd.compute_gate_on_attention` to `true` on **both** roles and leave the
connector-local `compute_gate_on_attention` key out of
`connector_extra_config`; that key is kept for backwards compatibility with
older configurations and does not control routing.

The FFN service uses devices `4,5,6,7` and starts first:

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 VLLM_PLUGINS=ascend,afd \
vllm serve /path/to/DeepSeek-V4 \
  --host 127.0.0.1 \
  --port 18010 \
  --data-parallel-size 4 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --enforce-eager \
  --max-model-len 9216 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 3072 \
  --additional-config '{
    "afd": {
      "role": "ffn",
      "connector": "CAMP2pAFDConnector",
      "host": "127.0.0.1",
      "port": 6239,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 4,
      "compute_gate_on_attention": true,
      "connector_extra_config": {
        "quant_mode": 0
      }
    }
  }'
```

The Attention service uses devices `0,1,2,3`:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 VLLM_PLUGINS=ascend,afd \
vllm serve /path/to/DeepSeek-V4 \
  --host 127.0.0.1 \
  --port 18000 \
  --data-parallel-size 4 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --enforce-eager \
  --max-model-len 9216 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 3072 \
  --additional-config '{
    "afd": {
      "role": "attention",
      "connector": "CAMP2pAFDConnector",
      "host": "127.0.0.1",
      "port": 6239,
      "num_attention_ranks": 4,
      "num_ffn_ranks": 4,
      "compute_gate_on_attention": true,
      "connector_extra_config": {
        "quant_mode": 0
      }
    }
  }'
```

Drop `--enforce-eager` and add
`--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [8, 16, 32, 64, 128]}'`
to run the same pair with ACL graphs. `compute_gate_on_attention=true` requires
`CAMP2pAFDConnector`, DeepSeek-V4 and TP 1. With DBO or ubatching it also
requires Attention DP > 1 and exactly two microbatches; any other combination
is rejected.

## Readiness and teardown

Check Attention at `/health` on its API port and send requests to its
`/v1/completions` endpoint. On shutdown, stop both services and check both
process groups, API and rendezvous ports and `npu-smi info` before reuse.
Report any forced worker exit separately from resource cleanup.

For CAM operator, HCCL, and device-memory failures, see the
[NPU troubleshooting guide](../../../docs/npu/TROUBLESHOOTING.md).

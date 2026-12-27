# DeepSeek-V4-Flash with DeepEPM2NAFDConnector

DeepSeek-V4-Flash recipes. The scripts, layouts, settings, multi-pod runs
and the decode-only benchmark are described once in the
[connector recipes README](../README.md); this page lists what is specific to
the model.

```text
prefill_decode_colocation/
├── 2a2f_eager_dp2tp1.sh   # eager, FFN DP2/TP1, Attention DP2/TP1
└── 2a2f_graph_dp2tp1.sh   # graph, FFN DP2/TP1, Attention DP2/TP1
```

## Defaults

| Setting | Value |
| --- | --- |
| `LAYOUT` | `2A2F`: FFN DP2 on GPUs 0,1, Attention DP2 on GPUs 2,3 |
| `--max-num-seqs` | 64 per Attention DP rank |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 4096 |
| `CUDAGRAPH_CAPTURE_SIZES` | 8,16,32,64 |
| Model flags (`SERVE_ARGS`) | `--tokenizer-mode deepseek_v4 --kv-cache-dtype fp8 --no-enable-prefix-caching` |
| FFN `--moe-backend` (`FFN_ARGS`) | `marlin` |
| Payload | BF16 (no `connector_extra_config`) |

The DeepEP M2N E2E cases
(`afd-dsv4-flash-deepep-m2n-faas-{eager,graph}-2a2f` in
[`tests/e2e`](../../../../tests/e2e/README.md#dsv4-flash-cuda-qualification))
run the same deployment with a smaller budget (8 sequences, 1024 batched
tokens and one 8-token graph) and on the experts kernel vLLM's `auto` picks.

## Notes

- Attention routes every layer, the Hash layers by token ID, and runs the
  shared experts. The FFN runs only the routed experts.
- The routed experts are MXFP4, about 137 GiB in total. With two FFN ranks
  each holds about 69 GiB, so 4 GPUs of 80 GB (H100) fit `2A2F` with little
  FFN memory to spare: each FFN GPU has about 75 GiB in use. The FFN count
  must divide the 256 experts.
- The FFN runs the experts and their SwiGLU clamp on vLLM's Marlin kernel.
  `FFN_ARGS="--moe-backend auto"` leaves the choice to vLLM: Humming on Hopper,
  which needs humming-kernels.

## Limitations

- Attention TP must be 1; `ATTN_TP=2` fails at startup.
- No DBO recipe: DeepSeek-V4 has not run with DBO over DeepEP M2N.
- See the connector guide for the full list of requirements.

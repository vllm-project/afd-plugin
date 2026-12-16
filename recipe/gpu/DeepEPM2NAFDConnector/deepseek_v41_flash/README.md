# DeepSeek-V4.1-Flash with DeepEPM2NAFDConnector

DeepSeek-V4.1-Flash recipes, text only. The scripts, layouts, settings,
multi-pod runs and the decode-only benchmark are described once in the
[connector recipes README](../README.md); this page lists what is specific to
the model.

```text
prefill_decode_colocation/
├── 2a4f_eager_dp2tp1.sh   # eager, FFN DP4/TP1, Attention DP2/TP1
└── 2a4f_graph_dp2tp1.sh   # graph, FFN DP4/TP1, Attention DP2/TP1
```

## Defaults

| Setting | Value |
| --- | --- |
| `LAYOUT` | `2A4F`: FFN DP4 on GPUs 0-3, Attention DP2 on GPUs 4,5 |
| `--max-num-seqs` | 64 per Attention DP rank |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 4096 |
| `CUDAGRAPH_CAPTURE_SIZES` | 8,16,32,64 |
| Model flags (`SERVE_ARGS`) | `--tokenizer-mode deepseek_v41 --language-model-only --no-swa-bounded-replay --no-enable-prefix-caching` |
| FFN `--moe-backend` (`FFN_ARGS`) | `marlin` |
| Payload | BF16 (no `connector_extra_config`) |

The DeepEP M2N E2E cases
(`afd-dsv41-flash-deepep-m2n-faas-{eager,graph}-2a4f` in
[`tests/e2e`](../../../../tests/e2e/README.md#dsv41-flash-cuda-qualification))
run the same deployment with a smaller budget: 8 sequences, 1024 batched
tokens and one 8-token graph.

## Notes

- Attention runs vLLM's own V4.1 model: attention, Engram, the router and
  the shared experts. The FFN runs only the routed experts.
- The routed experts are MXFP4, about 269 GiB in total. With four FFN ranks
  each holds about 67 GiB, so 6 GPUs of 80 GB (H100) fit `2A4F`. The FFN count
  must divide the 384 experts.
- Attention keeps the Engram tables (about 190 GiB) in host memory, shared by
  its DP ranks through `/dev/shm`: plan a memory-backed `/dev/shm` of at least
  200 GiB and a pod memory limit above it.
- Attention runs text only (`--language-model-only`), without SWA bounded
  replay; the AFD V4.1 Attention model rejects the rest.
- The FFN runs the experts and their SwiGLU clamp on vLLM's Marlin kernel.
- Use the DeepGEMM bundled in the vLLM wheel. An installed external
  `deep_gemm` takes precedence, and older builds fail V4.1's indexer during
  CUDA graph profiling.

## Limitations

- Attention TP must be 1; `ATTN_TP=2` fails at startup.
- No DBO, speculative decoding or image input.
- See the connector guide for the full list of requirements.

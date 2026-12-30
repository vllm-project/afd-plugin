# DeepSeek-V4.1-Flash with DeepEPM2NAFDConnector

DeepSeek-V4.1-Flash recipes, text only. The scripts, layouts, settings,
multi-pod runs and the decode-only benchmark are described once in the
[connector recipes README](../README.md); this page lists what is specific to
the model.

```text
prefill_decode_colocation/
├── 2a4f_eager_dp2tp1.sh          # eager, FFN DP4/TP1, Attention DP2/TP1
├── 2a4f_graph_dp2tp1.sh          # graph, FFN DP4/TP1, Attention DP2/TP1
└── 2a4f_graph_dspark_dp2tp1.sh   # graph + DSpark speculative decoding
```

## Defaults

| Setting | Value |
| --- | --- |
| `LAYOUT` | `2A4F`: FFN DP4 on GPUs 0-3, Attention DP2 on GPUs 4,5 |
| `--max-num-seqs` | 64 per Attention DP rank |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 4096 |
| `CUDAGRAPH_CAPTURE_SIZES` | 8,16,32,64; DSpark: 48,96,192,384 (8 to 64 requests of 6 tokens) |
| Model flags (`SERVE_ARGS`) | `--tokenizer-mode deepseek_v41 --language-model-only --no-swa-bounded-replay --no-enable-prefix-caching` |
| FFN `--moe-backend` (`FFN_ARGS`) | `marlin` |
| Payload | BF16 (no `connector_extra_config`) |

The DeepEP M2N E2E cases
(`afd-dsv41-flash-deepep-m2n-faas-{eager,graph}-2a4f` in
[`tests/e2e`](../../../../tests/e2e/README.md#dsv41-flash-cuda-qualification))
run the same deployment with a smaller budget (8 sequences, 1024 batched
tokens and one 8-token graph) and on the experts kernel vLLM's `auto` picks.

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
  `FFN_ARGS="--moe-backend auto"` leaves the choice to vLLM: Humming on Hopper,
  which needs humming-kernels.
- Use the DeepGEMM bundled in the vLLM wheel. An installed external
  `deep_gemm` takes precedence, and older builds fail V4.1's indexer during
  CUDA graph profiling.

## DSpark speculative decoding

`2a4f_graph_dspark_dp2tp1.sh` adds `--speculative-config '{"method":"dspark"}'`
on Attention: vLLM's drafter is the checkpoint's `mtp.*` stages (3 stages of
128 routed experts, 5 draft tokens per step). Each Attention rank holds the
whole drafter, about 8 GiB, and drafts on its own; its MXFP4 experts run on
Marlin (`--moe-backend marlin` on Attention). A verify step sends 6 tokens per
request through the FFN, so the CUDA graph sizes cover 8 to 64 requests. The
FFN gets no speculative config. Attention accepts only the drafter stored in
the target checkpoint: leave `model` out of the speculative config, and give
it the target's `--revision` if the target has one.

With vLLM 0.34.0, on `95c3d1f9` plus the DSpark change committed as `a6197d45`
(the same `afd_plugin/` tree and recipe script), H100 runs of this recipe at
1A4F and 2A4F scored 94% on 100 GSM8K questions and accepted 46-47% of drafted
tokens, as plain vLLM with DSpark does. They did not use the defaults above:
each Attention rank ran 128 sequences (`--max-num-seqs 128` and one more graph
size, 768), with prefix caching and a 256K context. The E2E case
`afd-dsv41-flash-deepep-m2n-faas-dspark-graph-2a4f` runs the same deployment
with the E2E budget (8 sequences, one 48-token graph) on the experts kernels
vLLM's `auto` picks, and checks that every Attention rank keeps a share of its
drafts
([`tests/e2e`](../../../../tests/e2e/README.md#dsv41-flash-cuda-qualification)).

## Limitations

- Attention TP must be 1; `ATTN_TP=2` fails at startup.
- The FFN runs on the standalone FFN service only; `FFN_LAUNCH=worker` fails at
  startup.
- No DBO or image input. Speculative decoding is DSpark only.
- See the connector guide for the full list of requirements.

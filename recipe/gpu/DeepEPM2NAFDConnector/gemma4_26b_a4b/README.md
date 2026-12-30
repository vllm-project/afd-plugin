# Gemma 4 26B-A4B with DeepEPM2NAFDConnector

Gemma 4 26B-A4B (BF16, text model) recipes. The scripts, layouts and settings
are described once in the [connector recipes README](../README.md); this page
lists what is specific to the model.

```text
prefill_decode_colocation/
├── 2a2f_eager_dp2tp1.sh       # eager, FFN DP2/TP1, Attention DP2/TP1
├── 2a2f_graph_dp2tp1.sh       # graph (+ MTP with MTP_MODEL_PATH), FFN DP2/TP1, Attention DP2/TP1
└── 2a2f_graph_dbo_dp2tp1.sh   # graph + DBO, FFN DP2/TP1, Attention DP2/TP1
```

## Defaults

| Setting | Value |
| --- | --- |
| `LAYOUT` | `2A2F`: FFN DP2 on GPUs 0,1, Attention DP2 on GPUs 2,3 |
| FFN | The standalone FFN service (`FFN_LAUNCH=faas`, the connector's default) |
| `--hf-overrides` | `{"architectures": ["Gemma4ForCausalLM"]}` on both roles, because the checkpoint names the multimodal class |
| `--max-num-seqs` | 64 per Attention DP rank |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 4096 |
| `CUDAGRAPH_CAPTURE_SIZES` | 8,16,32,64 |
| `MTP_MODEL_PATH` (graph recipe) | Unset. Set it to the MTP assistant, `google/gemma-4-26B-A4B-it-assistant`, to add MTP speculative decoding |
| `NUM_SPECULATIVE_TOKENS` (graph recipe with MTP) | 3 draft tokens per step; the graphs then hold 8 to 64 requests of 4 tokens (`CUDAGRAPH_CAPTURE_SIZES` 32,64,128,256) |
| Payload | BF16 (no `connector_extra_config`); the FFN runs vLLM's Triton experts |

The Gemma 4 E2E cases (`afd-deepep-m2n-faas-{eager,graph,graph-dbo,graph-mtp}-2a2f` in
[`tests/e2e`](../../../../tests/e2e/README.md)) use the same model flags with
the harness's batch and capture sizes.

## Notes

- 4 GPUs of 80 GB (H100) fit `2A2F`. Each FFN rank holds 64 of the 128
  experts (21.3 GiB), and each Attention rank holds the other weights
  (4.5 GiB).
- Validated with the FFN on the standalone service only; `FFN_LAUNCH=worker`
  is untested.
- With `MTP_MODEL_PATH` set, the graph recipe passes `--speculative-config`
  to Attention only: the assistant has no experts. It also passes
  `--attention-backend TRITON_ATTN`: with the assistant, vLLM's default H100
  backend allows only piecewise CUDA graphs, and AFD's Attention needs full
  decode graphs. Attention refuses DBO with MTP: in our check it was slower
  than MTP alone.

## Limitations

- Text model only, Attention TP1; see the connector guide for the full list of
  requirements.

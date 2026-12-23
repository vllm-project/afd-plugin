# Qwen3.5-122B-A10B-FP8 AFD Recipe (P2pNcclAFDConnector)

`prefill_decode_colocation/multipod_2a_2a_2f_graph.sh` runs text-only
Qwen3.5-122B-A10B-FP8 (`--language-model-only`) with `FULL_DECODE_ONLY` CUDA
graphs on `P2pNcclAFDConnector`. The recipe enables prefix caching with
`--enable-prefix-caching`. vLLM manages the recurrent-state checkpoints.

## Topology and launch

The default `LAYOUT=2A0F,2A0F,0A2F` deploys 4A2F across three 2-GPU pods
(Attention DP4 across pods 0–1, FFN DP2 on pod 2). Set `LAYOUT=4A2F` to run the
same 4A2F topology on a single 6-GPU host. The layout variables, ports, and
pod execution steps are documented in the
[colocation launcher README](../../common/README.md).

Single-node example:

```bash
export MODEL_PATH=/path/model_weights/Qwen3.5-122B-A10B-FP8
LAYOUT=4A2F \
  bash recipe/gpu/P2pNcclAFDConnector/qwen3_5_122b_a10b_fp8/prefill_decode_colocation/multipod_2a_2a_2f_graph.sh
```

## Limitations

- Text-only execution (`--language-model-only`); multimodal inputs are
  unsupported.
- Qwen3.5/Qwen3.6 GDN DBO is unsupported.
- See [supported configurations](../../../../docs/support.md) for current
  validation scope; FP8 quantization for Qwen3.5/Qwen3.6 has not been
  hardware-qualified in this repository.

# GLM-5.3 with DeepEPM2NAFDConnector

GLM-5.3 (`GlmMoeDsaForCausalLM`) recipes. The scripts, layouts, settings and
multi-pod runs are described once in the
[connector recipes README](../README.md); this page lists what is specific to
the model.

```text
prefill_decode_colocation/
├── 4a4f_eager_dp4tp1.sh             # MXFP4xFP8, eager, one 8-GPU node
├── 4a4f_graph_dp4tp1.sh             # MXFP4xFP8, graph, one 8-GPU node
├── 4a4f_graph_mtp_dp4tp1.sh         # MXFP4xFP8, graph, MTP on Attention
├── 4a4f_dbo_dp4tp1.sh               # MXFP4xFP8, DBO, MODE=graph (default) or eager
├── 4a4f_mtp_dbo_dp4tp1.sh           # MXFP4xFP8, MTP + DBO, MODE=graph (default) or eager
├── multipod_4a4f_4a4f_fp8_graph.sh  # block-128 FP8, graph, two 8-GPU pods
└── multipod_4a4f_4a4f_fp8_dbo.sh    # block-128 FP8, DBO, two 8-GPU pods
```

The native vLLM control on the same node is
[`baseline/glm_5_3/native_dp8.sh`](../../baseline/glm_5_3/native_dp8.sh).

## Checkpoints

| Checkpoint | Size | Routed experts on the FFN | Recipe |
| --- | --- | --- | --- |
| `RedHatAI/GLM-5.3-MXFP4xFP8` | 415 GB | MXFP4, FFN `--moe-backend marlin` (W4A16 Marlin), BF16 payload; about 96 GB per FFN rank at 4 ranks | `4a4f_*` |
| `zai-org/GLM-5.3` | 756 GB | block-128 FP8, FFN `--moe-backend deep_gemm`, FP8 payload; about 91 GB per FFN rank at 8 ranks | `multipod_4a4f_4a4f_fp8_graph.sh`, `multipod_4a4f_4a4f_fp8_dbo.sh` |

## Defaults

| Setting | All recipes |
| --- | --- |
| `--max-num-seqs` | 64 per Attention DP rank (128 in the DBO recipes) |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 8192 |
| `--kv-cache-dtype` | `fp8` (vLLM's `fp8_ds_mla` sparse MLA cache on Hopper) |
| `CUDAGRAPH_CAPTURE_SIZES` (graph) | 1,2,4,8,16,24,32,48,64 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | 3600 |

## Notes

- Attention owns the DSA attention, the indexer, the three dense layers and
  the shared expert; Attention ranks hold no routed experts
  (`--enable-ep-weight-filter`).
- FFN ranks load the FFN-only `AFDGlmMoeDsaRoutedExperts`: the routed experts
  and routers of the 75 MoE layers, with no embedding, LM head, norms or
  attention.
- The FFN runs the experts kernel vLLM builds for its `--moe-backend` (the
  recipes set it in `FFN_ARGS`). MXFP4 recipes use `marlin`: vLLM loads the
  compressed-tensors W4A8 experts with its MXFP4 method and repacks them for
  its W4A16 Marlin kernel, which runs BF16 activations, as native vLLM does on
  Hopper, where no MXFP4 MoE kernel takes the checkpoint's FP8 activations.
  Run the native control with the same `--moe-backend marlin`. The FP8
  recipes use `deep_gemm` (expert-major receive on Hopper).
- GPU evidence for these recipes predates the move of the FFN to vLLM's
  modular experts kernels; re-run the E2E harness before relying on them.
- SM100 (GB200): the FP8 payload needs DeepGEMM's fp32 or power-of-two fp32
  scales; with packed UE8M0 scales the FFN accepts only the BF16 payload, so
  run the FP8 checkpoint with the default BF16 payload there.
- The FP8 recipe needs DeepGEMM (see the connector guide). The MXFP4 recipes
  do not; leave vLLM's bundled DeepGEMM in place for the DSA indexer.
- `vllm/vllm-openai:v0.34.0` ships an `nvidia-nccl-cu13` wheel that
  afdEP-comm compiles against as is; export `AFDEP_NCCL_ROOT` and
  `LD_LIBRARY_PATH` to it as the connector recipes README shows. (The
  v0.32.0 image shipped 2.29.7, which lacks the NCCL GIN request API and
  needed `nvidia-nccl-cu13==2.30.7`.)

## Limitations

- Attention TP1 only: the native DSA layer reduces the MLP output inside the
  next layer's RMSNorm, so Attention TP > 1 is rejected.
- MTP (`4a4f_graph_mtp_dp4tp1.sh`) runs the native draft model on the
  Attention ranks; only the Attention role takes the speculative config.
- DBO (`4a4f_dbo_dp4tp1.sh`, `4a4f_mtp_dbo_dp4tp1.sh`,
  `multipod_4a4f_4a4f_fp8_dbo.sh`) micro-batches decode
  steps only, eager or with CUDA graphs: `--dbo-prefill-token-threshold` must
  stay above `--max-num-batched-tokens`, because micro-batched GLM prefill is
  not yet correct. With MTP, verification steps split on request boundaries,
  the decode threshold is raised to one request per micro-batch, and draft
  prefill runs on the draft's own attention builders (native vLLM 0.34,
  #61464).
- No P2P connector.

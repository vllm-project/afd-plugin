# GLM-5.3 with DeepEPM2NAFDConnector

GLM-5.3 (`GlmMoeDsaForCausalLM`) AFD recipes. Scripts, layouts, settings and
pod runs: [connector recipes README](../README.md).

```text
prefill_decode_colocation/            # MXFP4xFP8, 4A4F on one 8-GPU node
├── 4a4f_eager_dp4tp1.sh              # eager
├── 4a4f_graph_dp4tp1.sh              # graph
├── 4a4f_graph_mtp_dp4tp1.sh          # graph + MTP
├── 4a4f_dbo_dp4tp1.sh                # DBO, MODE=graph (default) or eager
└── 4a4f_mtp_dbo_dp4tp1.sh            # MTP + DBO, MODE=graph (default) or eager
prefill_decode_disaggregation/        # block-128 FP8, native prefill + AFD decode
```

Native control on the same node:
[`baseline/glm_5_3/native_dp8.sh`](../../baseline/glm_5_3/native_dp8.sh).
Multi-pod P/D: [`prefill_decode_disaggregation/`](prefill_decode_disaggregation/README.md).

## Checkpoints

| Checkpoint | Size | FFN `--moe-backend` (in `FFN_ARGS`) | Payload | Recipes |
| --- | --- | --- | --- | --- |
| `RedHatAI/GLM-5.3-MXFP4xFP8` | 415 GB | `humming`: W4A8 MXFP4 experts, `deepep_v2` wire, SM90, `humming-kernels` (in `vllm/vllm-openai`); `marlin` = W4A16, `standard` wire | FP8 (BF16 with `marlin`) | `4a4f_*`, ≈96 GB/FFN rank |
| `zai-org/GLM-5.3` | 756 GB | `deep_gemm`: block-FP8 experts, needs DeepGEMM | FP8 | [`prefill_decode_disaggregation/`](prefill_decode_disaggregation/README.md) |

The payload follows the FFN kernel; the connector's `payload_format` is ignored.
Run the native control with the same `--moe-backend`.

## Defaults (`4a4f_*`)

| Setting | Value |
| --- | --- |
| `--max-num-seqs` per Attention DP rank | 64 (128 in `4a4f_dbo_dp4tp1.sh`) |
| `--max-num-batched-tokens` / `--max-model-len` | 4096 / 8192 |
| `--kv-cache-dtype` | `fp8` (`fp8_ds_mla` on Hopper) |
| `CUDAGRAPH_CAPTURE_SIZES` | `1,2,4,8,16,24,32,48,64` (+`96,128` with DBO); MTP: `4,8,16,32,64,96,128,192,256` (tokens = requests × 4) |
| MTP | `NUM_SPECULATIVE_TOKENS` (3), Attention only |
| DBO | decode steps only: `--dbo-prefill-token-threshold` > `--max-num-batched-tokens` |
| `VLLM_ENGINE_READY_TIMEOUT_S` | 3600 |

## Roles

- **Attention:** DSA attention, indexer, 3 dense layers, shared expert, MTP
  draft; no routed experts (`--enable-ep-weight-filter`).
- **FFN:** `AFDGlmMoeDsaRoutedExperts` (routed experts and routers of the 75
  MoE layers) on the
  [standalone FFN service](../../../../docs/gpu/STANDALONE_FFN_SERVICE.md)
  only (`FFN_LAUNCH=faas`); `FFN_LAUNCH=worker` is rejected. The service drops
  Attention's request shaping and `--api-server-count`.
- **Runtime:** `vllm/vllm-openai:v0.34.0`; build afdEP-comm against its
  `nvidia-nccl-cu13` wheel (`AFDEP_NCCL_ROOT`, `LD_LIBRARY_PATH`, see the
  connector README). Keep vLLM's bundled DeepGEMM for the DSA indexer.
- **HiSparse:** Attention role only in the `4a4f_*` recipes, with or without
  DBO and MTP; the P/D recipes already give Attention a `--kv-transfer-config`
  for NixlConnector, and vLLM takes one per engine. Pass it through
  `ATTN_ARGS`, with an explicit KV cache size: on vLLM 0.34.0 the automatic
  KV cache sizing warmup fails with HiSparse.

  ```bash
  ATTN_ARGS='--kv-cache-memory-bytes=34359738368 --kv-transfer-config={"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":32}}'
  ```

## Limitations

- Attention TP1 only (the DSA layer reduces the MLP output in the next
  layer's RMSNorm).
- DBO splits decode steps only; micro-batched GLM prefill is not correct yet.
  With MTP, verification steps split on request boundaries (native vLLM 0.34,
  #61464).
- Not GPU-validated on Humming and the FFN service; the FP8 recipes are not
  validated on SM100. No P2P connector.

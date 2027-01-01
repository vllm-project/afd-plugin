# GLM-5.3 with DeepEPM2NAFDConnector

GLM-5.3 (`GlmMoeDsaForCausalLM`) is supported with `DeepEPM2NAFDConnector`,
including prefill/decode disaggregation with an AFD decode. The recipes are
multi-node and run the block-128 FP8 checkpoint `zai-org/GLM-5.3` (756 GB):

| Recipe | Deployment |
| --- | --- |
| [`multipod_pd_afd_fp8.sh`](prefill_decode_disaggregation/README.md) | 1 native prefill instance + AFD decode |
| [`multipod_pd_afd_mtp_fp8.sh`](prefill_decode_disaggregation/README.md#mtp) | The same with MTP |
| [`multipod_2p_afd_mtp_fp8.sh`](prefill_decode_disaggregation/README.md#two-prefill-instances) | 2 native prefill instances + 8-GPU AFD decode, MTP |

Native control without AFD:
[`baseline/glm_5_3/prefill_decode_disaggregation/`](../../baseline/glm_5_3/prefill_decode_disaggregation/README.md).

## Roles

- **Attention:** DSA attention, indexer, 3 dense layers, shared expert, MTP
  draft; no routed experts (`--enable-ep-weight-filter`).
- **FFN:** `AFDGlmMoeDsaRoutedExperts` (routed experts and routers of the 75
  MoE layers) on the
  [standalone FFN service](../../../../docs/gpu/STANDALONE_FFN_SERVICE.md)
  only (`FFN_LAUNCH=faas`, the default); `FFN_LAUNCH=worker` is rejected.
- **Experts kernel:** vLLM's `auto` picks DeepGEMM on SM90 and TRT-LLM on
  SM100; pass `--moe-backend` in `FFN_ARGS` to override it (modular kernels
  only). The payload follows the kernel, FP8 on SM90 and BF16 on SM100; the
  service's `/status` reports the `payload_format` in use.
- Use the [pinned GPU runtime](../../../../docs/installation.md#gpu-installation)
  and build afdEP-comm against its NCCL wheel. Follow the
  [connector prerequisites](../README.md#prerequisites) for `AFDEP_NCCL_ROOT`
  and `LD_LIBRARY_PATH`. Keep vLLM's bundled DeepGEMM for the DSA indexer.
  The [original recipes](https://github.com/vllm-project/afd-plugin/pull/761)
  targeted vLLM 0.34.0. These multi-pod layouts have no validation result on
  the current stack.
- **HiSparse:** Attention role only in the `4a4f_*` recipes, with or without
  DBO and MTP; the P/D recipes already give Attention a `--kv-transfer-config`
  for NixlConnector, and vLLM takes one per engine. Pass it through
  `ATTN_ARGS`, as in this example with an explicit KV cache size.

  ```bash
  ATTN_ARGS='--kv-cache-memory-bytes=34359738368 --kv-transfer-config={"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":32}}'
  ```

## Limitations

- Attention TP1 only (the DSA layer reduces the MLP output in the next
  layer's RMSNorm).
- DBO splits decode steps only; micro-batched GLM prefill is not correct yet.
  With MTP, verification steps split on request boundaries.

# DeepSeek-V2-Lite with DeepEPM2NAFDConnector

DeepSeek-V2-Lite (BF16) recipes. The scripts, layouts, settings, multi-pod
runs and the decode-only benchmark are described once in the
[connector recipes README](../README.md); this page lists what is specific to
the model.

```text
prefill_decode_colocation/
├── 2a2f_eager_dp2tp1.sh       # eager, FFN DP2/TP1, Attention DP2/TP1
├── 2a2f_graph_dp2tp1.sh       # graph, FFN DP2/TP1, Attention DP2/TP1
├── 2a2f_graph_dp2tp1_nccl.sh  # the same over the NCCL transport (SM80+)
├── 2a2f_graph_dbo_dp2tp1.sh   # graph + DBO, FFN DP2/TP1, Attention DP2/TP1
└── 2a2f_eager_dp1tp2.sh       # eager, FFN DP2/TP1, Attention DP1/TP2
prefill_decode_disaggregation/
├── 2p1a1f_eager_dbo.sh        # 2P1A1F, eager + DBO
└── 2p1a1f_graph_dbo.sh        # 2P1A1F, graph + DBO
```

The defaults and notes below are for the colocation recipes; see
[Prefill/decode disaggregation](#prefilldecode-disaggregation) for the 2P1A1F
recipes.

## Defaults

| Setting | Value |
| --- | --- |
| `LAYOUT` | `2A2F`: FFN DP2 on GPUs 0,1, Attention DP2 on GPUs 2,3 |
| `--max-num-seqs` | 64 per Attention DP rank |
| `--max-num-batched-tokens` | 4096 |
| `--max-model-len` | 4096 |
| `CUDAGRAPH_CAPTURE_SIZES` | 8,16,32,64 |
| Payload | BF16 (no `connector_extra_config`); the FFN runs vLLM's Triton experts |

These match the DeepSeek-V2-Lite DeepEP M2N E2E cases
(`test_deepseek_v2_lite_deepep_m2n` in
[`tests/e2e`](../../../../tests/e2e/README.md#deepep-m2n-scenarios));
`ATTN_TP=2` matches the Attention TP2 case.

`2a2f_graph_dp2tp1_nccl.sh` sets `connector_extra_config` to
`{"transport": "nccl"}`: the connector moves the rows with NCCL
point-to-point transfers only, with no afdEP-comm, so it runs on SM80 or
newer GPUs such as 4x L4 and needs no DeepEP install (see
[Transports](../../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#transports)).
It sets `FFN_LAUNCH=faas`, so the FFN runs on the standalone FFN service,
and matches the E2E case `afd-deepep-m2n-nccl-graph-2a2f`
(`test_deepseek_v2_lite_deepep_m2n_nccl`). It is a functional fallback: every
FFN rank receives every token.

## Notes

- Attention runs the gate, the router, the dense first layer and the two
  shared experts; the FFN runs only the routed experts. With two FFN ranks,
  FFN rank 0 owns routed experts 0-31 and FFN rank 1 owns 32-63.
- With Attention TP each TP rank routes and dispatches its slice of the
  tokens and runs the shared experts on that slice with replicated weights;
  the TP group all-gathers the result.

## Prefill/decode disaggregation

`prefill_decode_disaggregation/` holds the 2P1A1F recipes (`--max-num-seqs 64`,
`--max-num-batched-tokens 64`, graph capture size 64, DBO thresholds 2 and 12).
They run on the shared
[disaggregation launcher](../../common/README.md#prefilldecode-disaggregation),
which starts five processes on four GPUs.

| GPU | Process | Port |
| --- | --- | --- |
| 0, 1 | Prefill `vllm serve`, NIXL KV producer, no AFD | 18301, 18302 |
| 2 | Decode Attention `vllm serve`, NIXL KV consumer | 18303 |
| 3 | Decode FFN: the [standalone FFN service](../../../../docs/gpu/STANDALONE_FFN_SERVICE.md) (`FFN_LAUNCH=faas`, the default) or `vllm serve` (`FFN_LAUNCH=worker`) | 18304 |
| – | NIXL proxy (`tools/proxy_server.py`) | 18305 |

Only the decode Attention rank pulls KV, so the FFN takes no part in the
disaggregation: it pairs with that one Attention rank over the AFD port
`6269` (the service's `torchrun` world uses `6270`) and holds all 64 routed
experts. The prefill stage needs [NIXL](https://github.com/ai-dynamo/nixl),
which the `vllm/vllm-openai` image already includes. Run from the repository
root, and send traffic to the proxy once `afd_prefill0.log`,
`afd_prefill1.log` and `attn.log` print `Application startup complete`:

```bash
export MODEL_PATH=/path/model_weights/DeepSeek-V2-Lite
bash recipe/gpu/DeepEPM2NAFDConnector/deepseek_v2_lite/prefill_decode_disaggregation/2p1a1f_graph_dbo.sh
```

Stop it with Ctrl-C or SIGTERM: the script sends `POST /stop` to the FFN
service, then stops Attention, the prefill servers and the proxy, in that
order. No E2E case covers this layout.

## Limitations

- These recipes target DeepSeek-V2 (`DeepseekV2ForCausalLM`) only; DeepSeek-V3/V3.2
  are rejected on CUDA with `DeepEPM2NAFDConnector`. For GLM-5.x
  (`GlmMoeDsaForCausalLM`), use the
  [GLM-5.3 recipes](../glm_5_3/README.md) (`afdep` transport, Attention TP1,
  standalone FFN service).

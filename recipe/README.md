# AFD Recipes

This directory contains deployment and benchmark recipes for AFD connectors.
Use the [installation guide](../docs/installation.md) for backend-specific
runtime pins and the [support matrix](../docs/support.md) for validation.
For the tested four-card Ascend layouts, follow the
[950DT E2E commands](../tests/e2e/README.md#four-card-ascend-950dt).

## Directory layout

Recipes are organized by hardware backend, connector, and model:

- Hardware backend: `gpu` or `npu`.
- Connector: the exact connector class name, such as
  [`P2pNcclAFDConnector`](gpu/P2pNcclAFDConnector/README.md),
  [`DeepEPM2NAFDConnector`](gpu/DeepEPM2NAFDConnector/README.md),
  `CAMP2pAFDConnector`, or `CAMAsyncAFDConnector`.
- Shared GPU helpers: [`gpu/common/`](gpu/common/README.md) (shared colocation
  launcher).
- Model: the model family or variant in lowercase snake case, such as
  `deepseek_v2_lite` or `deepseek_v4_flash`.

## Available recipes

| Hardware | Connector | Model | Recommended stage | Status | Recipe |
| --- | --- | --- | --- | --- | --- |
| GPU | `P2pNcclAFDConnector` | DeepSeek-V2-Lite | Decode | Deployment examples; see the linked README for validation scope | [Launch examples](gpu/P2pNcclAFDConnector/deepseek_v2_lite/README.md) |
| GPU (SM90+) | `DeepEPM2NAFDConnector` | DeepSeek-V2-Lite | Decode | Deployment examples matching the checked-in E2E layouts, plus 2P1A1F prefill/decode disaggregation (recipe only, no E2E case); hardware qualification is separate | [Launch examples](gpu/DeepEPM2NAFDConnector/deepseek_v2_lite/README.md) |
| GPU (SM90+ for `DeepEPM2NAFDConnector`) | `DeepEPM2NAFDConnector` | Qwen3-30B-A3B | Prefill / decode; decode-only benchmark | 2A2F graph, eager, graph+DBO and eager Attention-TP2 recipes; multi-pod layouts remain configurable through `LAYOUT` | [Graph, eager, DBO](gpu/DeepEPM2NAFDConnector/qwen3_30b_a3b/README.md) |
| GPU (SM90+) | `DeepEPM2NAFDConnector` | GLM-5.3 (block FP8) | Prefill / decode on several pods | Native prefill with an AFD decode over NIXL, optional MTP, one or two prefill instances | [Multi-pod P/D](gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md) |
| GPU | none (native vLLM) | GLM-5.3 (block FP8) | Prefill / decode on several pods | Control for the AFD decode recipes, optional MTP | [Multi-pod P/D](gpu/baseline/glm_5_3/prefill_decode_disaggregation/README.md) |
| GPU (SM90+) | `DeepEPM2NAFDConnector` | DeepSeek-V4-Flash | Prefill / decode | 2A2F eager and graph recipes with the FFN on the standalone FFN service and vLLM's Marlin experts; Attention TP1, no DBO | [Graph, eager](gpu/DeepEPM2NAFDConnector/deepseek_v4_flash/README.md) |
| GPU (SM90+) | `DeepEPM2NAFDConnector` | DeepSeek-V4.1-Flash | Decode | Text-only 2A4F eager and graph recipes, and graph with DSpark speculative decoding, with the FFN on the standalone FFN service; 6 GPUs of 80 GB | [Eager, graph](gpu/DeepEPM2NAFDConnector/deepseek_v41_flash/README.md) |
| GPU (SM90+) | `DeepEPM2NAFDConnector` | Gemma-4-26B-A4B (text model) | Prefill / decode | 2A2F eager and graph recipes with the FFN on the standalone FFN service; Attention TP1, no DBO | [Graph, eager](gpu/DeepEPM2NAFDConnector/gemma4_26b_a4b/README.md) |
| GPU | `P2pNcclAFDConnector` | Qwen3-30B-A3B | Prefill / decode; decode-only benchmark | 2A2F graph recipe with the DeepEP M2N recipe's settings, for connector comparison | [Graph](gpu/P2pNcclAFDConnector/qwen3_30b_a3b/README.md) |
| GPU | `P2pNcclAFDConnector` | Qwen3.5-122B-A10B-FP8 | Decode | Three-pod graph recipe (`2A0F,2A0F,0A2F`); other layouts remain configurable through `LAYOUT` | [Graph](gpu/P2pNcclAFDConnector/qwen3_5_122b_a10b_fp8/README.md) |
| Ascend NPU | `CAMP2pAFDConnector` | GLM-5.4 (config-converted W4A8_MXFP routed experts) | Two-node 8A8F, eager or synchronous full-decode graph | Text-only, synchronous CAMP2P, DP8/TP1; requires the pinned public native candidate and two 8-NPU nodes. Current head still needs device re-validation. | [GLM-5.4 two-node](npu/CAMP2pAFDConnector/glm_5_4/README.md) |
| Ascend NPU | `CAMAsyncAFDConnector` | DeepSeek-V4-Flash W4A8/W8A8 DSpark | Separate P / decode, or colocated | Historical vLLM 0.34.0 A3 recipe with layered FFN eager/FULL. No 910C run on the current stack. | [DSpark A/F](npu/CAMAsyncAFDConnector/deepseek_v4_flash/README.md) |
| Ascend A5 | `CAMAsyncMegaAFDConnector` | Native DeepSeek-V4-Flash MXFP4 | Prefill; multi-token serving smoke | 4A4F eager + DBO, TP1 and TP2/FlashComm1 templates, unverified on the current stack | [Eight-card Mega](npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/README.md) |
| Ascend A5 | `CAMAsyncMegaAFDConnector` | DeepSeek-V4.1-Flash MXFP4 | Text-only, eager | Attention DP2/PCP2 with DBO, bounded replay and Engram, FFN EP4. Eight-card template, unverified on the current stack | [Launch both roles](npu/CAMAsyncMegaAFDConnector/deepseek_v41_flash/README.md) |

Open the model-level README before running a recipe. It documents the required
hardware and runtime baseline, topology, environment variables, launch order,
support status, and known limitations. Unless a recipe says otherwise, run its
commands from the repository root.

## Adding a recipe

Add new content under `recipe/<hardware>/<connector>/<model>/`. Each model
directory should contain a `README.md` describing prerequisites, topology,
launch commands, validation steps, and limitations. Keep model-specific launch
scripts, configuration files, and result images in the same directory so the
recipe can be moved or linked as one unit.

GPU `prefill_decode_colocation` recipes are short scripts on the shared
[colocation launcher](gpu/common/README.md): a recipe sets its model,
connector, default `LAYOUT` and `vllm serve` flags, and the launcher handles
placement across GPUs and pods. Start a new one from an existing recipe. The
GPU `prefill_decode_disaggregation` recipes run on the
[disaggregation launcher](gpu/common/README.md#prefilldecode-disaggregation)
the same way.

---
title: GPU FFN service migration baseline
kind: design
status: draft
owners:
  - "@hsliuustc0106"
  - "@jiangkuaixue123"
  - "@ronenkat"
primary_code_paths: []
related_code_paths:
  - "afd_plugin/ffn_faas/platforms/gpu/**"
  - "afd_plugin/v1/worker/ffn_worker.py"
  - "afd_plugin/v1/worker/ffn_routed_experts_model_runner.py"
depends_on:
  - "../module/ffn_runtime.md"
  - "../module/e2e_testing.md"
validation_paths:
  - "tests/unit/ffn_faas/**"
  - "tests/gpu/test_ffn_faas_gpu.py"
  - "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe.py"
  - "tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py"
  - "tests/e2e/models/qwen3_6/test_qwen3_6.py"
  - "tests/e2e/models/gemma4/test_gemma4.py"
  - "tests/e2e/models/glm_5_3/test_glm_5_3.py"
  - "tests/e2e/models/deepseek_v4_flash/test_gpu.py"
  - "tests/e2e/models/deepseek_v41_flash/test_gpu.py"
upstream_refs:
  - "GPU: vLLM 0.36.0 770a0d5eab903ce8c34f7fd24334cb190dabae94"
verified_platform_refs:
  - "CUDA DeepEP M2N and standalone GPU FFN service E2E paths; see docs/support.md"
related_issues:
  - "#641"
last_reviewed: 2027-01-01
---

# GPU FFN service migration baseline

This matrix records the GPU deployments that `main` runs and which of them
already have a standalone FFN service case. It is the Phase 0.1 baseline for
[RFC #641](https://github.com/vllm-project/afd-plugin/issues/641), extracted
from [FFN runtime](../module/ffn_runtime.md#gpu-ffn-deployment-coverage). It
covers every recipe under `recipe/gpu/**` (not the shared launcher in
`common/`) and every GPU case in `tests/e2e/models/*/cases.py`: 24 recipes,
61 single-deployment cases and 12 multi-pod cases. Each recipe and case
appears in exactly one row. A row is model x layout, with one column per mode;
graph means `FULL_DECODE_ONLY` CUDA graphs. NPU is out of scope.

Sources are E2E case IDs and recipe file names, which live under
`recipe/gpu/<connector>/<model>/`. Braces abbreviate: `baseline-{eager,graph}`
is `baseline-eager` and `baseline-graph`. Multi-pod IDs are the pytest IDs,
`<scenario>-<pod layout>`.

## DeepEP M2N

- **S**: also has a `faas` twin, which runs the FFN role on the service.
- **V**: service case only, no FFN Worker case.
- **-**: no recipe or case.
- **R**: recipe only, no E2E case; recipes default to the standalone FFN
  service (models that retain the Worker path can switch with
  `FFN_LAUNCH=worker`, while GLM-5.x rejects `FFN_LAUNCH=worker`).

| Model | Layout | Eager | Graph | Eager + DBO | Graph + DBO | Sources |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-30B-A3B | 2A2F | S | S | - | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| Qwen3-30B-A3B | 2A2F, Attention TP2 | S | S | - | - | `afd-deepep-m2n-{eager,graph}-tp2-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-tp2-2a2f`, `2a2f_eager_dp1tp2.sh` |
| Qwen3-30B-A3B | 2 pods: 2A0F,0A2F and 1A1F,1A1F | S | S | - | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f-2pod-{role-split,interleaved}` |
| Qwen3-30B-A3B, `transport: nccl` | 2A2F | V | V | - | V | `afd-deepep-m2n-nccl-{eager,graph,graph-dbo}-2a2f` |
| Qwen3-30B-A3B-FP8, FFN `--moe-backend auto` | 2A2F | - | V | - | - | `afd-deepep-m2n-faas-fp8-graph-2a2f` |
| Qwen3-30B-A3B-FP8, FFN `--moe-backend humming` | 2A2F | - | V | - | - | `afd-deepep-m2n-faas-humming-graph-2a2f` |
| Qwen3-30B-A3B-FP8, FFN `--moe-backend marlin` (`standard` wire) | 2A2F | - | V | - | - | `afd-deepep-m2n-faas-marlin-graph-2a2f` |
| DeepSeek-V2-Lite | 2A2F | S | S | - | S | `afd-deepep-m2n-{eager,graph,graph-dbo}-2a2f`, `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| DeepSeek-V2-Lite | 2A2F, Attention TP2 | S | S | - | - | `afd-deepep-m2n-{eager,graph}-tp2-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-tp2-2a2f`, `2a2f_eager_dp1tp2.sh` |
| DeepSeek-V2-Lite, `transport: nccl` | 2A2F | V | V | V | V | `afd-deepep-m2n-nccl-{eager,graph,eager-dbo,graph-dbo}-2a2f`, `2a2f_graph_dp2tp1_nccl.sh` |
| DeepSeek-V2-Lite, `transport: nccl` | 2A2F, Attention TP2 | V | V | - | - | `afd-deepep-m2n-nccl-{eager,graph}-tp2-2a2f` |
| DeepSeek-V2-Lite | 2P1A1F | - | - | R | R | `2p1a1f_{eager,graph}_dbo.sh` |
| Qwen3.6-35B-A3B | 2A2F | S | S | - | - | `afd-deepep-m2n-{eager,graph}-2a2f`, `afd-deepep-m2n-faas-{eager,graph}-2a2f` |
| Qwen3.6-35B-A3B | 2A2F, Attention TP2 | - | S | - | - | `afd-deepep-m2n-graph-tp2-2a2f`, `afd-deepep-m2n-faas-graph-tp2-2a2f` |
| GLM-5.3-MXFP4xFP8, FFN `--moe-backend auto` | 4A4F | V | V | - | V | `afd-deepep-m2n-faas-{eager,graph,graph-dbo,graph-mtp,graph-mtp-dbo}-4a4f` |
| GLM-5.3 (block-128 FP8), FFN `--moe-backend auto` | P/D: native prefill pods + AFD decode `0A4F,0A4F,4A0F,4A0F`; two prefill instances + `0A4F,4A0F` | - | R | - | R | `multipod_pd_afd_fp8.sh`, `multipod_pd_afd_mtp_fp8.sh`, `multipod_2p_afd_mtp_fp8.sh` |
| DeepSeek-V4-Flash | 2A2F | V | V | - | V | `afd-dsv4-flash-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph}_dp2tp1.sh` |
| DeepSeek-V4.1-Flash | 2A4F | V | V | - | - | `afd-dsv41-flash-deepep-m2n-faas-{eager,graph}-2a4f`, `2a4f_{eager,graph}_dp2tp1.sh` |
| DeepSeek-V4.1-Flash, DSpark on Attention | 2A4F | - | V | - | - | `afd-dsv41-flash-deepep-m2n-faas-dspark-graph-2a4f`, `2a4f_graph_dspark_dp2tp1.sh` |
| Gemma-4-26B-A4B | 2A2F | V | V | - | V | `afd-deepep-m2n-faas-{eager,graph,graph-dbo}-2a2f`, `2a2f_{eager,graph,graph_dbo}_dp2tp1.sh` |
| Gemma-4-26B-A4B, MTP assistant on Attention | 2A2F | - | V | - | - | `afd-deepep-m2n-faas-graph-mtp-2a2f` |

Qwen3.6 has no DBO rows because GDN DBO is unsupported. Gemma 4 has no
Attention TP2 row because its adapter rejects Attention TP2. Its graph
recipe, listed in the first Gemma 4 row, runs the MTP row when
`MTP_MODEL_PATH` is set.
The GLM-5.3-MXFP4xFP8 row's 8-GPU cases run outside CI. vLLM's `auto` runs its
experts as W4A8: on SM90 with Humming, which has not run on the FFN service yet;
on SM100 with TRT-LLM (BF16 payload), where the graph cases (with DBO, MTP and
both) pass on two GB200 trays. The cases pass Attention
`--quantization-config '{"linear":{"activation":null}}'` (BF16 inputs for the
linear layers): on SM100 vLLM 0.34 has no kernel for the checkpoint's block-FP8
ones.
The `graph-mtp` cases and the GLM-5.3 MTP recipes add MTP (3 draft tokens) on
Attention, which this matrix has no column for. GLM-5.x and DeepSeek-V4.1 run
their FFN on the service only; the `vllm serve` FFN Worker is rejected.

## Native baselines

Runs without AFD, kept as references.

| Model | Layout | Modes | Sources |
| --- | --- | --- | --- |
| DeepSeek-V2-Lite | DP4 | graph | `baseline-graph` |
| Qwen3-30B-A3B | DP4 | graph | `baseline-graph` |
| Qwen3.6-35B-A3B | DP4 | graph | `baseline-graph` |
| Gemma-4-26B-A4B | DP4 | eager, graph | `baseline-{eager,graph}` |
| DeepSeek-V4-Flash | DP4 | eager | `baseline-dsv4-flash-eager-dp4` |
| DeepSeek-V4.1-Flash | DP6 | eager | `baseline-dsv41-flash-eager-dp6` |
| GLM-5.3-MXFP4xFP8 | DP8 | eager | `baseline-eager` |
| GLM-5.3 (block-128 FP8) | P/D: DP8 instances over several pods | eager prefill, graph decode, optional MTP | `multipod_pd_fp8.sh`, `multipod_pd_mtp_fp8.sh` |

## Gaps

- **FP8.** Only the GLM-5.3 multi-pod recipes run GLM's block-FP8 experts; no
  E2E case does. The Qwen3-30B-A3B-FP8 cases run block-FP8 experts on vLLM's
  `auto` kernel, Humming and Marlin. With `--moe-backend deep_gemm` on the FFN,
  the payload is `fp8_block128_fp32` on Hopper. Where DeepGEMM takes packed
  UE8M0 scales (Blackwell) or a kernel takes transposed scales, the payload
  falls back to BF16; the service's `/status` reports the `payload_format` in
  use.
- **`--ubatch-size 2`.** No recipe or case runs it.
- **Layouts and recipes.** No E2E case runs 1A1F, 2A1F or three pods.
  Qwen3.6 has E2E cases but no recipe.
- **DeepSeek-V3/V3.2.** Registered, but it has no GPU recipe or E2E case, and
  DeepEP M2N refuses it at startup (it is not in
  `ATTENTION_ROUTING_MODEL_ARCHITECTURES`).
- **DeepSeek-V4 over DeepEP M2N.** Attention routes it at TP1, and the FFN
  runs V4-Flash's MXFP4 experts and their SwiGLU clamp. The E2E cases leave
  the kernel to vLLM (`auto`: Humming on Hopper), as V4.1's do; the recipes of
  both pass `--moe-backend marlin`, which no E2E case runs on MXFP4 experts.
  V4's cases and recipes run the FFN on the service; no recipe uses DBO.

# End-to-End Tests

Hardware E2E suites for DeepSeek-V2-Lite (GPU/NPU), Qwen3 MoE (GPU), Qwen3.6
MoE and Gemma 4 MoE (CUDA text-only), GLM-5.3 (CUDA), DeepSeek-V4-Flash
(CUDA/NPU), and DeepSeek-V4.1-Flash (CUDA/NPU). All 101 single-deployment
definitions (81 CUDA: 27 V2-Lite, 20 Qwen3 MoE, 9 Qwen3.6 MoE, 4 Gemma 4,
6 GLM-5.3, 11 DSV4 Flash, 4 DSV4.1 Flash; 20 NPU: 7 V2-Lite, 2 DSV4 Async CAM,
2 DSV4 Sync CAMP2P, 1 DSV4.1 sync watch, 8 DSV4 Async Mega) plus 16 GPU
multi-pod entries use model-local Case builders; CI selects 21 existing node
IDs across ready/merge (11) and weekly (10) gates, while the DSV4.1 watch is a
manual/periodic gate.

A5 `CAMAsyncMegaAFDConnector` device qualification has a separate entry at
`models/deepseek_v4_flash/test_mega_npu.py` and definitions in `mega_cases.py`.
See [Mega qualification](../../docs/npu/MEGA_QUALIFICATION.md) for its eight-cell
TP/DBO/FlashComm1 matrix, accuracy checks and reserved-card launch commands.
These opt-in cases are outside CI. The two TP1 2A2F entries have
[950DT functional results](../../docs/support.md#ascend-950dt-results).

The GLM-5.4 two-node 8A8F synchronous CAMP2P entry is also a retained multi-pod
case outside CI; its [section](#glm-54-sync-camp2p-two-node-acceptance-8a8f)
separates the host-only configuration check from the device E2E and links the
[two-node recipe](../../recipe/npu/CAMP2pAFDConnector/glm_5_4/README.md).

For harness architecture, MRV2/Hash probes, Case extension rules, accuracy
invariants, and shutdown policies, see the
[E2E testing design](../../docs/design/module/e2e_testing.md). For multi-pod
coordination and layouts, see [multi-pod E2E](multi_pod/README.md).

## Prerequisites and environment

Run from the repository root with `vllm`, `pytest`, `afd_plugin`, `lm_eval`,
`datasets`, and `huggingface_hub` installed. The `dev` and `e2e-tests`
groups provide harness dependencies. On NPU, install them while preserving
the [Ascend runtime](../../docs/installation.md#ascend-npu-installation)
and `torch_npu` packages. Run cases sequentially. Treat any skip in the
selected set as a failure.

Key environment variables:

| Variable | Meaning |
| --- | --- |
| `AFD_E2E_BACKEND` | `gpu` or `npu`. |
| `AFD_E2E_DEVICES` | Comma-separated device IDs (default `0,1,2,3` for 4-device gates; 2A1F uses the first 3). |
| `AFD_GPU_E2E_MODEL` / `AFD_NPU_E2E_MODEL` | Local checkpoint path; when unset, V2-Lite / Qwen / Gemma 4 suites download into `HF_HOME` (DSV4 suites require an explicit local path). |
| `AFD_GPU_E2E_FP8_MODEL` | Local `Qwen3-30B-A3B-FP8` path for the Qwen3 MoE Humming case; when unset, it downloads into `HF_HOME`. |
| `HF_HOME` | Hugging Face cache root; set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` for offline runs. |
| `AFD_GSM8K_LIMIT` / `AFD_GSM8K_THRESHOLD` | Local debug overrides (`all` runs all 1319 samples). Lowering either marks the run as debug and fails pytest acceptance. |
| `AFD_E2E_API_PORT_BASE` / `AFD_E2E_AFD_PORT` | Offset API (default `8000`) and AFD rendezvous ports on shared hosts. |

Default GSM8K settings: 8-shot, `max_model_len=4096`, first 7 samples (DBO
floors at 24 samples with 12 concurrent requests; the V2 DP2 eager/DBO
comparison and the V2-Lite NCCL eager and graph DBO cases use 128). Minimum
exact-match threshold: `0.27` (`0.25` for V2-Lite pytest smoke runs up to 24
samples). The V2-Lite eager DBO CLI uses `0.27`. The A5 Mega matrix uses
300 samples and `0.85`.

### Inspecting Cases and host integration tests

```bash
# Inspect resolved commands and configuration without launching services
python -m tests.e2e.models.deepseek_v2_lite.cases \
  --scenario afd-v2-graph-dp2 --model /path/to/DeepSeek-V2-Lite \
  --device-backend gpu --devices 0,1,2,3 \
  --output-path /path/to/run --describe

# Host-only harness integration tests (processes/sockets/TCPStore, no hardware)
python -m pytest tests/e2e/test_runner.py
```

## PR and merge gates

DeepSeek-V2-Lite selects scenario IDs from `AFD_E2E_BACKEND` at pytest
collection time, so export the matching backend before running each block.

GPU ready/merge gate (11 cases):

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu
# Optional: export AFD_E2E_DEVICES=0,1,2,3
# Optional: export AFD_GPU_E2E_MODEL=/path/to/model

python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[baseline-graph]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-eager-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-eager-tp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-tp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-eager-dbo-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-dbo-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n_nccl[afd-deepep-m2n-nccl-eager-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n_nccl[afd-deepep-m2n-nccl-graph-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n_nccl[afd-deepep-m2n-nccl-graph-dbo-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n_nccl[afd-deepep-m2n-nccl-graph-tp2-2a2f]"
```

NPU manual gate (four V2-Lite cases). For the seven V2-Lite pytest cases,
the V4-Flash cases and both CLI scenarios, use the
[four-card selection](#four-card-ascend-950dt).

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=npu
# Optional: export AFD_E2E_DEVICES=0,1,2,3
# Optional: export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V2-Lite

python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[baseline-graph]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-eager-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a2f]"
```

### DeepEP M2N scenarios

Requires four SM90+ GPUs and `afdEP-comm`, or NIXL for `nixl_afd` (see
[DeepEP M2N installation](../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation)).
For the Qwen3-30B-A3B cases, `AFD_DEEPEP_M2N_TRANSPORT` (e.g. `nixl_afd`) sets
the connector's transport; unset, it is the default `afdep`. The
`afd-deepep-m2n-nccl-*` cases always run `nccl`. With `nixl_afd`,
the Qwen3-30B-A3B-FP8 cases skip (not run with it yet). All cases
run 2A2F with `compute_gate_on_attention=true`:

| Scenario | Attention | Execution |
| --- | --- | --- |
| `afd-deepep-m2n-eager-2a2f` | DP2 x TP1 | Eager |
| `afd-deepep-m2n-graph-2a2f` | DP2 x TP1 | `FULL_DECODE_ONLY` graph |
| `afd-deepep-m2n-graph-dbo-2a2f` | DP2 x TP1 | `FULL_DECODE_ONLY` graph + DBO (weekly CI for Qwen3 MoE, with its service twin) |
| `afd-deepep-m2n-eager-tp2-2a2f` | DP1 x TP2 | Eager |
| `afd-deepep-m2n-graph-tp2-2a2f` | DP1 x TP2 | `FULL_DECODE_ONLY` graph |

- **Qwen3-30B-A3B** (`test_qwen3_moe_deepep_m2n`) and **DeepSeek-V2-Lite**
  (`test_deepseek_v2_lite_deepep_m2n`) cover all five scenarios;
  `test_qwen3_moe_deepep_m2n_ffn_service` and
  `test_deepseek_v2_lite_deepep_m2n_ffn_service` run the same five as twins
  (`afd-deepep-m2n-faas-*-2a2f`) on the
  [standalone GPU FFN service](../../docs/gpu/STANDALONE_FFN_SERVICE.md),
  which loads each model's FFN-only shell.
- **Qwen3-30B-A3B-FP8** (`test_qwen3_moe_deepep_m2n_fp8_experts`) runs the
  graph case with the FFN service on the modular kernel vLLM's `auto` picks
  (`afd-deepep-m2n-faas-fp8-graph-2a2f`; DeepGEMM on SM90, TRT-LLM on SM100;
  recorded in `run.json.ffn_service`), on vLLM's Humming experts
  (`afd-deepep-m2n-faas-humming-graph-2a2f`, `--moe-backend humming`, FP8
  payload; needs humming-kernels in the image) and on vLLM's Marlin experts
  (`afd-deepep-m2n-faas-marlin-graph-2a2f`, `--moe-backend marlin`, the
  `standard` wire with a BF16 payload).
- **Qwen3.6-35B-A3B** (`test_qwen3_6_deepep_m2n` and
  `test_qwen3_6_deepep_m2n_ffn_service`) runs eager, graph, and graph-tp2
  text-only (`--language-model-only`), without DBO (GDN DBO is unsupported).
- **Gemma 4 26B-A4B** (`test_gemma4_deepep_m2n_ffn_service`) runs eager and
  graph text-only (`--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'`)
  on the FFN service only, without DBO or Attention TP2; `test_gemma4` runs
  its native `baseline-{eager,graph}` controls. Every case passes
  `--attention-backend TRITON_ATTN`: on H100, vLLM 0.34's default FA4 attention
  corrupts Gemma 4 output even without AFD. The baselines drop the preset's
  8-token batch budget, with which vLLM 0.34 cannot compile Gemma 4's router.
- Two-pod layouts (`2A0F,0A2F` and `1A1F,1A1F`), with the FFN role on
  `vllm serve` or on the standalone FFN service (`afd-deepep-m2n-faas-*`), live in
  `tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py`; see
  [multi-pod E2E](multi_pod/README.md) and
  [`.agents/skills/run-e2e/resources/k8-multi-pod.md`](../../.agents/skills/run-e2e/resources/k8-multi-pod.md).
  For connector-only device tests without a model, see [GPU device tests](../gpu/README.md).

The `afd-deepep-m2n-nccl-*-2a2f` cases run on the `nccl` transport
(`transport: nccl`, SM80+): `test_qwen3_moe_deepep_m2n_nccl` (eager, graph,
graph-dbo) and `test_deepseek_v2_lite_deepep_m2n_nccl` (eager, graph,
graph-dbo, graph-tp2). Each launches the deployment of its
`afd-deepep-m2n-faas-*` case, the FFN on the standalone FFN service as the
`_nccl` recipe runs it, with `transport: nccl` set on both roles. Only the
DeepSeek-V2-Lite cases fit 4x L4; the Qwen3 MoE cases need larger GPUs
(at FFN EP2 each FFN rank holds ~29 GB of BF16 experts).

Every `afdep` scenario has a service twin. The `vllm serve` cases stay for comparison
until the GPU FFN Worker path is removed
([RFC #641](https://github.com/vllm-project/afd-plugin/issues/641)).

```bash
export AFD_E2E_BACKEND=gpu AFD_E2E_DEVICES=0,1,2,3
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n_ffn_service
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n_fp8_experts
python -m pytest -q -s tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n
python -m pytest -q -s tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n_ffn_service
python -m pytest -q -s tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6_deepep_m2n
python -m pytest -q -s tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6_deepep_m2n_ffn_service
python -m pytest -q -s tests/e2e/models/gemma4/test_gemma4.py::test_gemma4_deepep_m2n_ffn_service
```

### DeepSeek-V2-Lite 2A1F and full GPU MRV2 matrix

```bash
# 2A1F (3 devices: Attention DP2 + FFN DP1; graph-dbo-2a1f runs in weekly CI)
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-eager-2a1f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-2a1f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a1f]"

# All 9 GPU MRV2 cases (1a1f eager/graph, dp2/tp2 eager/graph, dp2/tp2 dbo)
python -m pytest -q -s tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py -k 'afd-v2'
```

See the [runtime matrix](../../docs/support.md#tested-runtime-matrix) for tested
scope and known DeepSeek-V2-Lite DBO shutdown limitations.

### Weekly GSM8K

Weekly CI runs 10 E2E cases plus `tests/gpu/test_deepep_m2n_gpu.py`,
`tests/gpu/test_ffn_faas_gpu.py` and, on 4x L4,
`tests/gpu/test_deepep_m2n_nccl_gpu.py`:

```bash
# Qwen3 MoE P2P (4 cases: baseline-graph, afd-{eager,graph,graph-dbo}-2a1f)
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe

# Qwen3.6 MoE P2P text-only (3 cases: baseline-graph, afd-{eager,graph}-2a1f; GDN DBO unsupported)
python -m pytest -q -s tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6

# DeepSeek-V2-Lite 2A1F graph+DBO, and Qwen3 MoE DeepEP M2N graph+DBO on
# `vllm serve` and on the FFN service
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a1f]" \
  "tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n[afd-deepep-m2n-graph-dbo-2a2f]" \
  "tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n_ffn_service[afd-deepep-m2n-faas-graph-dbo-2a2f]"
```

Export `AFD_GSM8K_LIMIT=all` locally for a full 1319-sample evaluation.

## Four-card Ascend 950DT

Run these ten pytest cases and two standalone CLI scenarios serially from
the repository root in Bash. See [installation](../../docs/installation.md#ascend-npu-installation)
for the runtime and [950DT results](../../docs/support.md#ascend-950dt-results)
for checkpoint revisions, scores and shutdown limits. Use a prepared
environment with the GSM8K dataset cached. Set `V2` and `V4` to the local
DeepSeek-V2-Lite and DeepSeek-V4-Flash directories.

This example assumes assigned physical IDs `0,1,2,3`. The first two are
Attention and the third is the only FFN in 2A1F. Match the assignment in
both the device list and CLI role lists. Set `BOOKING` to the allocation
ID and `RESERVED` to its comma-separated physical IDs. Follow the
[Mega reservation procedure](../../docs/npu/MEGA_QUALIFICATION.md#environment-and-shared-machine-reservation)
for the shared communication domain. A four-device functional run alone
cannot establish fabric isolation or performance.

```bash
set -euo pipefail
: "${V2:?}" "${V4:?}" "${BOOKING:?}" "${RESERVED:?}"
export AFD_E2E_BACKEND=npu AFD_E2E_DEVICES=0,1,2,3 HCCL_IF_IP=127.0.0.1
export AFD_E2E_API_PORT_BASE=19380 AFD_E2E_AFD_PORT=6456
export AFD_NPU_E2E_STARTUP_TIMEOUT=1800
AFD_NPU_E2E_VLLM_BIN="$(command -v vllm)"
export AFD_NPU_E2E_VLLM_BIN
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
unset AFD_GSM8K_LIMIT AFD_GSM8K_THRESHOLD HCCL_BUFFSIZE PYTORCH_NPU_ALLOC_CONF
unset AFD_MEGA_BENCH_REQUESTS AFD_MEGA_BENCH_RPS AFD_MEGA_BENCH_DATASET
unset AFD_NPU_DSV4_SYNC_E2E_API_PORT AFD_NPU_DSV4_SYNC_E2E_AFD_PORT
out="$(mktemp -d)"
echo "Results in $out"
pytest_cmd=(python -m pytest -o addopts= -q -s -rsf)
runner=(python -m tests.e2e.runner --device-backend npu --attention-devices 0,1
  --ffn-devices 2,3 --api-port-base 19380 --afd-port 6456 --startup-timeout 1800
  --vllm-bin "$AFD_NPU_E2E_VLLM_BIN")
(
  export AFD_NPU_E2E_MODEL="$V2" PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
  v2test=tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py
  for id in baseline-graph afd-{eager,graph,graph-dbo}-2a{2,1}f; do
    "${pytest_cmd[@]}" --basetemp "$out/$id" --junitxml "$out/$id.xml" \
      "$v2test::test_deepseek_v2_lite[$id]"
  done
  "${runner[@]}" --model "$V2" --scenario afd-eager-dbo-2a2f \
    --gsm8k-output-path "$out/gsm8k"
)

export AFD_NPU_E2E_MODEL="$V4"
v4tests=tests/e2e/models/deepseek_v4_flash
id=afd-dsv4-flash-sync-camp2p-2a2f
"${pytest_cmd[@]}" --basetemp "$out/$id" --junitxml "$out/$id.xml" \
  "$v4tests/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[$id]"

guard=(python -m tests.npu.mega_device_guard --devices "$AFD_E2E_DEVICES"
  --reserve "$RESERVED" --reservation "$BOOKING" --timeout-seconds 10100)
(
  export VLLM_WORKER_MULTIPROC_METHOD=spawn AFD_FORCE_SPAWN_MULTIPROCESSING=1
  export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 LCCL_BUFFER_SIZE=1024
  export HCCL_EXEC_TIMEOUT=1800 HCCL_CONNECT_TIMEOUT=1800 VLLM_RPC_TIMEOUT=3600000
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True AFD_FORCE_BALANCED_TOPK_IDS=0
  id=afd-dsv4-flash-mega-eager-2a2f
  "${guard[@]}" --output "$out/$id-guard" -- "${runner[@]}" --model "$V4" \
    --scenario "$id" --completion-output-path "$out/completions.json"
)
for id in mega-2a2f-tp1 mega-2a2f-tp1-dbo; do
  "${guard[@]}" --output "$out/$id-guard" -- "${pytest_cmd[@]}" \
    --basetemp "$out/$id" --junitxml "$out/$id.xml" \
    "$v4tests/test_mega_npu.py::test_deepseek_v4_flash_mega[$id]"
done
```

The V4-Flash 2A2F profiles use a 512 MiB global HCCL buffer and FP8
indexer cache. A larger global buffer competed with expert weights on two
FFN ranks. Inspect each test report, both CLI outputs, Mega `reservation.json`
and `command.log`. Require no skips, no remaining workers, idle devices and
released ports between runs. Report internal forced exits separately.
The commands above use the standard case sizes. For a separate
1,319-question accuracy run, use `export AFD_GSM8K_LIMIT=all` after
the unset step for cases that evaluate GSM8K. Plan the reservation and
increase the guard timeout for that workload. Full GSM8K alone allows
up to eight hours per evaluation.

## DSV4 Flash CUDA qualification

`tests/e2e/models/deepseek_v4_flash/test_gpu.py` qualifies DeepSeek-V4-Flash on
CUDA with synchronous `P2pNcclAFDConnector` (gate on FFN) and with
`DeepEPM2NAFDConnector` (gate on Attention), both at 4096 context, 1024 batch
budget, `kv-cache-dtype=fp8` and prefix caching off. Each case runs two
rounds of 10 concurrent arithmetic requests (verifying Hash-router token-ID
freshness across replay) followed by GSM8K:

| Suite | Scenarios | Devices |
| --- | --- | ---: |
| `test_deepseek_v4_flash_gpu` | `baseline-dsv4-flash-{eager,graph}` (DP2/TP2/EP4), `afd-dsv4-flash-{eager,graph}-2a2f` | 4 |
| `test_deepseek_v4_flash_gpu_dbo` | `baseline-dsv4-flash-{eager,graph}-dbo` (DP2/TP2/EP4), `afd-dsv4-flash-{eager,graph}-dbo-2a2f` | 4 |
| `test_deepseek_v4_flash_gpu_deepep_m2n_ffn_service` | `afd-dsv4-flash-deepep-m2n-faas-{eager,graph}-2a2f`, after one run of `baseline-dsv4-flash-eager-dp4` (DP4/EP4) | 4 |

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu AFD_E2E_DEVICES=0,1,2,3
export AFD_GPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash

python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu
python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu_dbo
python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu_deepep_m2n_ffn_service
```

The DeepEP M2N suite runs the same workload over `DeepEPM2NAFDConnector`
with the gate on Attention and the FFN on the
[standalone GPU FFN service](../../docs/gpu/STANDALONE_FFN_SERVICE.md). It
needs four SM90+ GPUs and `afdEP-comm`. The FFN and the native control run
the experts kernel vLLM picks for the GPU: Humming on SM90, which needs
humming-kernels in the image, and TRT-LLM on SM100. The FFN receives routes,
not token IDs, so these cases have no Hash input check.
Instead, the entry first runs the native control
`baseline-dsv4-flash-eager-dp4`, and each case's two concurrent rounds are
compared with the control's over the top 20 candidates of every generated
token. On average a case must list at least 0.84 of the control's
candidates, and the logprob gap over the candidates both list must stay
within 1.0; a candidate only one run lists counts against the first limit
alone. On H100, native and correct AFD runs share 0.86 to 0.90 of the
candidates at 0.55 to 0.72 apart, and one Hash layer routed with another
token's routes shares 0.82 at 1.2 apart. The control runs DP4/EP4 to fit 80 GB
GPUs. To run one case from the module CLI, set
`AFD_GPU_DSV4_E2E_NATIVE_REFERENCE` to the output path of a finished control
run; without it the case is a debug run.

Defaults: API/AFD ports `19480`/`6457`, startup timeout `1800s` (override via
`AFD_GPU_DSV4_E2E_API_PORT`, `AFD_GPU_DSV4_E2E_AFD_PORT`,
`AFD_GPU_E2E_STARTUP_TIMEOUT`). Native DBO cases require a compatible upstream
communication backend.

## DSV4 Flash async CAM and Pull MegaMoE (local A3, 16 NPUs)

`tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py` runs two local 16-NPU
Ascend 910C cases (Attention DP2/TP4 on first 8 dies, FFN DP8/TP1/EP8 on last
8; eager, `dynamicQuant=1`, FlashComm1 on Attention only, 10 concurrent
arithmetic requests with exact-answer and `stop` checks; does **not** run
GSM8K):

- `afd-dsv4-flash-async-cam-dp2tp4-ep8`: default Push/Layered path.
- `afd-dsv4-flash-async-cam-pull-mega-dp2tp4-ep8`: opt-in Pull MegaMoE path
  (`ffn_mega_moe=true`, issue [#576](https://github.com/vllm-project/afd-plugin/issues/576)),
  verifying Pull combine on every Attention rank and native Mega execution on
  every FFN rank (cleanup outcome is recorded separately in `run.json.cleanup`).

Note: DeepSeek-V2-Lite Async CAM scenarios have been retired; use the DSV4
Async CAM profiles above. External launchers matching the harness shutdown
budgets should set `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60` and
`--shutdown-timeout 90`.

```bash
set -o pipefail
export AFD_E2E_BACKEND=npu
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-W4A8
export HCCL_IF_IP='<local-communication-ip>'
export HCCL_SOCKET_IFNAME=eth0

# Run both Mega-off and Mega-on sequentially (append [case-id] for one case)
python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py
```

Defaults: API ports `19280`/`19281`, AFD port `6455`, startup timeout `1800s`
(override via `AFD_NPU_DSV4_E2E_API_PORT`, `AFD_NPU_DSV4_E2E_AFD_PORT`,
`AFD_NPU_E2E_STARTUP_TIMEOUT`, `AFD_NPU_E2E_VLLM_BIN`). Build the 910C
operators before running. For operator-level round-trip numerical checks, see
[operator checks](operators/README.md). For qualification runs, retain `git rev-parse HEAD`,
`pip freeze`, `npu-smi info`, CANN `version.cfg`, native `sha256sum`, and the
pytest artifact directory (`run.json`, role logs, `evaluation/`).

## DSV4 Flash sync CAMP2P concurrent requests (local, 4 or 16 NPUs)

Two local-only scenarios run DeepSeek-V4-Flash over synchronous
`CAMP2pAFDConnector` (plugin `a2e`/`e2a` operators, no CAM vendor package):

| Scenario | Host | Deployment | Devices |
| --- | --- | --- | ---: |
| `afd-dsv4-flash-sync-camp2p-2a2f` | A5 (950) | Attention DP2/TP1 + FFN DP2/TP1, gate on FFN, `FULL_DECODE_ONLY` (capture 16), 4096 context, DBO off | 4 |
| `afd-dsv4-flash-sync-camp2p-8a8f` | A3 (910C) | Attention DP2/TP4 + FFN DP8/TP1, gate on FFN, eager, 8192 context | 16 |

Build operators for the target SOC first (`SOC_VERSION=ascend950` on A5, `910c`
on A3). Device order is role-defining (Attention dies first, then FFN).

Both smoke cases check 10 concurrent nonempty finished responses without
exact-answer matching. Earlier A5 `2a2f` runs produced incorrect answers with
DBO off. All ten answers matched in the recorded 950DT run, but the smoke
criteria remain unchanged. A3 `8a8f` answer correctness is unverified.

The bundled A5 A2E operator lacks the MXFP8 interface. [Issue #802](https://github.com/vllm-project/afd-plugin/issues/802)
tracks the missing support and restoration of the eight-device case.

```bash
export AFD_E2E_BACKEND=npu
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash

# A5 2a2f (Attention 0,1 and FFN 2,3)
AFD_E2E_DEVICES=0,1,2,3 python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-2a2f]'

# A3 8a8f (Attention 0-7; FFN 8-15; requires HCCL_IF_IP and HCCL_SOCKET_IFNAME)
AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
HCCL_IF_IP='<local-communication-ip>' HCCL_SOCKET_IFNAME=eth0 \
python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-8a8f]'
```

Defaults: API ports `19380`/`19381`, AFD port `6456`, startup timeout `1800s`
(override via `AFD_NPU_DSV4_SYNC_E2E_API_PORT`, `AFD_NPU_DSV4_SYNC_E2E_AFD_PORT`,
`AFD_NPU_E2E_STARTUP_TIMEOUT`, `AFD_NPU_E2E_VLLM_BIN`).

## GLM-5.4 sync CAMP2P two-node acceptance (8A8F)

`tests/e2e/models/glm_5_4/test_sync_camp2p_multi_pod.py` runs the retained
multi-pod E2E path for a two-node deployment with 8 Attention NPUs and 8 FFN
NPUs, synchronous CAMP2P, DP8/TP1. Each pod invokes the same pytest case once;
the in-pod runner owns its launch, readiness, the small GSM8K request check on
the Attention leader, and cleanup. The pod layout is `8A0F,0A8F` (Attention
node and FFN node). Start no service outside the runner.

This is the device E2E case. The separate host-only parser test
`tests/e2e/test_glm54_sync_config.py` checks scenario and command construction;
it is not a device qualification. Full GSM8K remains additional accuracy
evidence, not a replacement for this request/lifecycle check.

```bash
export AFD_E2E_BACKEND=npu
export AFD_NPU_E2E_MODEL=/path/to/GLM-5.4
export AFD_E2E_RUN_ID=<shared-run-id>
export AFD_E2E_STORE_HOST=<pod-0-address>
export AFD_E2E_GSM8K_OUTPUT=/shared/results/glm54-gsm8k
export HCCL_SOCKET_IFNAME=<hcc-data-interface>

# Run once in each of the two already-provisioned pods, with its own
# AFD_E2E_POD_INDEX (or JOB_COMPLETION_INDEX/HOSTNAME index).
python -m pytest -q -s \
  tests/e2e/models/glm_5_4/test_sync_camp2p_multi_pod.py
```

The two scenarios are eager and `FULL_DECODE_ONLY` ACL Graph. The runner starts
FFN first without waiting for FFN HTTP readiness, then starts Attention and
checks the Attention endpoint. The Graph profile uses the recipe's capture
sizes `[8,16,32,64,128]`. The retained multi-pod runner disables cross-node
MRV2 execution-evidence collection, so the Graph E2E checks requests/accuracy
under the graph launch configuration and does not by itself prove Graph replay;
device qualification must retain both A-role and F-role capture/replay logs.
The runner uses the `CAMP2pAFDConnector`; async Mega, async graph and DBO stay
out of scope. API ports default to `19380`, AFD port to `6456`, and startup timeout to
`1800s` (override via `AFD_NPU_GLM54_E2E_API_PORT`,
`AFD_NPU_GLM54_E2E_AFD_PORT`, `AFD_NPU_E2E_STARTUP_TIMEOUT`, and
`AFD_NPU_E2E_VLLM_BIN`). The recipe is
[`recipe/npu/CAMP2pAFDConnector/glm_5_4`](../../recipe/npu/CAMP2pAFDConnector/glm_5_4/README.md).

## DeepSeek-V4.1 sync CAMP2P watch (local A5, 8 NPUs)

`tests/e2e/models/deepseek_v41_flash/test_sync_camp2p_npu.py` is a repeated
end-to-end watch for the DeepSeek-V4.1 synchronous `CAMP2pAFDConnector` path.
It starts Attention DP4/TP1 + FFN DP4/TP1 with the gate on FFN, `FULL_DECODE_ONLY`
graph, Engram on Attention only, 9216 context, 64 sequences, 3072 batch tokens,
and `--no-swa-bounded-replay`, then sends three rounds of four chat requests.
Each round requires non-empty answers. The watch checks liveness.
It sets `HCCL_BUFFSIZE=512` MiB on both roles to leave space on 950DT for the
FFN MoE communicator after the expert weights load.

The case requires the plugin branch carrying the V4.1 registration (#693) and an
official/MXFP checkpoint:

```bash
export AFD_E2E_BACKEND=npu
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4.1-Flash
AFD_E2E_DEVICES=0,1,2,3,4,5,6,7 python -m pytest -q -s \
  tests/e2e/models/deepseek_v41_flash/test_sync_camp2p_npu.py
```

Defaults: API port `19380`, AFD port `6456`, startup timeout `1800s` (override
via `AFD_NPU_DSV41_WATCH_API_PORT`, `AFD_NPU_DSV41_WATCH_AFD_PORT`,
`AFD_NPU_E2E_STARTUP_TIMEOUT`, `AFD_NPU_E2E_VLLM_BIN`).

## DSV4.1 Flash CUDA qualification

`tests/e2e/models/deepseek_v41_flash/test_gpu.py` runs DeepSeek-V4.1-Flash
text-only on six CUDA GPUs (settings in `gpu_config.py`): a native DP6/EP6
control, then 2A4F over `DeepEPM2NAFDConnector` with the gate on Attention and
the FFN on the standalone FFN service. Each case runs two rounds of 10
concurrent arithmetic requests, then GSM8K. As in the DSV4 DeepEP M2N suite,
vLLM picks the experts kernel, and the AFD eager and graph cases compare every
generated token's top-20 logprobs with the control's; the DSpark case instead
requires every Attention engine to keep at least 20% of its GSM8K draft tokens.
To run one AFD case from the module CLI, set
`AFD_GPU_DSV4_E2E_NATIVE_REFERENCE` to a finished control run's output path;
without it, the case is a debug run.

| Scenario | Shape | Devices |
| --- | --- | ---: |
| `baseline-dsv41-flash-eager-dp6` | native DP6/EP6, eager; the logprob control | 6 |
| `afd-dsv41-flash-deepep-m2n-faas-eager-2a4f` | Attention DP2, FFN service EP4, eager | 6 |
| `afd-dsv41-flash-deepep-m2n-faas-graph-2a4f` | the same with `FULL_DECODE_ONLY` graphs (bucket 8) | 6 |
| `afd-dsv41-flash-deepep-m2n-faas-dspark-graph-2a4f` | the graph case with DSpark on Attention (bucket 48: 8 requests of 6 tokens) | 6 |

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu AFD_E2E_DEVICES=0,1,2,3,4,5
export AFD_GPU_E2E_MODEL=/path/to/DeepSeek-V4.1-Flash

python -m pytest -q -s tests/e2e/models/deepseek_v41_flash/test_gpu.py
```

Attention keeps the Engram tables (about 190 GiB) in host memory: give the
host or pod a memory-backed `/dev/shm` of at least 200 GiB. Defaults: API/AFD
ports `19580`/`6467`, startup timeout `3600s` (`AFD_GPU_DSV41_E2E_API_PORT`,
`AFD_GPU_DSV41_E2E_AFD_PORT`, `AFD_GPU_E2E_STARTUP_TIMEOUT`).

## DSV4 Flash DSpark core cases (local A3)

`tests/e2e/models/deepseek_v4_flash/test_dspark_npu.py` runs three opt-in
multi-deployment acceptance cases on DeepSeek-V4-Flash W4A8 (5 speculative
tokens, `max_model_len=4096`, `max_num_batched_tokens=512`, prefix caching off,
fixed serial + concurrent + abort workloads):

| Case ID | Devices | Placement and comparison |
| --- | ---: | --- |
| `afd-dspark-eager` | 6 | Attention DP2/TP1 + FFN EP4/TP1 eager vs same A/F without DSpark |
| `afd-dspark-graph` | 6 | Attention target/draft `FULL_DECODE_ONLY` + FFN `FULL` vs qualified DSpark eager (`AFD_DSPARK_EAGER_REFERENCE` optionally reuses a matching run) |
| `pd-afd-dspark-graph` | 10 | Native Prefill TP4 + MooncakeHybridConnector/proxy + A/F graph vs PD+A/F without DSpark |

On A3, the plugin puts the active vLLM-Ascend vendor and AFD ahead of
inherited vendors after Ascend registers its kernels. Native PD
Prefill selects the [`afd_ascend_ops` entry point](../../docs/configuration.md)
for this setup and keeps native model registration. Reinstall the plugin
after updating its entry points.

```bash
export AFD_E2E_BACKEND=npu
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9   # A, F, then P order
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-W4A8
export HCCL_IF_IP='<local-communication-ip>' HCCL_SOCKET_IFNAME=eth0

timeout --signal=TERM --kill-after=300s 21600s \
  python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_dspark_npu.py
```

Overrides: `AFD_NPU_E2E_VLLM_BIN`, `AFD_NPU_DSPARK_E2E_API_PORT`,
`AFD_NPU_DSPARK_E2E_AFD_PORT`, `AFD_NPU_E2E_STARTUP_TIMEOUT`.

## Run with the Codex skill

The repository includes the [`run-e2e`](../../.agents/skills/run-e2e/SKILL.md)
skill. Provide `HF_HOME` and `AFD_E2E_BACKEND` (plus optional `AFD_E2E_DEVICES`
and local model path) when invoking it.

# End-to-End Tests

Hardware E2E suites for DeepSeek-V2-Lite (GPU/NPU), Qwen3 MoE (GPU), Qwen3.6
MoE (CUDA text-only), and DeepSeek-V4-Flash (CUDA/NPU). All 65
single-deployment definitions (52 CUDA: 22 V2-Lite, 13 Qwen3 MoE, 9 Qwen3.6
MoE, 8 DSV4 Flash; 13 NPU: 7 V2-Lite, 3 DSV4 Async CAM, 3 DSV4 Sync CAMP2P)
plus 10 GPU multi-pod entries use model-local `cases.py` builders; CI selects
16 unique node IDs across ready/merge (7) and weekly (9) gates.

For harness architecture, MRV2/Hash probes, Case extension rules, accuracy
invariants, and shutdown policies, see the
[E2E testing design](../../docs/design/module/e2e_testing.md). For multi-pod
coordination and layouts, see [multi-pod E2E](multi_pod/README.md).
For transport-only checks, see [Async CAM operator validation](operators/README.md)
and [Ascend 950 CAM V2 Poll measurements](operators/cam_v2_poll_performance.md).

## Prerequisites and environment

Run from the repository root with `vllm`, `pytest`, `afd_plugin`, `lm_eval`,
`datasets`, and `huggingface_hub` installed (`uv sync --group dev --group e2e-tests`;
NPU also needs `torch_npu`). Tests run sequentially and never skip.

Key environment variables:

| Variable | Meaning |
| --- | --- |
| `AFD_E2E_BACKEND` | `gpu` or `npu`. |
| `AFD_E2E_DEVICES` | Comma-separated device IDs (default `0,1,2,3` for 4-device gates; 2A1F uses the first 3). |
| `AFD_GPU_E2E_MODEL` / `AFD_NPU_E2E_MODEL` | Local checkpoint path; when unset, V2-Lite / Qwen suites download into `HF_HOME` (DSV4 suites require an explicit local path). |
| `HF_HOME` | Hugging Face cache root; set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` for offline runs. |
| `AFD_GSM8K_LIMIT` / `AFD_GSM8K_THRESHOLD` | Local debug overrides (`all` runs all 1319 samples). Lowering either marks the run as debug and fails pytest acceptance. |
| `AFD_E2E_API_PORT_BASE` / `AFD_E2E_AFD_PORT` | Offset API (default `8000`) and AFD rendezvous ports on shared hosts. |

Default GSM8K settings: 8-shot, `max_model_len=4096`, first 7 samples (DBO
floors at 24 samples with 12 concurrent requests; V2 DP2 eager/DBO comparison
uses 128 samples). Minimum exact-match threshold: `0.27` (`0.25` for V2-Lite
smoke runs up to 24 samples).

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

GPU ready/merge gate (7 cases):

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
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-dbo-dp2]"
```

NPU manual validation (4 cases; select the P2P entry or explicit node IDs):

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

Requires four SM90+ GPUs and `afdEP-comm` (see
[DeepEP M2N installation](../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation)).
All cases run 2A2F with `compute_gate_on_attention=true`:

| Scenario | Attention | Execution |
| --- | --- | --- |
| `afd-deepep-m2n-eager-2a2f` | DP2 x TP1 | Eager |
| `afd-deepep-m2n-graph-2a2f` | DP2 x TP1 | `FULL_DECODE_ONLY` graph |
| `afd-deepep-m2n-graph-dbo-2a2f` | DP2 x TP1 | `FULL_DECODE_ONLY` graph + DBO (weekly CI for Qwen3 MoE) |
| `afd-deepep-m2n-eager-tp2-2a2f` | DP1 x TP2 | Eager |
| `afd-deepep-m2n-graph-tp2-2a2f` | DP1 x TP2 | `FULL_DECODE_ONLY` graph |

- **Qwen3-30B-A3B** (`test_qwen3_moe_deepep_m2n`) and **DeepSeek-V2-Lite**
  (`test_deepseek_v2_lite_deepep_m2n`) cover all five scenarios;
  `test_qwen3_moe_deepep_m2n_ffn_service` and
  `test_deepseek_v2_lite_deepep_m2n_ffn_service` run the eager, graph,
  graph+DBO, and graph-tp2 twins (`afd-deepep-m2n-faas-*-2a2f`) on the
  [standalone GPU FFN service](../../docs/gpu/STANDALONE_FFN_SERVICE.md).
  DeepSeek-V2 has no FFN-only shell yet, so the service loads its role-aware
  AFD model.
- **Qwen3.6-35B-A3B** (`test_qwen3_6_deepep_m2n` and
  `test_qwen3_6_deepep_m2n_ffn_service`) runs eager, graph, and graph-tp2
  text-only (`--language-model-only`), without DBO (GDN DBO is unsupported).
- Two-pod layouts (`2A0F,0A2F` and `1A1F,1A1F`) live in
  `tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py`; see
  [multi-pod E2E](multi_pod/README.md) and
  [`.agents/skills/run-e2e/resources/k8-multi-pod.md`](../../.agents/skills/run-e2e/resources/k8-multi-pod.md).
  For connector-only device tests without a model, see [GPU device tests](../gpu/README.md).

```bash
export AFD_E2E_BACKEND=gpu AFD_E2E_DEVICES=0,1,2,3
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n_ffn_service
python -m pytest -q -s tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n
python -m pytest -q -s tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite_deepep_m2n_ffn_service
python -m pytest -q -s tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6_deepep_m2n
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

Weekly CI runs 9 E2E cases plus `tests/gpu/test_deepep_m2n_gpu.py`:

```bash
# Qwen3 MoE P2P (4 cases: baseline-graph, afd-{eager,graph,graph-dbo}-2a1f)
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe

# Qwen3.6 MoE P2P text-only (3 cases: baseline-graph, afd-{eager,graph}-2a1f; GDN DBO unsupported)
python -m pytest -q -s tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6

# DeepSeek-V2-Lite 2A1F graph+DBO and Qwen3 MoE DeepEP M2N graph+DBO
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a1f]" \
  "tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n[afd-deepep-m2n-graph-dbo-2a2f]"
```

Export `AFD_GSM8K_LIMIT=all` locally for a full 1319-sample evaluation.

## DSV4 Flash CUDA qualification

`tests/e2e/models/deepseek_v4_flash/test_gpu.py` qualifies DeepSeek-V4-Flash on
CUDA with synchronous `P2pNcclAFDConnector` (gate on FFN, 4096 context, 1024
batch budget, `kv-cache-dtype=fp8`, prefix caching off). Each case runs two
rounds of 10 concurrent arithmetic requests (verifying Hash-router token-ID
freshness across replay) followed by GSM8K:

| Suite | Scenarios | Devices |
| --- | --- | ---: |
| `test_deepseek_v4_flash_gpu` | `baseline-dsv4-flash-{eager,graph}` (DP2/EP2), `afd-dsv4-flash-{eager,graph}-2a2f` | 2 / 4 |
| `test_deepseek_v4_flash_gpu_dbo` | `baseline-dsv4-flash-{eager,graph}-dbo`, `afd-dsv4-flash-{eager,graph}-dbo-2a2f` | 2 / 4 |

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu AFD_E2E_DEVICES=0,1,2,3
export AFD_GPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash

python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu
python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu_dbo
```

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
operators before running. For qualification runs, retain `git rev-parse HEAD`,
`pip freeze`, `npu-smi info`, CANN `version.cfg`, native `sha256sum`, and the
pytest artifact directory (`run.json`, role logs, `evaluation/`).

## DSV4 Flash async CAM on Ascend 950 (local, 8 NPUs)

`afd-dsv4-flash-async-cam-dp2tp2-ep4` uses four Attention ranks (DP2/TP2)
and four FFN ranks (EP4/TP1). Both roles use eager ModelRunnerV2. Attention
computes routing and shared experts, sends BF16 rows and applies top-k
weights during CombineRecv. FFN runs native W4A8MXFP on the layer/expert
groups in each AFD_ASYNC slice, deriving MX block scales from the BF16 activations. The
transport and executor are shipped in the same plugin wheel.
Use vLLM `0.34.0 / 62d4bc3c` and vLLM-Ascend `7dcdb690`
on both roles. The worker checks the versions and source provenance before HCCL
setup. Preserve the run directory on a host volume for the CANN logs, packaged
kernel objects and exact-answer evaluation.
[Build, preflight and board instructions](../../recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/ascend950_afd_async.md)

Provide eight device IDs, the local FP4 checkpoint and the routable interface
of the assigned node. The test starts both roles, issues ten overlapping
requests, checks the exact sums 19â€“28 and `finish_reason=stop`, and requires
strict cleanup. Run it from the matching checkout with the extension installed
in place, or from a tests-only harness alongside an installed wheel.

```bash
export AFD_E2E_BACKEND=npu AFD_E2E_DEVICES=0,1,2,3,4,5,6,7
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash
export HCCL_IF_IP='<advertised-communication-ip>'
export HCCL_SOCKET_IFNAME='<communication-interface>'
python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py::test_deepseek_v4_flash_async_cam[afd-dsv4-flash-async-cam-dp2tp2-ep4]'
```

The run records `run.json`, `evaluation/completions.json` and both service
logs. The evaluation also checks AFD_ASYNC registration on Attention ranks 0â€“3
and FFN ranks 4â€“7, and MXFP4 executor selection on every FFN rank.
`AFD_CAM_OP_IO_LOG=1` adds AFD_ASYNC transfer shapes and slice diagnostics.
On fork build `b01e6d8`, ten concurrent responses passed the answer checks.
The standalone model run shut down gracefully. The combined run required forced
Attention cleanup and reported two FFN shutdown warnings. Repeat this case with
the wheel built from this PR to qualify the renamed bindings.
[0.34 board report](https://github.com/GuangyuZhu04/afd-plugin/tree/a86faab99a4ba46537501b45d2131d79ff8b6d3f/docs/testing/ascend950_umdk_flash_v034_sas_fix_20261130)

## Async CAM service recovery (local A3)

The [recovery suite](recovery/test_async_cam_recovery_npu.py) uses an installed
DeepSeek-V4-Flash ModelSlim W4A8 checkpoint, matching 910C operators (including
MegaPull), Linux process titles and pidfds. It starts its own services and
kills selected process groups. Run serially on dedicated devices, outside
the four-device PR gate. See [fixed-slot recovery](../../docs/configuration.md#fixed-slot-recovery)
for deployment constraints.

| ID | DIEs | Checks |
| --- | ---: | --- |
| `cold-start` | 6 | With recovery disabled, check that control routes are absent and compare both independent Attention endpoints with global DP numbering, EP weight filter on and off. |
| `push-eager` | 8 | TP1 streaming A1 loss with `pause=false`, then streaming F1 loss with the default pause. A fresh TP2 deployment replaces A1 and F1 together. |
| `pull-eager` | 6 | TP1 MegaPull A1 replacement. |
| `push-dbo` | 6 | TP1 eager double microbatch, FULL FFN, concurrent streaming F1 loss. |
| `push-sp` | 8 | One DP2/TP2 Attention service with FlashComm1 and decode graphs, FULL FFN, streaming F1 loss. |
| `push-async` | 6 | TP1 eager async scheduling, concurrent streaming F1 loss. |
| `push-dspark` | 6 | TP1 target and draft graphs, FULL FFN, streaming F1 loss. Requires a DSpark checkpoint with draft weights and configuration. |
| `push-graph` | 8 | TP1 FULL F1 replacement, then TP2 FULL_DECODE_ONLY A0 and streaming F1 replacements in succession. |

```bash
export AFD_E2E_BACKEND=npu AFD_E2E_DEVICES=0,1,2,3,4,5,6,7
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-W4A8
export HCCL_SOCKET_IFNAME=eth0 HCCL_IF_IP='<local-communication-ip>'
# For the single-layer MTP checkpoint, exclude DSpark:
python -m pytest -q -s tests/e2e/recovery -k 'not dspark'
# With a matching DSpark checkpoint, select the draft case separately:
AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-DSpark-W4A8 python -m pytest -q -s tests/e2e/recovery -k dspark
# Or select one case:
python -m pytest -q -s 'tests/e2e/recovery/test_async_cam_recovery_npu.py::test_async_cam_recovery[push-graph]'
```

The listed scenarios use six devices for TP1 and eight for TP2.
Assign devices in A0, A1 (when present),
F0, F1 order, ascending within each service. Each Attention owns one DP
replica except in `push-sp`; each FFN owns two EP ranks. Reserve four consecutive API ports,
the same ports plus 10000 for DP RPC and three consecutive AFD Store ports.
Use the common port overrides above. For a host preview use the
[inspection command](#inspecting-cases-and-host-integration-tests) with
`tests.e2e.recovery.cases`, the desired ID, `--device-backend npu` and the
corresponding devices.

Keep `run.json` and the per-stage launches, logs, identity records, topology
targets, status and responses under the pytest temporary directory. Successful
rounds require unchanged survivor identities and identical text, token IDs
and finish reasons against cold start. For the online A1 replacement,
`pending/` records a fresh A0 completion matching cold start after survivor
notification, while the change is pending and the old stream is still live.
Interrupted streams must end in
`abort` and `[DONE]`. Batch sizes 1, 2 and 4 exercise graph configurations;
responses do not prove request-time replay, byte-identical weights or native
group identity. See [operator cancellation](../npu/README.md#push-receive-cancellation)
for the separate two-device checks.

## DSV4 Flash sync CAMP2P concurrent requests (local, 4, 8, or 16 NPUs)

Three local-only scenarios run DeepSeek-V4-Flash over synchronous
`CAMP2pAFDConnector` (plugin `a2e`/`e2a` operators, no CAM vendor package):

| Scenario | Host | Deployment | Devices |
| --- | --- | --- | ---: |
| `afd-dsv4-flash-sync-camp2p-2a2f` | A5 (950) | Attention DP2/TP1 + FFN DP2/TP1, gate on FFN, `FULL_DECODE_ONLY` (capture 16), 4096 context, DBO off | 4 |
| `afd-dsv4-flash-sync-camp2p-mxfp8-4a4f` | A5 (950) | Attention DP4/TP1 + FFN DP4/TP1, gate on Attention, `quant_mode=4` (MXFP8), `FULL_DECODE_ONLY` (capture 16), 3072 batch tokens, DBO off, answer checking enabled | 8 |
| `afd-dsv4-flash-sync-camp2p-8a8f` | A3 (910C) | Attention DP2/TP4 + FFN DP8/TP1, gate on FFN, eager, 8192 context | 16 |

Build operators for the target SOC first (`SOC_VERSION=ascend950` on A5, `910c`
on A3). Device order is role-defining (Attention dies first, then FFN).

- **Smoke limits (`2a2f` and `8a8f`)**: check 10 concurrent nonempty finished
  responses without exact-answer matching. **Known limitation: A5 `2a2f`
  produces incorrect concurrent answers even with DBO off; A3 `8a8f` answer
  correctness is unverified.**
- **MXFP8 acceptance (`mxfp8-4a4f`)**: enables answer checking; requires an A5
  host, FP8-activation checkpoint, and an `a2e` operator built with `x_scale`
  and `quant_mode`.

```bash
export AFD_E2E_BACKEND=npu
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash

# A5 2a2f (Attention 2,3; FFN 0,1)
AFD_E2E_DEVICES=2,3,0,1 python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-2a2f]'

# A5 MXFP8 4a4f (Attention 0-3; FFN 4-7)
AFD_E2E_DEVICES=0,1,2,3,4,5,6,7 python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-mxfp8-4a4f]'

# A3 8a8f (Attention 0-7; FFN 8-15; requires HCCL_IF_IP and HCCL_SOCKET_IFNAME)
AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
HCCL_IF_IP='<local-communication-ip>' HCCL_SOCKET_IFNAME=eth0 \
python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-8a8f]'
```

Defaults: API ports `19380`/`19381`, AFD port `6456`, startup timeout `1800s`
(override via `AFD_NPU_DSV4_SYNC_E2E_API_PORT`, `AFD_NPU_DSV4_SYNC_E2E_AFD_PORT`,
`AFD_NPU_E2E_STARTUP_TIMEOUT`, `AFD_NPU_E2E_VLLM_BIN`).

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

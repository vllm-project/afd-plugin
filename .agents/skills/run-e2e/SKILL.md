---
name: run-e2e
description: Use when the user asks to run, validate, or diagnose the AFD plugin's DeepSeek-V2-Lite GPU/NPU, Qwen3 MoE GPU, Qwen3.6 MoE CUDA (through the Qwen3.5/3.6 adapter family), Gemma 4 MoE CUDA, or four-card Ascend 950DT DeepSeek-V4-Flash end-to-end tests, including PR-gate E2E, GSM8K-7 accuracy, graph, eager, DBO, or 2A2F scenarios.
---

# Run AFD E2E Tests

## Scope

Run one of the model suites:

- `tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py` on GPU or NPU
- `tests/e2e/models/qwen3_moe/test_qwen3_moe.py` on GPU
- `tests/e2e/models/qwen3_6/test_qwen3_6.py` on CUDA (text-only Qwen3.6
  evidence for the Qwen3.5/3.6 adapter family)
- `tests/e2e/models/gemma4/test_gemma4.py` on CUDA (text-only Gemma 4
  26B-A4B; DeepEP M2N on the standalone FFN service only)

For a complete **four-card 950DT** request, follow the
[serial E2E commands](../../../tests/e2e/README.md#four-card-ascend-950dt)
and [Mega reservation procedure](../../../docs/npu/MEGA_QUALIFICATION.md#environment-and-shared-machine-reservation).
Use seven V2-Lite pytest IDs, V4-Flash sync 2A2F, both Mega 2A2F TP1
pytest IDs, and the two separate CLI scenarios `afd-eager-dbo-2a2f` and
`afd-dsv4-flash-mega-eager-2a2f`. Run all three Mega entries under the
device guard. Keep the four-case V2-Lite gate for requests limited to that gate.

To split a scenario's ranks across multiple pods/nodes on a Kubernetes
cluster instead of running single-process, see
`resources/k8-multi-pod.md`.

DeepSeek-V2-Lite on GPU has eleven gate scenarios:

- `baseline-graph`
- `afd-v2-eager-dp2` and `afd-v2-graph-dp2`
- `afd-v2-eager-tp2` and `afd-v2-graph-tp2`
- `afd-v2-eager-dbo-dp2` and `afd-v2-graph-dbo-dp2`
- `afd-deepep-m2n-nccl-{eager,graph,graph-dbo,graph-tp2}-2a2f`
  (`test_deepseek_v2_lite_deepep_m2n_nccl`, DeepEP M2N on the NCCL transport)

The V2 DP2 cases replace the duplicate GPU 2A2F cases. NPU retains its four
DeepSeek gate cases: `baseline-graph`, `afd-eager-2a2f`, `afd-graph-2a2f`,
and `afd-graph-dbo-2a2f`. Qwen3 MoE retains four GPU cases: baseline plus
AFD eager, graph, and graph+DBO on 2A1F. Qwen3.6 MoE retains three: baseline
plus AFD eager and graph on 2A1F. Qwen3.5/3.6 GDN DBO is unsupported.

Ordinary cases evaluate the first 7 GSM8K samples, with the existing
24-sample minimum for DBO and for every Gemma 4 case. GPU `afd-v2-eager-dp2`, `afd-v2-eager-dbo-dp2`
and `afd-v2-graph-dbo-dp2` retain 128 samples, concurrency 12,
`max_num_seqs=8` and the 0.27 accuracy threshold; the NCCL eager and graph DBO
cases use the same samples, concurrency and threshold. GPU cases check accuracy,
service liveness and cleanup. AFD GPU graph/DBO cases also use a test-only
worker extension: after readiness, native collective RPC resets Attention
counters and a shared marker arms FFN at its next call entry. Attention reports
through RPC after evaluation; a completion marker requests FFN summaries through
its existing periodic worker health RPC. The harness waits up to 30 seconds for
every rank while checking service liveness before teardown. The markers are
removed after process cleanup; the FFN daemon does not service HTTP utilities. All Attention/FFN ranks must
execute the requested feature. DBO requires matching two-stage A/F layouts;
graph+DBO requires consecutive completed replays of the same layout. Dummy/profile/
capture work and empty second microbatches do not qualify.
Pure eager and native baseline cases do not load the probe,
and performance comparisons omit it. No per-step logging or runner identity
checks are used. On Ascend, verify the per-rank live counters on both
roles for V2-Lite graph and DBO. For Mega DBO verify both Attention ranks
during the concurrent decode phases and prefill. The fused FFN uses one lane.

DeepSeek 2A2F cases use 2 Attention ranks and 2 FFN ranks.
`baseline-graph` uses native DP4/TP1/EP4. The 2A1F cases (`afd-eager-2a1f`,
`afd-graph-2a1f`, `afd-graph-dbo-2a1f`) use 2 Attention ranks and 1 FFN rank.
DeepSeek-V2-Lite 2A1F eager/graph are local-only; its Graph + DBO case
also runs in weekly CI. All Qwen3 MoE and Qwen3.6 MoE 2A1F scenarios are
suite gate scenarios.

## Workflow

### 1. Select the backend

Honor an explicit backend. Otherwise inspect nvidia-smi -L and npu-smi info.
If both are available, ask which to use. If neither is available, stop.

### 2. Validate prerequisites

Before starting pytest, confirm:

- AFD_E2E_DEVICES contains the device IDs required by test cases.
- V4-Flash uses a local checkpoint. For suites with automatic download,
  supply a local path, a populated cache or a reachable model repository.
- The selected vllm command runs.
- pytest, afd_plugin, lm_eval, datasets, and huggingface_hub are importable.
  Use the project dependency groups for the harness. Preserve the
  [pinned Ascend environment](../../../docs/installation.md#ascend-npu-installation)
  and its device-specific packages on NPU.
- HF_HOME points to the Hugging Face cache used for GSM8K and model weights.
- For offline runs, verify the local checkpoints and cached GSM8K data
  before startup, then set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`.
  For downloads check `HF_ENDPOINT` first. The lm-eval process defaults
  to `https://hf-mirror.com` when unset.
- GPU: the selected devices are visible to CUDA.
- NPU: torch_npu and the Ascend runtime work.

`lm_eval` is declared in the `e2e-tests` uv dependency-group in
`pyproject.toml` and pinned in `uv.lock` (and baked into the CI image), so
the runner never needs an ad-hoc `pip install` for it. This keeps E2E runs
reproducible and removes a manual setup step every runner environment used
to require by hand.

Fail before pytest when a prerequisite is missing; never turn it into a skip.

Set `HF_HOME` before each run. Confirm the evaluator and serving processes
can read the selected cache.

### 3. Configure the run

For GPU:

~~~bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu
export AFD_E2E_DEVICES=0,1,2,3
# Optional if the model is already local:
# export AFD_GPU_E2E_MODEL=/path/to/model
# Optional: export AFD_GPU_E2E_VLLM_BIN=/path/to/vllm
~~~

For NPU:

~~~bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=npu
export AFD_E2E_DEVICES=0,1,2,3
# Optional if the model is already local:
# export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V2-Lite
# Optional: export AFD_NPU_E2E_VLLM_BIN=/path/to/vllm
~~~

Device order defines roles: DeepSeek DP2 cases use the first two devices
for Attention DP2/TP1 and the last two for FFN DP2/TP1/EP2. The P2P TP2 cases
(`afd-v2-*-tp2`) use DP1/TP2 on both roles. The M2N TP2 case uses DP1/TP2 for
Attention and DP2/TP1/EP2 for the FFN. `baseline-graph` uses the first four for
native DP4/TP1/EP4.
The 2A1F scenarios use the first
two for Attention and the third for FFN (the gate topology for Qwen3 MoE and Qwen3.6 MoE).

### 4. Run

From the repository root, stream output in the foreground. For the GPU
DeepSeek-V2-Lite gate (`AFD_E2E_BACKEND=gpu`):

~~~bash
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
~~~

For the existing NPU DeepSeek gate (`AFD_E2E_BACKEND=npu`):

~~~bash
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[baseline-graph]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-eager-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a2f]"
~~~

For Qwen3 MoE on GPU, run:

~~~bash
python -m pytest -q -s \
  tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe
~~~

For the Qwen3.6 MoE P2P cases on CUDA, run:

~~~bash
export AFD_E2E_BACKEND=gpu
export AFD_E2E_DEVICES=0,1,2,3
export AFD_GPU_E2E_MODEL=/path/to/Qwen3.6-35B-A3B
python -m pytest -q -s \
  tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6
~~~

The Qwen3.6 suite uses `Qwen/Qwen3.6-35B-A3B` and selects native vLLM V2
for every GPU runner invocation, including the baseline. FFN remains
connector-driven; there is no GPU V1 fallback. Qwen3.5/3.6 GDN DBO is
unsupported under native hybrid/multimodal validation. Earlier H20 Graph +
DBO and recurrent-state/CUDA Graph parity results describe the removed
adapter and are historical evidence only. The suite passes
`--language-model-only` to every runner invocation. It is CUDA-only and
text-only: `baseline-graph` is native DP4/TP1/EP4, while the AFD scenarios are
synchronous 2A1F with Attention on the first two devices and FFN on the third.
Multimodal, NPU, asynchronous, pipeline-parallel, and multi-node execution are
not covered; quantization is unverified. DeepEP M2N 2A2F runs in the separate
`test_qwen3_6_deepep_m2n` and `test_qwen3_6_deepep_m2n_ffn_service` entries,
which need four SM90 or newer GPUs and afdEP-comm.

For Gemma 4 on CUDA, run the native controls, then the DeepEP M2N cases,
which need four SM90 or newer GPUs and afdEP-comm:

~~~bash
export AFD_E2E_BACKEND=gpu
export AFD_E2E_DEVICES=0,1,2,3
export AFD_GPU_E2E_MODEL=/path/to/gemma-4-26B-A4B-it
python -m pytest -q -s tests/e2e/models/gemma4/test_gemma4.py::test_gemma4
python -m pytest -q -s \
  tests/e2e/models/gemma4/test_gemma4.py::test_gemma4_deepep_m2n_ffn_service
# Optional: the assistant path; unset downloads it from the Hub.
export AFD_GPU_E2E_MTP_MODEL=/path/to/gemma-4-26B-A4B-it-assistant
python -m pytest -q -s \
  tests/e2e/models/gemma4/test_gemma4.py::test_gemma4_deepep_m2n_mtp
~~~

The Gemma 4 suite uses `google/gemma-4-26B-A4B-it` and passes
`--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'` to every runner
invocation and to the FFN service. `baseline-{eager,graph}` are native
DP4/TP1/EP4 without the preset's 8-token batch budget; the AFD cases are 2A2F
with the FFN role on the standalone FFN service (eager, graph and graph + DBO,
plus graph + MTP in `test_gemma4_deepep_m2n_mtp`, with the MTP assistant
`google/gemma-4-26B-A4B-it-assistant` on Attention, which then runs Triton
attention) and have no `vllm serve` twin and no Attention TP2.

Do not add backend markers or run scenarios in parallel; they share devices.

For the local DeepSeek-V2-Lite 2A1F cases, run the same pytest entrypoint with
`[afd-eager-2a1f]`, `[afd-graph-2a1f]`, or `[afd-graph-dbo-2a1f]`.

On cancellation, forward SIGTERM and allow over 90 seconds for cleanup.

### 5. Report

For the four-card 950DT selection report 10 pytest and two CLI outcomes,
the sample counts, live graph and DBO evidence, port and device cleanup,
and any forced worker exits. Distinguish default-size E2E from a separate
full GSM8K run (`export AFD_GSM8K_LIMIT=all` on this revision).

Success means all selected cases pass with zero skips: eleven for the GPU
DeepSeek gate; four for the NPU DeepSeek gate or GPU Qwen3 MoE suite;
three for the GPU Qwen3.6 MoE suite; for Gemma 4, two native, three on the
FFN service and one with MTP.
The DeepSeek P2P entry collects 13 cases on GPU or seven on NPU. Its separate
DeepEP M2N and FFN service entries, `test_deepseek_v2_lite_deepep_m2n` and
`test_deepseek_v2_lite_deepep_m2n_ffn_service`, add ten GPU-only IDs (five
each) even to an unfiltered NPU collection; select the intended entry or
node IDs rather than running an unfiltered module.
GPU multi-pod entries now invoke the model module's `multi-pod` subcommand;
follow the linked Kubernetes walkthrough for local checkpoint paths, per-pod
acceptance records and the existing workload-only evidence scope.
Report the actual selected count, failed scenario, first
actionable error, and cleanup status. Any skip is a gate failure.

## Environment reference

| Variable | Backend | Required |
|---|---|---|
| AFD_E2E_BACKEND | both | yes: gpu or npu |
| AFD_E2E_DEVICES | both | yes: four unique IDs for the default suite |
| AFD_GPU_E2E_MODEL | GPU | no; downloads the selected suite's model when unset |
| AFD_GPU_E2E_VLLM_BIN | GPU | no; defaults to vllm |
| AFD_NPU_E2E_MODEL | NPU | V4-Flash requires a local path. V2-Lite can download its checkpoint if the variable is unset. |
| AFD_NPU_E2E_VLLM_BIN | NPU | no; defaults to vllm |
| HF_HOME | both | recommended; HF dataset/model cache |
| HF_ENDPOINT | both | Check or override the lm-eval default only when downloading. Offline runs require cached data. |

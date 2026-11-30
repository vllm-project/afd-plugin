# End-to-End Tests

These tests validate DeepSeek-V2-Lite on real GPU or Ascend NPU hardware,
Qwen3 MoE on real GPU hardware, and Qwen3.6 MoE through the Qwen3.5/3.6
adapter family on real CUDA hardware.
The DeepSeek-V2-Lite GPU gate runs seven scenarios: `baseline-graph`,
`afd-v2-eager-dp2`, `afd-v2-graph-dp2`, `afd-v2-eager-tp2`,
`afd-v2-graph-tp2`, `afd-v2-eager-dbo-dp2`, and `afd-v2-graph-dbo-dp2`.
The V2 DP2 cases replace the duplicate GPU `afd-eager-2a2f`,
`afd-graph-2a2f`, and `afd-graph-dbo-2a2f` cases. NPU retains those three
2A2F cases plus `baseline-graph`. Qwen3 MoE retains four GPU gate cases:
baseline and AFD eager, graph, and graph+DBO on 2A1F. Qwen3.6 MoE retains
three: baseline and AFD eager and graph on 2A1F. GDN DBO is unsupported.

The single-deployment inventory contains 64 definitions: 52 CUDA cases
(22 DeepSeek-V2-Lite, 13 Qwen3 MoE, nine Qwen3.6 MoE and eight DSV4
Flash) and 12 NPU cases (seven DeepSeek-V2-Lite, two DSV4 Flash Async CAM,
and three DSV4 Flash Sync CAMP2P).
The CUDA counts include the DeepEP M2N and standalone FFN service entries.
CI selects 16 unique node IDs across ready/merge and weekly gates. Definitions,
collected nodes and device acceptance results are different counts.

The ten existing GPU multi-pod entries also use model-local Cases and the
shared local deployment executor. Their existing workload/liveness/cleanup
acceptance is retained; cross-pod execution evidence is not added. The two NPU
multi-pod entries and dedicated FFN/DSpark checks retain their existing path.

Ordinary cases evaluate the first 7 GSM8K samples; DBO cases have a
24-sample minimum and 12 concurrent requests. The GPU DP2 eager/eager-DBO/
graph-DBO comparison retains 128 samples, concurrency 12 and the 0.27
accuracy threshold. GPU cases check accuracy, service liveness and cleanup.
AFD GPU and NPU graph/DBO cases load a test-only worker extension: after readiness
the harness resets Attention counters through native collective RPC, then creates
a shared marker to arm FFN at its next call entry. Attention reports through RPC
after evaluation; a completion marker requests FFN summaries through its existing
periodic worker health RPC. The harness waits for every rank while checking
service liveness, with a 30-second limit, before teardown.
The marker is removed after process cleanup. FFN does not service HTTP utilities.
Every participating rank must report the requested replay or two-stage
execution. Synchronous DBO requires matching A/F layouts; Async CAM verifies
Attention replicas independently because their DP layouts may differ.
graph+DBO requires consecutive completed two-stage replays of the same layout.
Dummy/profile/capture work and empty second microbatches do not qualify.
There is no per-step logging or runner-class
identity check. Pure eager and native baseline cases do not load this extension;
performance comparisons must omit it. NPU synchronous graph+DBO requires
completed joint two-stage replays, rather than separate graph/split counters.
Async DBO requires two nonempty Attention stages during evaluation. If `AFD_E2E_DEVICES` is set, that value
is used as-is; otherwise the defaults are:

- `0,1,2,3` for the gate scenarios. DeepSeek DP2 cases use the first two for
  Attention DP2/TP1 and the last two for FFN DP2/TP1/EP2. GPU TP2 cases use
  DP1/TP2 on both roles. `baseline-graph` uses all four for DP4/TP1/EP4.
- The 2A1F cases use the first two for Attention and the third for FFN,
  leaving the fourth device idle. DeepSeek-V2-Lite eager/graph are local-only;
  its graph+DBO case is selected by weekly CI. Qwen3 MoE selects all three AFD
  modes; Qwen3.6 MoE selects only AFD eager and graph.

Tests run sequentially and must not skip. Every GSM8K evaluation uses 8
few-shot examples and a 4096-token maximum model length.

See the [E2E testing design](../../docs/design/module/e2e_testing.md) before
adding a model or case.

## Case migration and maintenance

All 64 single-deployment entries now use model-local Python Cases through
their existing pytest node IDs. This changes the harness, not their accepted
workloads or coverage. It does not by itself establish device qualification:
report actual CUDA/NPU results, host integration, skips and unexecuted cases
separately. No existing case is removed in this migration.

The extension rules below apply to the migrated Case paths: all single-deployment
entries, including NPU, and the ten GPU multi-pod entries. NPU multi-pod and
dedicated FFN/DSpark executors still use their retained legacy paths; they do not
yet have the same extension contract.

- Define deployment, workload and checks in the model's `cases.py`.
  Collection reads stable IDs; checkpoint and resource binding happens in the
  child process. Shared code receives the model's builder explicitly.
- Reuse `presets.py` for common synchronous eager/decode-graph deployment
  construction. V2 on GPU/NPU, Qwen3 MoE and Qwen3.6 share these presets.
  Models supply their DP/TP layouts, backend, connector, capture size and DBO
  settings; V2 keeps its comparison-specific sequence budget explicitly.
  Presets contain no model IDs, scenario tables, workloads or acceptance rules.
  DSV4 keeps its specialized deployment configuration in its model directory.
- Reuse existing fields, tasks, checks and connector protocols for a new
  combination. Its shared-module diff must be empty. A missing field or
  capability needs an explicit capability extension and affected verification.
- Keep sample counts, thresholds, required concurrency, evidence windows,
  participating ranks and cleanup requirements with the Case. Do not infer
  these from its ID in shared code.
- Preserve existing acceptance before deleting an old branch or helper.
  Migrate active pytest, CLI and dedicated-script callers with their behavior.

For an existing-capability combination on a migrated path, edit the model's
`cases.py` and its stable ID list; add CI/docs selection only where needed.
The common runner,
Case schema, presets, deployment, task/check implementations and probes must have zero
diff for that addition. Implement a new task as a frozen dataclass following
`Task`: `resolve()` applies documented overrides and reports ineligibility;
`execute()` runs the workload and validates its result. Its fields are recorded
as canonical/effective configuration. Model-specific response semantics stay
in the model directory. DSV4's existing two concurrent rounds plus GSM8K are
three declared phases, not runner branches.

The runner resets/opens/closes each observation window once. Graph, DBO and
Hash checks consume the same phase snapshot; Hash freshness references the
preceding declared window. Observation-only phases still require every rank.
Pure eager/baseline cases without required checks do not load a probe; DSV4
AFD eager intentionally retains its required Hash probe.

Deployment owns connector order (sync FFN then Attention; async CAM Attention
then FFN), readiness, pre/post-workload liveness and cleanup. Its explicit
`cleanup_profile` retains the scoped NPU async CAM exception; ordinary cases
use strict cleanup. `Deployment.ffn_service` runs the FFN role as the
standalone FFN service (`torchrun -m afd_plugin.ffn_faas serve`) on one host:
the runner waits for every rank's `/ready`, ends the case with `/stop` on
every rank followed by Attention shutdown, requires the launcher to exit 0 and
every rank's status file to report released resources, and sweeps the
torchrun workers by environment on cleanup. Per-role options, connector configuration, pinned Attention
address and exact compilation settings preserve the existing NPU profiles.
`Deployment.dbo` is the default for its roles. An explicit `Role.dbo` replaces
that default; `Role.dbo=None` inherits it. `DboConfig()` enables DBO with native
runtime thresholds, while an effective value of `None` leaves it disabled.
Commands, probe validation and role logging use `Deployment.dbo_for_role()`;
checks require DBO on each role they name. Async CAM can therefore enable DBO
on Attention alone without requiring it on FFN.

GPU multi-pod entries use the model module's `multi-pod` subcommand and
`build_multi_pod_case()`. Placement and peer coordination stay in `multi_pod`;
the shared deployment executor builds and starts each local role. See the
[multi-pod execution guide](multi_pod/README.md) for the existing workload
settings, result paths and qualification limits. A pod layout does not silently
disable checks from a single-deployment Case.

The legacy runner CLI and launch helpers remain for NPU and dedicated-script
callers. GPU-specific scenario tables, evaluation branches and Hash wrappers
have been retired from that executor. New GPU combinations extend model-local
declarations. Retire remaining legacy helpers only with their active callers.
The Case path uses the shared deployment cleanup; a legacy invocation uses its
retained cleanup. A single run does not execute both paths.

The migrated module CLI also supports inspection and local debug execution:

```bash
python -m tests.e2e.models.deepseek_v2_lite.cases \
  --scenario afd-v2-graph-dp2 --model /path/to/DeepSeek-V2-Lite \
  --device-backend gpu --devices 0,1,2,3 \
  --output-path /path/to/run --describe
```

Remove `--describe` to start the real services. Optional `--vllm-bin`,
`--api-port-base`, `--afd-port` and `--startup-timeout` bind local resources.
`AFD_E2E_API_PORT_BASE` and `AFD_E2E_AFD_PORT` provide the corresponding port
defaults. Device visibility still comes from the allocated environment.

`run.json` records canonical/effective configuration, overrides, resource
bindings, commands, phase results and cleanup. `configuration.eligible` only
describes configuration; `execution.status` also reports actual execution.
Only `acceptance_passed=true` qualifies the fixed scenario. Lowering the
sample count or threshold with `AFD_GSM8K_LIMIT` / `AFD_GSM8K_THRESHOLD` marks
the run as debug, even if its workload succeeds. Increasing samples preserves
the existing larger-workload threshold. The module CLI allows debug execution;
the shared `run_case_entry()` pytest helper rejects an unqualified result.

Required MRV2 checks prepare the probe before launch and store independent
per-phase evidence in `<phase>/mrv2.json`; role logs stay in the run directory.
Linux host harness checks use real child processes, sockets and signals with
stub service/evaluator CLIs. Multi-pod checks also require PyTorch's TCPStore.
They verify orchestration, not device execution:

```bash
python -m pytest tests/e2e/test_runner.py
```

## Run

Run from the repository root. The environment needs `vllm`, `pytest`,
`afd_plugin`, `lm_eval`, `datasets`, and `huggingface_hub` (install
by running `uv sync --group dev --group e2e-tests`). NPU also needs
`torch_npu`.

The selected test downloads/caches `openai/gsm8k` and its Hugging Face model
when the backend model env var is unset. Point `HF_HOME` at a persistent cache
if you want to reuse downloads across runs.

For an existing qualification, first locate the checkpoint from its recorded
run metadata and set the backend model path explicitly. A missing entry in one
cache directory does not establish that the model is absent or expand the
validation scope. When downloads are disallowed, use the existing model/dataset
cache with `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`; report missing assets
instead of preparing new downloads.

GPU:

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu
# Optional: export AFD_E2E_DEVICES=0,1,2,3
# Optional if the model is already local:
# export AFD_GPU_E2E_MODEL=/path/to/model
```

NPU:

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=npu
# Optional: export AFD_E2E_DEVICES=0,1,2,3
# Optional if the model is already local:
# export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V2-Lite
```

Then run the selected model suite:

```bash
# DeepSeek-V2-Lite GPU gate (AFD_E2E_BACKEND=gpu)
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[baseline-graph]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-eager-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-eager-tp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-tp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-eager-dbo-dp2]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-v2-graph-dbo-dp2]"

# DeepSeek-V2-Lite NPU gate (AFD_E2E_BACKEND=npu)
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[baseline-graph]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-eager-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-2a2f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a2f]"

# Qwen3 MoE (P2P cases; run the DeepEP M2N entry separately)
python -m pytest -q -s \
  tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe

# Qwen3.6 MoE (text-only CUDA lane; P2P cases, run the DeepEP M2N entries separately)
export AFD_E2E_BACKEND=gpu
export AFD_E2E_DEVICES=0,1,2,3
export AFD_GPU_E2E_MODEL=/path/to/Qwen3.6-35B-A3B
python -m pytest -q -s \
  tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6
```

Success means seven GPU DeepSeek gate cases, four NPU DeepSeek gate cases,
four GPU Qwen3 MoE P2P cases, five GPU Qwen3 MoE DeepEP M2N cases, or three
GPU Qwen3.6 MoE P2P cases, passed with zero skips.
The DeepSeek `test_deepseek_v2_lite` entry collects 13 cases on GPU and seven
on NPU, including local-only cases. The separate DeepEP M2N and FFN service
entries add nine GPU-only cases (five and four). An unfiltered module
collection includes those nine IDs even on NPU; select the P2P entry or the
required node IDs for an NPU run.

The Qwen3.5/3.6 adapter-family suite uses `Qwen/Qwen3.6-35B-A3B` and
`P2pNcclAFDConnector` on CUDA. The runner now selects native ModelRunnerV2
for every GPU scenario, including the baseline; FFN remains connector-driven.
Earlier V1 hardware records retain their original scope. Qwen3.5/3.6 GDN
DBO is unsupported under native hybrid/multimodal validation. Earlier H20
Graph + DBO and six-cell recurrent-state/CUDA Graph parity results describe
the removed adapter and are historical evidence only.
Every scenario passes `--language-model-only`;
multimodal execution is not covered. `baseline-graph` uses native DP4/TP1/EP4
on four devices. The two AFD scenarios use synchronous 2A1F: Attention on
the first two devices and FFN on the third. The fourth device remains unused
by AFD scenarios. The suite uses eight-shot GSM8K with a 4096-token model
length and a 0.27 minimum exact-match gate: seven samples for baseline,
eager, and graph. NPU, multimodal, pipeline-parallel, asynchronous, and
multi-node execution are not covered; quantization is unverified.
`compute_gate_on_attention=true` runs in the separate
[DeepEP M2N entries](#deepep-m2n-scenarios).

### DeepEP M2N scenarios

`test_qwen3_moe_deepep_m2n` in `tests/e2e/models/qwen3_moe/test_qwen3_moe.py`
runs Qwen3-30B-A3B on `DeepEPM2NAFDConnector` with
`compute_gate_on_attention=true`. Every case uses 2A2F, the smallest layout
with expert parallelism over several FFN ranks: Attention on the first two
devices and FFN DP2 on the other two.

| Scenario | Attention | Execution |
| --- | --- | --- |
| `afd-deepep-m2n-eager-2a2f` | DP2 x TP1 | Eager |
| `afd-deepep-m2n-graph-2a2f` | DP2 x TP1 | `FULL_DECODE_ONLY` graph |
| `afd-deepep-m2n-graph-dbo-2a2f` | DP2 x TP1 | `FULL_DECODE_ONLY` graph + DBO |
| `afd-deepep-m2n-eager-tp2-2a2f` | DP1 x TP2 | Eager |
| `afd-deepep-m2n-graph-tp2-2a2f` | DP1 x TP2 | `FULL_DECODE_ONLY` graph |

`test_deepseek_v2_lite_deepep_m2n` in
`tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py` runs
DeepSeek-V2-Lite through the same five scenarios.

`test_qwen3_6_deepep_m2n` in `tests/e2e/models/qwen3_6/test_qwen3_6.py` runs
text-only Qwen3.6-35B-A3B through the eager, graph and graph-tp2 scenarios,
without DBO. `test_qwen3_6_deepep_m2n_ffn_service` runs the same three with the
FFN side on the standalone FFN service (`afd-deepep-m2n-faas-*-2a2f`, below).

They need four SM90 or newer GPUs and afdEP-comm (DeepGEMM comes with vLLM);
see
[Installation](../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation)
in the connector guide. Weekly CI runs the Qwen3 MoE
`afd-deepep-m2n-graph-dbo-2a2f` scenario; the others are local-only.

```bash
export AFD_E2E_BACKEND=gpu
export AFD_E2E_DEVICES=0,1,2,3
python -m pytest -q -s \
  tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n
python -m pytest -q -s \
  tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6_deepep_m2n
```

`test_qwen3_moe_deepep_m2n_ffn_service` runs the eager, graph, graph + DBO
and Attention TP2 graph deployments (`afd-deepep-m2n-faas-*-2a2f`) with the
FFN side served by the
[standalone GPU FFN service](../../docs/gpu/STANDALONE_FFN_SERVICE.md)
instead of `vllm serve`. Attention launches unchanged. Graph and DBO cases
still require execution evidence from both roles: the service has no vLLM
Worker, so its ranks run `tests.e2e.ffn_service_evidence`, which installs the
same FFN probe and runs the unchanged CLI. It has the same requirements and is
not run by CI.

```bash
python -m pytest -q -s \
  tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n_ffn_service
```

`test_deepseek_v2_lite_deepep_m2n_ffn_service` in
`tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py` runs
DeepSeek-V2-Lite through the same four deployments. DeepSeek-V2 has no
FFN-only shell yet, so the service loads its role-aware AFD model.

`tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py` runs the eager,
graph and graph + DBO cases on two pods in two layouts: one role per pod
(`2A0F,0A2F`) and one Attention and one FFN rank per pod (`1A1F,1A1F`, which
runs afdEP-comm's per-domain mode). Dispatch and combine cross nodes over NCCL
GIN. The pods must be
provisioned first; see
[`.agents/skills/run-e2e/resources/k8-multi-pod.md`](../../.agents/skills/run-e2e/resources/k8-multi-pod.md)
and the [multi-pod runner walkthrough](multi_pod/README.md).

For the connector alone, without a model, see the
[GPU device tests](../gpu/README.md).

### DeepSeek-V2-Lite 2A1F cases

The DeepSeek-V2-Lite ready/merge gate selects 2A2F; weekly CI also runs
2A1F Graph + DBO. The 2A1F eager/graph cases remain local-only. They use the
first two devices for Attention DP2/TP1 and the third for FFN DP1/TP1/EP1,
and evaluate seven GSM8K samples, with the existing 24-sample minimum for DBO.

```bash
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-eager-2a1f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-2a1f]" \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py::test_deepseek_v2_lite[afd-graph-dbo-2a1f]"
```

### GPU ModelRunnerV2 scenarios

The GPU-only ModelRunnerV2 regression matrix contains nine representative
scenarios:

- `afd-v2-eager-1a1f` and `afd-v2-graph-1a1f`
- `afd-v2-eager-dp2` and `afd-v2-graph-dp2`
- `afd-v2-eager-tp2` and `afd-v2-graph-tp2`
- `afd-v2-eager-dbo-dp2` and `afd-v2-graph-dbo-dp2`
- `afd-v2-graph-dbo-tp2` (local-only)

The 1A1F scenarios use two devices and are local-only. DP2 and TP2 use four
devices, split evenly between Attention and FFN. CI selects the non-DBO
DP2/TP2 cases and the two DP2 DBO cases, plus the native baseline, on
`l4_4`. These rows are
regression scenarios, not a production topology allowlist. Other valid DP/TP topologies use the same AFD and native
vLLM topology contracts.

```bash
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v2_lite/test_deepseek_v2_lite.py" \
  -k 'afd-v2'
```

### GPU MRV2 DBO development comparison

The `afd-v2-eager-dbo-dp2` and `afd-v2-graph-dbo-dp2` scenarios cover
the eager and graph DBO paths. Together with `afd-v2-eager-dp2`, these use the same
2A2F DP2/TP1 topology, 128 GSM8K samples, 12 concurrent requests, eight-shot
prompts, and `max_num_seqs=8`. The native token budget, prefix caching,
chunked-prefill and async-scheduling defaults and caller choices are preserved. Only DBO
and graph mode change; the graph row uses `FULL_DECODE_ONLY` with capture size 8.
`AFD_GSM8K_LIMIT` overrides the sample count consistently across the three rows
(with a shared minimum of 24 for diagnostics).

The GPU validator accepts exactly two microbatches at Attention DP1 or
DP > 1; FFN remains connector-driven. See the
[runtime matrix](../../docs/support.md#tested-runtime-matrix)
for tested configurations and known DeepSeek-V2-Lite shutdown failures.
NPU retains the separate eager DBO and graph
constraints documented in the [support matrix](../../docs/support.md#tested-runtime-matrix).
The GPU harness collects bounded per-rank summaries of actual two-stage and
FULL-replay execution during evaluation. Historical hardware records retain
the execution assertions of the test revision that produced them. On vLLM
0.30 the restored summary-based probe was revalidated on four H20s on
2026-10-14 (SLURM 5299):
eager+DBO passed at 40/128 (0.3125) and graph+DBO at 42/128 (0.328125).
Every Attention/FFN DP2/TP1 rank reported completed two-stage execution; the
graph case also confirmed matching A/F layouts and consecutive same-layout
replays. This targeted validation is not a fresh run of those 19 GPU scenarios.
The `afd-graph-dbo-2a1f` case also selects
GPU V2 with a different topology and workload.
These generic MRV2 scenarios remain CUDA-only. NPU native DBO needs separate
model qualification; Async CAM enables it only on Attention.
Representative 300-question results and their limits are recorded in
[PR #425](https://github.com/vllm-project/afd-plugin/pull/425); these comparisons
do not establish numerical equivalence or full-dataset qualification.

### Weekly GSM8K

The weekly pipeline runs nine scenarios: all four Qwen3 MoE cases
(baseline, eager, graph, and graph+DBO), the three Qwen3.6 MoE cases
(baseline, eager, and graph), DeepSeek-V2-Lite `afd-graph-dbo-2a1f`, and the
Qwen3 MoE DeepEP M2N `afd-deepep-m2n-graph-dbo-2a2f`, all with the default
GSM8K sample limit. It also runs the DeepEP M2N device tests
(`tests/gpu/test_deepep_m2n_gpu.py`). To reproduce locally:

```bash
# Qwen3 MoE (all four P2P scenarios)
python -m pytest -q -s tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe

# Qwen3.6 MoE (all three P2P scenarios; GDN DBO unsupported)
python -m pytest -q -s tests/e2e/models/qwen3_6/test_qwen3_6.py::test_qwen3_6

# Qwen3 MoE DeepEP M2N graph+DBO (needs afdEP-comm, see the M2N section)
python -m pytest -q -s \
  "tests/e2e/models/qwen3_moe/test_qwen3_moe.py::test_qwen3_moe_deepep_m2n[afd-deepep-m2n-graph-dbo-2a2f]"
```

For a full 1319-sample run, export `AFD_GSM8K_LIMIT=all` before invoking
pytest. Without `AFD_GSM8K_LIMIT`, these scenarios evaluate the first 7
samples, with the existing 24-sample floor for DBO.

## DSV4 Flash CUDA qualification

`models/deepseek_v4_flash/test_gpu.py` provides separate CUDA qualification
profiles for the synchronous `P2pNcclAFDConnector`. They use CUDA launch
shapes independently of the Ascend W4A8 and HCCL profiles. See the
[runtime matrix](../../docs/support.md#tested-runtime-matrix)
for source-specific hardware validation.

The basic test has four cases:

| Scenario | Execution | Devices |
| --- | --- | ---: |
| `baseline-dsv4-flash-eager` | Native MRV2 eager, DP2/TP1/EP2 | first 2 |
| `baseline-dsv4-flash-graph` | Native MRV2 `FULL_DECODE_ONLY`, DP2/TP1/EP2 | first 2 |
| `afd-dsv4-flash-eager-2a2f` | AFD MRV2 eager, Attention DP2/TP1 and FFN DP2/TP1/EP2 | 4 |
| `afd-dsv4-flash-graph-2a2f` | Same AFD topology with `FULL_DECODE_ONLY` | 4 |

`test_deepseek_v4_flash_gpu_dbo` separately qualifies native and AFD eager/graph
DBO: `baseline-dsv4-flash-eager-dbo`, `baseline-dsv4-flash-graph-dbo`,
`afd-dsv4-flash-eager-dbo-2a2f`, and `afd-dsv4-flash-graph-dbo-2a2f`.
Native feature rejection remains a failure; the harness does not bypass it.
DBO must complete two nonempty live stages on every participating native or
AFD rank. Graph+DBO also requires consecutive matching-layout replays. These
cases do not infer DBO execution from the ten short concurrent requests.

Every case first sends two rounds of ten distinct concurrent arithmetic
requests. Each answer must contain its expected sum eight times and finish
with `stop`; this exercises decode after the first answer token. Both rounds
use the same request shape and fixed capture size 8 while changing input IDs,
to expose stale Hash-router inputs across replay. Each round resets and closes
its own named evidence window, then checks every participating rank before
the next round starts. GSM8K uses a third independent window; its replays
cannot satisfy a missing concurrent-round graph/DBO check. Prefix caching is off.
The NPU profiles retain their own one-round oracle and existing smoke limits.
After the concurrent check, each CUDA case evaluates GSM8K and checks service
liveness and cleanup through the shared runner. Native graph/DBO probes observe
the native runner; AFD graph/DBO probes require evidence from both roles.

Both concurrent rounds of all four AFD CUDA cases compare actual token IDs.
GSM8K has independent Graph/DBO checks without bounded Hash-coverage
requirements. The test-only extension observes native Attention `InputBatch`
inputs and retains the Tensor passed to
`compute_ffn_output` at the first local Hash layer on FFN. During capture it
only retains that reference; after selected successful live eager/replay
transactions it samples at most 16 small transactions per concurrent window,
at most 8 IDs per stage/peer. Samples pair by window, control order, stage and the
connector's existing peer order, trimming FFN padding using Attention's real
token count. Every A/F rank and nonempty DBO stage must match. Before GSM8K,
the second round must contain changed IDs at the same bucket and real size
on every peer/stage. Correct answers or receive-buffer shapes alone do not
satisfy this check. Per-round HTTP diagnostics use `completions-round-1.json`
and `completions-round-2.json`.

FFN health reporting defers while a native call or its evidence submission is
in flight, then publishes on the next existing health RPC after submission.
GPU execution and bounded ID copies run outside the publication lock.

The fixed text profile uses 4096 context, a 1024-token batch budget, up to 8
sequences, chunked prefill, and `kv-cache-dtype=fp8`. It leaves weight
quantization and the device-aware MoE kernel selection to the checkpoint and
target vLLM. AFD keeps gating on FFN and does not enable MegaMoE. Provision the
large Flash checkpoint explicitly with `AFD_GPU_E2E_MODEL`; there is no implicit
model download. See the runtime matrix for tested configurations.

The all-DBO and full-module commands below include native DBO cases,
which require a compatible upstream communication backend.

Within a four-GPU scheduler allocation, use only its assigned device IDs and
run cases sequentially:

```bash
export HF_HOME=/path/to/huggingface
export AFD_E2E_BACKEND=gpu
export AFD_E2E_DEVICES=0,1,2,3
export AFD_GPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash
python -m pytest -q -s \
  tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu

# Qualify DBO independently after the basic cases pass.
python -m pytest -q -s \
  tests/e2e/models/deepseek_v4_flash/test_gpu.py::test_deepseek_v4_flash_gpu_dbo

# Optional full-dataset evaluation instead of the default 7/24-sample smoke.
AFD_GSM8K_LIMIT=all python -m pytest -q -s \
  tests/e2e/models/deepseek_v4_flash/test_gpu.py
```

The baseline uses only the first two devices so its DP/TP/EP dimensions match
each AFD role; it is a correctness control, not an equal-resource performance
comparison. `AFD_GPU_DSV4_E2E_API_PORT`, `AFD_GPU_DSV4_E2E_AFD_PORT`, and
`AFD_GPU_E2E_STARTUP_TIMEOUT` override the default ports (19480/6457) and
1800-second startup timeout. The suite is not automatically added to weekly CI.
Keep GPU/NPU/IPC and scheduler-release evidence with every hardware run.

## DSV4 Flash async CAM concurrent requests (local, 16 NPUs)

`afd-dsv4-flash-async-cam-dp2tp4-ep8` runs Attention DP2/TP4 on the first
eight devices and FFN DP8/TP1/EP8 on the last eight. This is a standalone
Ascend 910C case, outside the four-device PR gate. Use DSV4 Flash W4A8
weights and a DSV4-capable vLLM/vLLM-Ascend runtime with CAM operators.

The fixed deployment uses eager execution, MBT=8192, max-model-len=1048576,
max-num-seqs=16, block-size=128, memory utilization=0.7, and seed=1024.
CAM uses `dynamicQuant=1`, Attention-side gating, and `--enable-dbo`
to enable two native DBO children on Attention. Native DBO requires target-device validation.
The ten short prompts below do not guarantee the native DBO thresholds are
reached. This case retains its original concurrent-answer and cleanup oracle;
DSV4 DSA DBO requires separate live above-threshold qualification.
FlashComm1 is enabled only on Attention. CPU binding and
128-thread weight loading follow the reference prefill scripts. Prefix
caching and KV transfer are not enabled; FFN does not enable native DBO.

After startup, an async HTTP client schedules ten independent chat requests together.
They ask for `12 + 7` through `21 + 7`, with temperature=0, thinking=false,
and max_tokens=256. Every response must contain one nonempty answer and
finish with `stop`; HTTP errors, truncated answers, missing responses, or
non-overlapping request timings fail the case. The test prints all outputs
and saves complete responses and monotonic timestamps in the pytest temporary
directory, including per-request errors and partial results on cancellation.
SIGTERM/SIGINT cancels pending HTTP operations before service cleanup, without
waiting for the request timeout. It does **not** run GSM8K or establish general
model accuracy.
Service liveness and owned-process cleanup are also required to pass.
NPU async CAM cases allow 60 seconds for each vLLM worker, 90 seconds for the
service, and 120 seconds for the test runner to shut down. Equivalent external
launchers should set `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60` and pass
`--shutdown-timeout 90` to both services; a service timeout alone does not
change the worker deadline. Explicit worker environment overrides are retained.
The Case declares these three budgets through `worker_shutdown_timeout_s`,
`shutdown_timeout_s` and `termination_timeout_s`. The worker environment override
is recorded in the effective configuration and overrides alongside the canonical
60-second default. The retained legacy path uses the same default constants.
Attention SIGKILL escalation remains a failure. FFN uses the existing scoped
async CAM cleanup exception.

Earlier vLLM 0.32 runs logged `AsyncLLM`'s `EngineDeadError` after the API client
started shutting down. Record a shutdown-only error as an upstream advisory
only after inference succeeds, every worker group exits gracefully, and process
exit codes and cleanup checks pass. An inference-time error or forced worker
exit still fails.

```bash
export AFD_E2E_BACKEND=npu
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-W4A8
export HCCL_IF_IP='<local-communication-ip>'
export HCCL_SOCKET_IFNAME=eth0
python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py::test_deepseek_v4_flash_async_cam[afd-dsv4-flash-async-cam-dp2tp4-ep8]'
```

Defaults: API ports 19280/19281, AFD rendezvous port 6455, startup timeout
1800 seconds. Override these using `AFD_NPU_DSV4_E2E_API_PORT`,
`AFD_NPU_DSV4_E2E_AFD_PORT`, and `AFD_NPU_E2E_STARTUP_TIMEOUT`.
`AFD_NPU_E2E_VLLM_BIN` selects the executable. Build the plugin-owned 910C
operators before running. Model and all sixteen device IDs must be supplied explicitly; missing setup fails rather than skips.

## DSV4 Flash sync CAMP2P concurrent requests (local, 4, 8, or 16 NPUs)

Three local-only scenarios run DeepSeek V4 Flash over the synchronous
`CAMP2pAFDConnector` — no CAM vendor package, since the plugin's own a2e/e2a
operators carry the activations and the Hash-layer token ids — each at its host's
recorded launch shape:

| Scenario | Host | Deployment | Devices |
| --- | --- | --- | --- |
| `afd-dsv4-flash-sync-camp2p-2a2f` | A5 (Ascend 950) | Attention DP2/TP1 + FFN DP2/TP1, expert parallel, ACL graph (`FULL_DECODE_ONLY`, capture 16), 4096 context, native DBO off, 128-token block, prefix caching off | 4 |
| `afd-dsv4-flash-sync-camp2p-mxfp8-4a4f` | A5 (Ascend 950) | Attention DP4/TP1 + FFN DP4/TP1, gate on Attention, expert parallel, MXFP8 transport (`quant_mode=4`), ACL graph (`FULL_DECODE_ONLY`, capture 16), 4096 context, 3072 batch tokens, native DBO off, 128-token block, prefix caching off | 8 |
| `afd-dsv4-flash-sync-camp2p-8a8f` | A3 (Ascend 910C) | Attention DP2/TP4 + FFN DP8/TP1, expert parallel, eager, 8192 context | 16 |

Build the operators for the target SOC first (`SOC_VERSION=ascend950` on A5,
`910c` on A3). The device list is role-defining — the first `attention_ranks`
entries go to Attention and the rest to FFN, so A5 passes `2,3,0,1` for its
recorded mapping and A3 passes `0-7` for Attention with `8-15` for FFN — and a
list sized for the other host fails rather than skips.

### A5 MXFP8 acceptance case

`afd-dsv4-flash-sync-camp2p-mxfp8-4a4f` covers Attention-side routing, the MXFP8
transport and the FFN consumer in one run: A5 4A4F, `quant_mode=4`, DBO off,
`FULL_DECODE_ONLY`, a 3,072-token batch budget and answer checking enabled. It
needs the A5 host, a checkpoint with FP8 expert activations and an `a2e` operator
built from #444. When the operator probe or the loaded expert quant type does not
match, startup is expected to fail rather than skip. The public CI carries no NPU
lane, so select the case explicitly on the device host:

```bash
set -o pipefail
AFD_E2E_BACKEND=npu AFD_E2E_DEVICES=0,1,2,3,4,5,6,7 \
AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash \
python -m pytest -q -s \
  "tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-mxfp8-4a4f]"
```

Keep `run.json`, both role logs, the answer samples and the Graph artifacts with
the run so a failure can be assigned to startup, answer checking or Graph
execution.

The two FFN-gated profiles (`2a2f` and `8a8f`) are **smoke cases**: the async case's ten concurrent chat requests
(`12 + 7` … `21 + 7`, temperature=0, thinking=false, max_tokens=256) must be served
together, each returning a nonempty answer that finished. Neither compares the
answer with the expected sum — A5 corrupts part of a concurrent batch (below) and
A3 has not been validated against the oracle — and `check_answer` on a profile
turns the exact check back on once its host is validated (as enabled in `mxfp8-4a4f` above).

Deployment differences worth knowing:

- **A5** runs with DBO off, `--block-size 128`, and
  `--no-enable-prefix-caching`; it uses `HCCL_BUFFSIZE=2048`, the plain
  allocator, and no required NIC variable.
- **A3** drops an inherited `HCCL_BUFFSIZE`, sizes its own CAMP2P domains through
  `connector_extra_config`, and requires `HCCL_IF_IP` and `HCCL_SOCKET_IFNAME`.
- `--quantization` is resolved from the checkpoint: A5's FP8/W4A8 checkpoint
  decides, A3's int8 W8A8 loads through `ascend`.
- All three disable `multistream_dsv4_dsa_overlap` and KV transfer; `2a2f` and
  `8a8f` leave the gate on FFN, while `mxfp8-4a4f` computes the gate on Attention.
  Shutdown allows 60 seconds, and the async FFN cleanup exception
  does not apply because no CAM receive is pending.

**Known limitation: A5 produces incorrect answers under concurrent load even
with DBO off.** A3 answer correctness remains unverified. Passing these smoke
cases does not establish synchronous DSV4 correctness. Their profiles and
limitations originate in [PR #359](https://github.com/vllm-project/afd-plugin/pull/359);
they are separate from the V2-Lite and asynchronous DSV4 accuracy evidence
recorded in [PR #425](https://github.com/vllm-project/afd-plugin/pull/425#issuecomment-6063910923).

```bash
export AFD_E2E_BACKEND=npu
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash
# A5: four dies, Attention on 2,3 and FFN on 0,1
export AFD_E2E_DEVICES=2,3,0,1
export HCCL_IF_IP='<local-communication-ip>'   # optional on A5
export HCCL_SOCKET_IFNAME=eth0               # optional on A5
python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-2a2f]'
# A3: sixteen dies, Attention on 0-7 and FFN on 8-15
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_IF_IP='<local-communication-ip>'   # required on A3
export HCCL_SOCKET_IFNAME=eth0              # required on A3
python -m pytest -q -s \
  'tests/e2e/models/deepseek_v4_flash/test_sync_camp2p_npu.py::test_deepseek_v4_flash_sync_camp2p[afd-dsv4-flash-sync-camp2p-8a8f]'
```

Defaults: API ports 19380/19381, AFD rendezvous port 6456, startup timeout
1800 seconds. Override these using `AFD_NPU_DSV4_SYNC_E2E_API_PORT`,
`AFD_NPU_DSV4_SYNC_E2E_AFD_PORT`, and `AFD_NPU_E2E_STARTUP_TIMEOUT`.
`AFD_NPU_E2E_VLLM_BIN` selects the executable. The model and exactly the
scenario's device count must be supplied; a list sized for the other shape
fails rather than skips.

## Run with the Codex skill

The repository includes the [`run-e2e`](../../.agents/skills/run-e2e/SKILL.md)
skill. Open the repository in Codex and ask, for example:

```text
Use run-e2e to run the Qwen3 MoE GPU E2E tests with HF_HOME
/data/huggingface.
```

Provide `HF_HOME` and `AFD_E2E_BACKEND`. `AFD_E2E_DEVICES` is optional; when
unset, the test module picks the defaults above. The model path is optional
when Hugging Face download is available. The skill checks prerequisites, runs
the same four tests, and reports failures and process cleanup.

## NPU async CAM coverage

Async CAM uses layered FFN execution with DeepSeek-V4 W4A8/W8A8. The
DeepSeek-V2-Lite Async CAM smoke and ubatching scenarios have been retired;
see the DeepSeek-V4 Async CAM profile above for the supported NPU entrypoint.

## A3 Async CAM Pull MegaMoE

Issue [#576](https://github.com/vllm-project/afd-plugin/issues/576) is covered by
`afd-dsv4-flash-async-cam-pull-mega-dp2tp4-ep8` in the model-owned `cases.py` and
`test_async_cam_npu.py`. This is the opt-in `CAMAsyncAFDConnector` Pull path on
Ascend A3/910C, using DeepSeek-V4-Flash per-channel W4A8 (or a compatible
per-channel W8A8 checkpoint), sixteen NPU devices, Attention DP2/TP4 and FFN
DP8/TP1/EP8. Both roles receive `ffn_mega_moe=true` and `dynamicQuant=1`.
The existing `afd-dsv4-flash-async-cam-dp2tp4-ep8` remains Mega-off.

Use the [pinned Ascend stack](../../docs/installation.md#ascend-npu-installation)
with vLLM 0.34.0 and build the plugin native operators from the same AFD revision.
Do not substitute A5 CAM async-megamoe operators or the FFN FULL helper (#509).
The new case keeps both roles eager and the existing Attention DBO setting.
Its test-only observers synchronize completed native work; use it for functional
validation, never performance measurement.

Use a clean committed checkout for qualification. Run from the repository root
with the existing Async CAM prerequisites above:

```bash
set -o pipefail
export AFD_E2E_BACKEND=npu
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-W4A8
export HCCL_IF_IP=<host-ip>
export HCCL_SOCKET_IFNAME=<interface>
export HF_HOME=/path/to/huggingface
mkdir -p artifacts/pull-mega
# Keep the exact tip, local changes, native libraries and software stack together.
git rev-parse HEAD > artifacts/pull-mega/tip.txt
git diff --binary > artifacts/pull-mega/source.patch
python -m pip freeze > artifacts/pull-mega/packages.txt
npu-smi info > artifacts/pull-mega/npu.txt
find afd_plugin/_cann_ops_custom -type f -exec sha256sum {} + \
  > artifacts/pull-mega/native-sha256.txt
python -m pytest -s --basetemp=artifacts/pull-mega/pytest \
  tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py \
  2>&1 | tee artifacts/pull-mega/pytest.log
```

Enable `set -o pipefail` when using `tee` to preserve pytest's exit status.
Record the container image digest and `cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg`
(or the installed CANN version file) alongside these artifacts. A new source tip,
model or rebuilt native package requires new evidence. Neither checkpoint mode
has been qualified by adding this case; record the exact checkpoint path and
quantization with every hardware run.

Running this module selects both Mega-off and Mega-on sequentially with the
same ten concurrent arithmetic requests and exact-answer/normal-stop criteria.
For only Mega-on, append
`::test_deepseek_v4_flash_async_cam[afd-dsv4-flash-async-cam-pull-mega-dp2tp4-ep8]`
to the module path. A registered entry does not by itself schedule weekly CI.

Each case directory under `artifacts/pull-mega/pytest` contains `run.json`,
`attention.log`, `ffn.log`, and `evaluation/completions.json`. Mega-on additionally
requires `evaluation/mrv2.json`: every Attention rank must complete a Pull
combine and every FFN rank must complete the actual native Mega executor with
a nonempty, non-idle transaction after the evaluation window opens. Startup,
dummy work before that window, missing ranks, and Push/Layered fallback fail.
`run.json.cleanup` records cleanup errors, including orphan processes that were
found and reaped. Cleanup is still attempted, but for this
Mega case an exit or cleanup failure does not fail pytest after the workload and
Pull execution checks pass. A failed startup, request, answer, or execution check
still fails the case. Inspect the cleanup record for the separate shutdown result.
The native worker extension is loaded only for the new case. Hardware execution
and graceful shutdown must be assessed separately from the pytest result.

## DSV4 Flash DSpark core cases (local A3)

`test_dspark_npu.py` adds three opt-in, multi-deployment acceptance cases:

| Case ID | Placement | Comparison |
| --- | --- | --- |
| `afd-dspark-eager` | Attention DP2/TP1, FFN EP4/TP1; eager | Same A/F deployment without DSpark |
| `afd-dspark-graph` | Same A/F topology; Attention target/draft FULL_DECODE_ONLY, FFN FULL | Qualified same-topology DSpark eager run |
| `pd-afd-dspark-graph` | Native Prefill TP4, the same A/F graph topology, MooncakeHybridConnector and proxy | Same PD+A/F deployment without DSpark |

The model is DeepSeek-V4-Flash W4A8. Each case uses five speculative tokens,
4096 maximum model length, 512 maximum batched tokens, four sequences per DP,
128-token blocks, disabled prefix caching, and chunked prefill. A/F require six
visible dies; PD requires ten. A reference is part of the acceptance case, not
an additional scenario. The graph case creates and qualifies its own eager
reference unless `AFD_DSPARK_EAGER_REFERENCE` names a completed eager case with
matching source, native, runtime, model and A/F device identities. Runtime
identity includes the vLLM and vLLM-Ascend Python/native package contents and
the installed AFD CANN vendor package, including device kernels and metadata.
It also records the selected service executable and verifies the actual A/F
workers' interpreter, import paths, AFD plugin, vLLM, vLLM-Ascend, torch,
torch-npu, NumPy, Transformers, safetensors and tokenizers package contents.
The graph case compares its target workers with the eager reference workers.
Both graph cases also compare their normal and instrumented workers. The
non-speculative reference does not expose worker runtime observations; worker
observations are checked after each observed deployment runs.
Checkpoint identity records the resolved path, file sizes and modification
times, and JSON content hashes; it does not hash weight contents. Do not alter
or replace checkpoint files in place when reusing a reference.

Each deployment records raw responses for fixed short, 1, 127, 128, 129 and 513
input-token requests; A/F also tests a two-prompt batch. The workload tests four
independent concurrent requests and repeats a request after early stop and stream
abort. The concurrent client cancels pending requests on SIGTERM or SIGINT
before service cleanup. Serial generated token IDs must match the reference.
Counters are sampled before and after real requests; both Attention DPs must
produce and accept draft tokens, and PD must receive external KV tokens on both
DPs. The FFN workers must own the routed draft experts, and Attention workers
must own attention and shared experts. Eager checks every target and draft FFN
layer on every FFN rank.

Graph cases first run ordinary grouped FFN execution and require actual request-time
Attention target/draft and FFN graph replays on every rank. A separate deployment
then forces one FFN replay per completion fence to inspect every target and draft
layer and compare graph results with layered eager results. Its instrumentation
changes submission grouping and adds synchronization; it is not evidence of the
default grouping or a performance measurement. All three cases require their
existing async CAM cleanup contract, and retain individual process exit statuses
and cleanup results.

```bash
export AFD_E2E_BACKEND=npu
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7,8,9
export AFD_NPU_E2E_MODEL=/path/to/DeepSeek-V4-Flash-W4A8
export HCCL_IF_IP='<local-communication-ip>'
export HCCL_SOCKET_IFNAME=eth0
timeout --signal=TERM --kill-after=300s 21600s \
  python -m pytest -q -s tests/e2e/models/deepseek_v4_flash/test_dspark_npu.py
```

Device IDs are assigned in A, F, then P order. Supply an actual device list,
model, runtime and plugin-built Ascend operators; missing setup fails rather
than skips. `AFD_NPU_E2E_VLLM_BIN`, `AFD_NPU_DSPARK_E2E_API_PORT`,
`AFD_NPU_DSPARK_E2E_AFD_PORT`, and `AFD_NPU_E2E_STARTUP_TIMEOUT` override the
executable, ports and startup timeout. Run records under each pytest temporary
output include per-deployment `run.json`, requests, metrics, service logs,
worker evidence and graph proof. Each deployment attempt gets a fresh directory;
the top-level `run.json` records its actual paths under `stages`. Previous
attempts are retained and cannot supply current worker evidence. The example
sets an outer deadline and a cleanup grace period; use an appropriate scheduler
deadline and preserve the cleanup grace when selecting individual cases. No CI
gate or performance threshold is added.

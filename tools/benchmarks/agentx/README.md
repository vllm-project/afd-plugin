# AgentX agentic-trace benchmark

Replays the AgentX agentic-coding traces against a deployed recipe and
collects what a prefill/decode comparison needs: client-side throughput and
latency, and server-side KV-pool occupancy, running and waiting requests,
prefix-cache hits and KV-transfer share from the engines' `/metrics`. AgentX
produces both: it scrapes the engines' `/metrics` itself (`--server-metrics`). Where the
[decode-only benchmark](../README.md) fakes the prefill away, this one drives
the whole deployment, prefill included, with long multi-turn contexts.

- **Client:** [`agentx-harness`](https://pypi.org/project/agentx-harness/)
  `1.0.15` (NVIDIA AIPerf with an `agentx` scenario; Python 3.11-3.13), in its
  own venv: its pins differ from vLLM's.
- **Traces:** the public SemiAnalysis Claude Code traces on Hugging Face,
  fetched at setup time into the HF cache and never stored in the repository.
  [`data/datasets.lock`](data/datasets.lock) pins their revisions.

| AgentX dataset | HF dataset | Requests | Mean input |
| --- | --- | ---: | ---: |
| `semianalysis_cc_traces_weka_062126` | `semianalysisai/cc-traces-weka-062126` | 98,827 | ~219 K tokens (max ~990 K) |
| `semianalysis_cc_traces_weka_062126_256k` | `semianalysisai/cc-traces-weka-062126-256k` | 68,266 | ~101 K tokens (max 256 K) |

## What the `agentx` scenario fixes

`agentx profile` called with flags applies the `agentx` scenario: replay of the
recorded timeline (sub-agent fan-out included), streaming chat completions
with `ignore_eos`, a 3600 s window, 10 warmup requests per lane excluded,
trajectory starts sampled between 25% and 75% of each trace, a cache-busted
first turn, server-reported token counts, seed 42, and a 10% failure limit.
`PRESET` sets the window and the warmup.
`--max-context-length N` drops **whole traces** whose recorded peak exceeds
`N`, so two deployments being compared must use the same dataset and `N`.

## Files

| File | Purpose |
| --- | --- |
| [`setup.sh`](setup.sh) | Create the venv, fetch the InferenceX scorer, fill the HF cache with the call AgentX makes, and check the revision a run will read against the lock. The only step that needs network access. |
| [`run_agentx.sh`](run_agentx.sh) | Run one cell: preflight (cached dataset revision included), `agentx profile` with `--server-metrics`, the summary. |
| [`dataset_revision.py`](dataset_revision.py) | Load a dataset as AgentX does and print the revision loaded. |
| [`inferencex.py`](inferencex.py) | Fetch the pinned InferenceX source, score and validate cells with it, and export them for its dashboard. |
| [`InferenceX-app-readme.md`](InferenceX-app-readme.md) | View cells in a local copy of the InferenceX dashboard. |
| [`summarize.py`](summarize.py) | Per cell: `summary.json` and `summary.md`. With `--table`: one table, one row per cell, with a status column. |
| `configs/common.env` | Settings every cell shares: served model name, endpoint, seed, slice duration, model prefix, framework, precision. |
| `configs/inferencex-{fast,standard}.env` | Run settings of InferenceX (`PRESET`). |
| `configs/<deployment>-<load>.env` | Load config (`CONFIG`): deployment, load point, client concurrency. |
| `configs/hw/<hw>.env` | Hardware config (`HW`): decode and prefill GPU counts, the scaled-point factor. |
| [`k8s/agentx-job.yaml`](k8s/agentx-job.yaml) | Client Job template (`AGENTX_STEP=setup` or `run`). |

A cell is one load config on one hardware config: `CONFIG=configs/pd-low.env
HW=gb200`. The shipped configs carry the load and hardware profiles of a
GLM-5.3 FP8 prefill/decode comparison (native P/D vs AFD decode); any
deployed recipe works — set `URL`, `TOKENIZER` and `SERVED_MODEL_NAME` to
match the deployment. For another load point or hardware, add a file with
the same keys.

- **Load points.** `low` and `high` are the client concurrencies of the SGLang
  reference's Balanced and HT rows, per deployment: native 32 / 64, AFD
  24 / 96. The difference AFD makes depends on load (latency-bound at low
  concurrency, batch-bound at high), so one point would hide it. The
  asymmetry between
  native and AFD at a load point is the reference's; keep it and report it.
- **Hardware.** One prefill and one decode instance: GB200 runs 8 prefill +
  8 decode GPUs (DP8 over 2 trays each), H100 32 + 32 (the FP8 weights need
  more 80 GB GPUs). Only the GPU counts differ, which is why the per-GPU
  numbers are per hardware. An AFD GB200 decode that uses
  16 GPUs sets `DECODE_GPUS=16` for it.
- **Scaled point.** The reference measured 8 decode GPUs. `SCALED=1`
  multiplies `CONCURRENCY` by the hardware's `CONCURRENCY_SCALE` (decode GPUs
  over 8) and names the load point `<point>-scaled`. Run it only after the
  unscaled point of the same cell, and only if that left the decode KV pool
  below 50% at P95.

## InferenceX presets

Every cell needs a `PRESET`. It runs the cell with the replay arguments
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) uses for GLM-5.3, then
scores and validates it with InferenceX's own code:

| | `inferencex-fast` | `inferencex-standard` |
| --- | --- | --- |
| Window | 1200 s | 3600 s |
| Warmup requests per lane | 1 | 10 |
| Dataset | uncapped | uncapped |
| `--max-context-length` | none, or `MAX_CONTEXT_LENGTH` | none, or `MAX_CONTEXT_LENGTH` |
| Phase starts | recorded spacing | recorded spacing |

- Use one preset for every cell of a comparison, and name it with the results:
  the window and the warmup change relative performance.
- The uncapped traces reach ~990 K tokens. Requests above the deployment's
  `--max-model-len` fail, and a cell with more than 10% failed requests is not
  valid. For a deployment that serves 256 K, set
  `DATASET=semianalysis_cc_traces_weka_062126_256k MAX_CONTEXT_LENGTH=262144` with
  the preset; such a cell is not comparable with InferenceX's published GLM-5.3
  results.
- A capped cell is kept apart from uncapped ones: `run.env` records the cap, the
  default `RUN_ID` ends in `-ctx<N>` before the time, `--table` has a `Max context`
  column, and `inferencex.py preview` refuses to put both on one curve and adds
  the cap to the curve's label.
- `setup.sh` fetches the uncapped traces only. For the `_256k` ones run it with
  `DATASETS=semianalysis_cc_traces_weka_062126_256k`.
- The two AgentX settings that differ from InferenceX are the 30 s
  `SLICE_DURATION`, which only shapes the exports `summarize.py` reads, and the
  AgentX version, pinned here to `1.0.15`, the lowest InferenceX accepts for
  GLM-5.3.

The score describes the deployment with these settings, all recorded in
`run.env`. A run stops before the benchmark when one is missing or inconsistent:

| Setting | Default | Meaning |
| --- | --- | --- |
| `MODEL_PREFIX`, `PRECISION`, `FRAMEWORK` | `glm5.3`, `fp8`, `vllm` | InferenceX's names for what was served |
| `SPEC_DECODING` | required | `none` or `mtp` |
| `SERVER_IMAGE` | required | image of the engines |
| `PREFILL_INSTANCES`, `DECODE_INSTANCES` | 1 | engine instances; above 1, also set `PREFILL_GPUS` or `DECODE_GPUS` to the GPUs of all of them |
| `PREFILL_TP`, `DECODE_TP` | 1 | tensor parallel size |
| `PREFILL_EP`, `DECODE_EP` | GPUs per instance | expert parallel size; required for an AFD decode: its FFN rank count |

An AFD decode counts its Attention and FFN GPUs in `DECODE_GPUS`. A deployment
without a prefill role sets `PREFILL_GPUS=0` and its own `DEPLOYMENT` name.

## Running

Once per volume, with network access:

```bash
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
    tools/benchmarks/agentx/setup.sh
```

Run it again after an update of this directory: it brings an existing venv to the
pinned versions.

Then one cell per fresh deployment (cold caches), from a pod that reaches the
deployment's client endpoint and its engines:

```bash
PRESET=inferencex-fast SPEC_DECODING=mtp SERVER_IMAGE=vllm/vllm-openai:v0.36.0 \
CONFIG=tools/benchmarks/agentx/configs/pd-low.env HW=gb200 \
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
URL=http://glm-proxy:18305 TOKENIZER=/models/GLM-5.3 \
RESULT_DIR=/artifacts/agentx RUN_ID=gb200-pd-low \
METRICS_PREFILL="http://glm-prefill-0-0.glm-prefill-0:18301" \
METRICS_DECODE="http://glm-decode-0-0.glm-decode-0:18303" \
    tools/benchmarks/agentx/run_agentx.sh
```

For two prefill instances and an AFD 4A4F decode, the first two lines become:

```bash
PRESET=inferencex-fast SPEC_DECODING=mtp SERVER_IMAGE=vllm/vllm-openai:v0.36.0 \
PREFILL_INSTANCES=2 PREFILL_GPUS=16 DECODE_EP=4 \
CONFIG=tools/benchmarks/agentx/configs/afd-low.env HW=gb200 \
```

`URL` is the client endpoint: the prefill/decode proxy, or the Attention or
`vllm serve` API of a recipe without one. `METRICS_PREFILL` and
`METRICS_DECODE` list the engines AgentX scrapes, and tell the summary which
role each is; `METRICS_DECODE` lists the decode engines (for an AFD decode, the
Attention API on port 18000). With data parallelism, one API server reports
every engine of its instance. AgentX also tries `URL`'s `/metrics`; the proxy
has none, which AgentX logs once and skips. A variable
set in the environment wins over `PRESET`, `PRESET` over `CONFIG`, `CONFIG` over
`hw/$HW.env`, and that over `common.env`, so `CONCURRENCY=64` on the command line runs a config
at another load point.
`BENCHMARK_DURATION` shortens the window (the scenario's minimum is 900 s);
`DRY_RUN=1` prints the AgentX command.

`run_agentx.sh` stops before starting AgentX when the endpoint does not list
the served model, a metrics endpoint does not answer, the cached dataset is not
the locked revision, or the cell's directory already holds a result. It runs
AgentX with `HF_HUB_OFFLINE=1`, so nothing is downloaded inside the window,
and exits with AgentX's status, or with 1 when AgentX succeeded but the
cell is not valid: InferenceX's validator or AgentX itself rejects it, or the
request records and the aggregate disagree.

Results, under `RESULT_DIR/RUN_ID/`:

| File | Content |
| --- | --- |
| `run.env` | resolved settings, AgentX version, the dataset revision read, start and end |
| `agentx/` | AgentX artifacts: `profile_export_aiperf.json` / `.csv`, timeslices, per-request `profile_export.jsonl`, `server_metrics_export.json` / `.csv` |
| `agentx.log` | client log |
| `summary.json`, `summary.md` | the cell's numbers |
| `inferencex/result.json` | InferenceX's aggregate for the point, with P90 interactivity and total tok/s per GPU |
| `inferencex/validation.json` | the verdict, its reasons, the settings and checksums of the exports scored, and the commit of InferenceX's code |

Across cells:

```bash
python3 tools/benchmarks/agentx/summarize.py --table /artifacts/agentx/gb200-* --out comparison.md
```

The `Status` column reads the cell's current verdict: `ok` for a complete cell that
was scored and accepted, `rejected` with the reason, `unscored` when there is no
verdict (never scored, the last scoring failed, or `run.env` or an export changed
since), or `incomplete`. After correcting a setting in `run.env`, such as
`DECODE_GPUS`, or replacing an export under `agentx/`, run `inferencex.py score`
again: it also writes `summary.json` and `summary.md` again from the current files.

## Metrics

| Metric | Source |
| --- | --- |
| Output tok/s, per decode GPU and per total GPU | AgentX `output_token_throughput` over `DECODE_GPUS` and `DECODE_GPUS + PREFILL_GPUS` |
| Input tok/s per prefill GPU | AgentX `input_token_throughput` over `PREFILL_GPUS` |
| TTFT, ITL (mean, P50, P95), ISL and OSL means, requests, failures | AgentX |
| Decode KV pool mean / P95 | `vllm:kv_cache_usage_perc`, mean over decode engines |
| Effective decode concurrency mean / P95 | `vllm:num_requests_running`, summed over decode engines |
| Prefill queue: mean, first-third and last-third means | `vllm:num_requests_waiting` summed over prefill engines; a last third far above the first means prefill is the bottleneck |
| Prefix-cache hit rate per role | `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` growth over the window |
| Decode prompt tokens by KV transfer | `vllm:prompt_tokens_by_source{source="external_kv_transfer"}` over all sources, on the decode engines: near 100% when P/D hands every prompt over |

`inferencex/result.json` takes throughput from the first request start to the last
request end, so it differs slightly from AgentX's own `output_token_throughput`
above. Do not mix the two in one table.

The server metrics come from AgentX's `server_metrics_export.json`, which
covers the measured window only (warmup excluded). Means are over the whole
window; P95s and the prefill-queue thirds are over the `SLICE_DURATION`
(30 s) timeslices. A metric or a listed endpoint missing from the AgentX
exports is listed as missing in `summary.md`, not estimated. `--table`
reports the cells side by side and computes no comparison between them. A
cell whose `agentx profile` exited non-zero, was cancelled, or never reached
the end of `run_agentx.sh`, or that has lost its `run.env`, keeps its row and
whatever it measured, and is marked `incomplete` with the reason: in
`summary.md` and in the table's `Status` column. The reason to look at it is
the missing side of the run, not the number next to the marker.

## Limitations

- AgentX and the traces are external: a new AgentX release or dataset revision
  changes the workload. The lock catches a new dataset revision at setup time.
- The traces include long contexts: the deployment's `--max-model-len` must
  cover `MAX_CONTEXT_LENGTH`, and every engine must hold one such sequence in
  its KV cache.
- AgentX workers can start taking requests before their dataset is
  configured (`'Worker' object has no attribute '_conversation_cache'`); every
  request of such a run fails. Seen with 1.0.14 on a small local run; rerun the cell.
- The client is CPU-heavy at high concurrency; a starved client under-delivers
  load, which shows as effective concurrency far below the configured one with
  an empty decode queue.

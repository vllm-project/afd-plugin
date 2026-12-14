# AgentX agentic-trace benchmark

Replays the AgentX agentic-coding traces against a deployed recipe and
collects what a prefill/decode comparison needs: client-side throughput and
latency, and server-side KV-pool occupancy, running and waiting requests,
prefix-cache hits and KV-transfer share from the engines' `/metrics`. AgentX
produces both: it scrapes the engines' `/metrics` itself (`--server-metrics`). Where the
[decode-only benchmark](../README.md) fakes the prefill away, this one drives
the whole deployment, prefill included, with long multi-turn contexts.

- **Client:** [`agentx-harness`](https://pypi.org/project/agentx-harness/)
  `1.0.14` (NVIDIA AIPerf with an `agentx` scenario; Python 3.11-3.13), in its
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
`--max-context-length N` drops **whole traces** whose recorded peak exceeds
`N`, so two deployments being compared must use the same dataset and `N`.

## Files

| File | Purpose |
| --- | --- |
| [`setup.sh`](setup.sh) | Create the venv, fill the HF cache with the call AgentX makes, and check the revision a run will read against the lock. The only step that needs network access. |
| [`run_agentx.sh`](run_agentx.sh) | Run one cell: preflight (cached dataset revision included), `agentx profile` with `--server-metrics`, the summary. |
| [`dataset_revision.py`](dataset_revision.py) | Load a dataset as AgentX does and print the revision loaded. |
| [`summarize.py`](summarize.py) | Per cell: `summary.json` and `summary.md`. With `--table`: one table, one row per cell, with a status column. |
| `configs/common.env` | Settings every cell shares: served model name, endpoint, seed, dataset, maximum context, slice duration. |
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

## Running

Once per volume, with network access:

```bash
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
    tools/benchmarks/agentx/setup.sh
```

Then one cell per fresh deployment (cold caches), from a pod that reaches the
deployment's client endpoint and its engines:

```bash
CONFIG=tools/benchmarks/agentx/configs/pd-low.env HW=gb200 \
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
URL=http://glm-proxy:18305 TOKENIZER=/models/GLM-5.3 \
RESULT_DIR=/artifacts/agentx RUN_ID=gb200-pd-low \
METRICS_PREFILL="http://glm-prefill-0-0.glm-prefill-0:18301" \
METRICS_DECODE="http://glm-decode-0-0.glm-decode-0:18303" \
    tools/benchmarks/agentx/run_agentx.sh
```

`URL` is the client endpoint: the prefill/decode proxy, or the Attention or
`vllm serve` API of a recipe without one. `METRICS_PREFILL` and
`METRICS_DECODE` list the engines AgentX scrapes, and tell the summary which
role each is; `METRICS_DECODE` lists the decode engines (for an AFD decode, the
Attention API on port 18000). With data parallelism, one API server reports
every engine of its instance. AgentX also tries `URL`'s `/metrics`; the proxy
has none, which AgentX logs once and skips. A variable
set in the environment wins over `CONFIG`, `CONFIG` over `hw/$HW.env`, and
that over `common.env`, so `CONCURRENCY=64` on the command line runs a config
at another load point.
`BENCHMARK_DURATION` shortens the window (the scenario's minimum is 900 s);
`DRY_RUN=1` prints the AgentX command.

`run_agentx.sh` stops before starting AgentX when the endpoint does not list
the served model, a metrics endpoint does not answer, the cached dataset is not
the locked revision, or the cell's directory already holds a result. It runs
AgentX with `HF_HUB_OFFLINE=1`, so nothing is downloaded inside the window,
and exits with AgentX's status.

Results, under `RESULT_DIR/RUN_ID/`:

| File | Content |
| --- | --- |
| `run.env` | resolved settings, AgentX version, the dataset revision read, start and end |
| `agentx/` | AgentX artifacts: `profile_export_aiperf.json` / `.csv`, timeslices, per-request `profile_export.jsonl`, `server_metrics_export.json` / `.csv` |
| `agentx.log` | client log |
| `summary.json`, `summary.md` | the cell's numbers |

Across cells:

```bash
python3 tools/benchmarks/agentx/summarize.py --table /artifacts/agentx/gb200-* --out comparison.md
```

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

The server metrics come from AgentX's `server_metrics_export.json`, which
covers the measured window only (warmup excluded). Means are over the whole
window; P95s and the prefill-queue thirds are over the `SLICE_DURATION`
(30 s) timeslices. A metric or a listed endpoint missing from the AgentX
exports is listed as missing in `summary.md`, not estimated. `--table`
reports the cells side by side and computes no comparison between them. A
cell whose `agentx profile` exited non-zero, was cancelled, or never reached
the end of `run_agentx.sh` keeps its row and whatever it measured, and is
marked `incomplete` with the reason: in `summary.md` and in the table's
`Status` column. The reason to look at it is the missing side of the run,
not the number next to the marker.

## Limitations

- AgentX and the traces are external: a new AgentX release or dataset revision
  changes the workload. The lock catches a new dataset revision at setup time.
- The traces include long contexts: the deployment's `--max-model-len` must
  cover `MAX_CONTEXT_LENGTH`, and every engine must hold one such sequence in
  its KV cache.
- AgentX 1.0.14 workers can start taking requests before their dataset is
  configured (`'Worker' object has no attribute '_conversation_cache'`); every
  request of such a run fails. Seen on a small local run; rerun the cell.
- The client is CPU-heavy at high concurrency; a starved client under-delivers
  load, which shows as effective concurrency far below the configured one with
  an empty decode queue.

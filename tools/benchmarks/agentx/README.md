# AgentX agentic-trace benchmark

Replays the AgentX agentic-coding traces against a deployed recipe and
collects what a prefill/decode comparison needs: client-side throughput and
latency from AgentX, and server-side KV-pool occupancy, running and waiting
requests and prefix-cache hits from the engines' `/metrics`. Where the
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
| [`setup.sh`](setup.sh) | Create the venv, check each dataset's revision against the lock, fill the HF cache with the call AgentX makes, check the tokenizer. The only step that needs network access. |
| [`run_agentx.sh`](run_agentx.sh) | Run one cell: preflight, `agentx profile`, the `/metrics` scraper, the summary. |
| [`scrape_metrics.sh`](scrape_metrics.sh) | Scrape selected `vllm:*` series from engine `/metrics` once per second into a TSV. |
| [`summarize.py`](summarize.py) | Per cell: `summary.json` and `summary.md`. With `--table`: one table over cells, with the gain over the native P/D cell of the same hardware and load point. |
| [`coherence.sh`](coherence.sh) | The fixed prompts of `data/coherence_prompts.jsonl` at temperature 0, one JSON line per answer. |
| `configs/common.env` | Settings every cell shares (served model name, endpoint, seed, slice duration). |
| `configs/<hw>/<deployment>-<load>.env` | One cell: deployment, load point, concurrency, dataset, maximum context, decode and prefill GPU counts. |
| [`k8s/agentx-job.yaml`](k8s/agentx-job.yaml) | Client Job template (`AGENTX_STEP=setup` or `run`). |

The configs carry the GLM-5.3 FP8 prefill/decode profiles of the
[native](../../../recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/README.md)
and [AFD](../../../recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md)
recipes. For another recipe, write a config with the same keys.

## Running

Once per volume, with network access:

```bash
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home TOKENIZER=/models/GLM-5.3 \
    tools/benchmarks/agentx/setup.sh
```

Then one cell per fresh deployment (cold caches), from a pod that reaches the
deployment's client endpoint and its engines:

```bash
CONFIG=tools/benchmarks/agentx/configs/gb200/pd-low.env \
AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
URL=http://glm-proxy:18305 TOKENIZER=/models/GLM-5.3 \
RESULT_DIR=/artifacts/agentx RUN_ID=gb200-pd-low \
METRICS_PREFILL="http://glm-prefill-0-0.glm-prefill-0:18301 http://glm-prefill-1-0.glm-prefill-1:18301" \
METRICS_DECODE="http://glm-decode-0-0.glm-decode-0:18303 http://glm-decode-1-0.glm-decode-1:18303" \
    tools/benchmarks/agentx/run_agentx.sh
```

`URL` is the client endpoint: the prefill/decode proxy, or the Attention or
`vllm serve` API of a recipe without one. `METRICS_DECODE` lists the decode
engines (for an AFD decode, the Attention API on port 18000); with data
parallelism, one API server reports every engine of its instance. A variable
set in the environment wins over `CONFIG`, and `CONFIG` over `common.env`, so
`CONCURRENCY=64` on the command line runs a config at another load point.
`BENCHMARK_DURATION` shortens the window (the scenario's minimum is 900 s);
`DRY_RUN=1` prints the AgentX command.

`run_agentx.sh` stops before starting AgentX when the endpoint does not list
the served model, a metrics endpoint does not answer, or the cell's directory
already holds a result. It runs AgentX with `HF_HUB_OFFLINE=1`, so nothing is
downloaded inside the window, and exits with AgentX's status.

Results, under `RESULT_DIR/RUN_ID/`:

| File | Content |
| --- | --- |
| `run.env` | resolved settings, AgentX version, dataset revision, start and end |
| `agentx/` | AgentX artifacts: `profile_export_aiperf.json` / `.csv`, timeslices, per-request `profile_export.jsonl` |
| `agentx.log` | client log |
| `metrics.tsv` | `timestamp role endpoint metric labels value` |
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
| Decode KV pool mean / P95 | `vllm:kv_cache_usage_perc`, mean over decode engines per sample |
| Effective decode concurrency | `vllm:num_requests_running`, summed over decode engines per sample |
| Prefill queue: mean, first-third and last-third means | `vllm:num_requests_waiting` over prefill engines; a last third far above the first means prefill is the bottleneck |
| Prefix-cache hit rate per role | `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` growth over the window |

The scrape is cut to AgentX's measured window. A metric missing from the
AgentX export is listed as missing in `summary.md`, not estimated.

## Limitations

- AgentX and the traces are external: a new AgentX release or dataset revision
  changes the workload. The lock catches a new dataset revision at setup time.
- The traces include long contexts: the deployment's `--max-model-len` must
  cover `MAX_CONTEXT_LENGTH`, and every engine must hold one such sequence in
  its KV cache.
- The client is CPU-heavy at high concurrency; a starved client under-delivers
  load, which shows as effective concurrency far below the configured one with
  an empty decode queue.

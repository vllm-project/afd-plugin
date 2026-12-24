# View AgentX runs in the InferenceX dashboard

How to show cells measured with [`run_agentx.sh`](README.md) in a local copy of
the [InferenceX dashboard](https://github.com/SemiAnalysisAI/InferenceX-app),
through its local preview mode. This is for local development: nothing is
uploaded, and no database is needed. It is not a way to host an AFD website.

> Checked on macOS with the dashboard at commit `927e6580` and generated sample
> cells. The preview format is internal to the dashboard: a later commit may
> change it.

The dashboard is GPL-3.0 and this repository is Apache-2.0: keep the dashboard in
its own checkout and do not copy its code here. `inferencex.py` only writes a JSON
file that it reads.

## 1. Score the cells

A cell run with `PRESET=inferencex-fast` or `PRESET=inferencex-standard` is
already scored: it has an `inferencex/` directory. Copy the cell directories from
the results volume to your machine and go to step 2.

Score any other cell yourself, with Python 3.11 or later:

```bash
python3 tools/benchmarks/agentx/inferencex.py fetch --source ~/inferencex-src
python3 tools/benchmarks/agentx/inferencex.py score --source ~/inferencex-src \
    ~/agentx-results/gb200-pd-high
```

Scoring needs `run.env`, `agentx/profile_export.jsonl` and
`agentx/profile_export_aiperf.json` of the cell. A cell from before the presets
lacks some settings; add them with `--set`:

```bash
python3 tools/benchmarks/agentx/inferencex.py score --source ~/inferencex-src \
    --set MODEL_PREFIX=glm5.3 --set PRECISION=fp8 --set SPEC_DECODING=mtp \
    --set PREFILL_INSTANCES=2 ~/agentx-results/gb200-2p-afd-c96
```

## 2. Write one preview file per curve

A curve is one deployment at several concurrencies. Give each its own run id (any
number) and label; the dashboard shows the label as the run's branch:

```bash
PREVIEW=~/inferencex-preview
python3 tools/benchmarks/agentx/inferencex.py preview --out "$PREVIEW" \
    --run-id 1 --label "native 2P" ~/agentx-results/native-c64 ~/agentx-results/native-c96
python3 tools/benchmarks/agentx/inferencex.py preview --out "$PREVIEW" \
    --run-id 2 --label "AFD 2P 4A4F" ~/agentx-results/afd-c64 ~/agentx-results/afd-c96
```

This writes `1.json` and `2.json`. A cell that is not scored, did not finish, or
failed InferenceX's validation is refused. Put native and AFD in separate files:
the dashboard groups points by hardware, framework and speculative method, which
are the same for both.

## 3. Set up the dashboard

Needs Bun 1.4 or later. The dashboard asks for Node.js 26.13.1 or later; these
steps also worked with 24.24.

```bash
git clone https://github.com/SemiAnalysisAI/InferenceX-app.git
cd InferenceX-app
git checkout 927e6580c102ad9e9f78b387614b0aec15b06958
CYPRESS_INSTALL_BINARY=0 bun install --frozen-lockfile
cp .env.example .env
echo "INFERENCEX_LOCAL_ARTIFACT_DIR=$HOME/inferencex-preview" \
    > packages/app/.env.development.local
```

The path must be absolute. The dashboard reads the directory only in development
mode and only when opened through `localhost` or `127.0.0.1`.

## 4. Open the results

```bash
E2E_FIXTURES=1 bun run dev -- --hostname 127.0.0.1
```

`E2E_FIXTURES=1` serves the dashboard's bundled sample data in place of a
database. `--hostname 127.0.0.1` keeps the server off your network; without it,
the server listens on every interface. Then open both runs together, on the chart
InferenceX uses for AgentX:

<http://localhost:3000/infx/inference/glm-5-3?unofficialruns=1,2&i_xmode=interactivity&i_metric=y_tpPerGpu>

It shows **Token Throughput per Chip** (input plus output tokens over every GPU of
the deployment) against **P90 Interactivity**. Without the two `i_` parameters the
page opens on tokens per dollar against latency. Change the axes with **X-Axis
Metric** and **Y-Axis Metric**; the download button exports a PNG or CSV.

After changing a preview file, reload the page; the server needs no restart.

## Reading the charts

- **AFD has no topology of its own.** Attention and FFN GPUs are both counted as
  decode GPUs, so 4A4F appears as 8 decode GPUs. Name the split in the label.
- **Per-pool metrics differ from `summary.md`.** The dashboard divides output
  throughput by the decode GPUs and input throughput by the prefill GPUs. Token
  throughput per chip divides by all of them.
- **There are no published curves to compare with.** The bundled sample data
  covers DeepSeek-R1 only and is not current. Published GLM-5.3 results are on
  [inferencex.com](https://inferencex.com). Compare with them only cells of the
  same preset, on the uncapped dataset.
- **Results are unofficial.** InferenceX asks that results from outside its own
  repository are labelled Unofficial. Keep the dashboard's banner in screenshots.
- **Point details are missing.** Request timelines and server-metric charts come
  from the dashboard's database, which a preview does not fill.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| `GitHub token not configured` | The preview file or directory was not found: check the run id and `INFERENCEX_LOCAL_ARTIFACT_DIR`, then restart `bun run dev`. |
| `Failed to process unofficial run` | The preview file is not valid, or was renamed: its name must match the run id inside. Write it again with `inferencex.py preview`. |
| `DATABASE_READONLY_URL is not set` in the server's output | The server was started without `E2E_FIXTURES=1`. |
| A point is missing | **Optimal Only** is on by default and hides points off the frontier; turn it off in the legend. The dashboard also drops a point without a successful request: check the cell's `summary.md`. |

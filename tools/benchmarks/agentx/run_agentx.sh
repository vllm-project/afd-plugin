#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Run one AgentX cell against a deployed recipe: replay the AgentX agentic
# traces through the client endpoint of the deployment (a prefill/decode proxy, or
# an Attention / vllm serve endpoint), with AgentX also scraping the engines'
# /metrics, and summarize. See tools/benchmarks/agentx/README.md.
#
# Usage:
#   PRESET=inferencex-fast SPEC_DECODING=mtp SERVER_IMAGE=vllm/vllm-openai:v0.34.0 \
#   CONFIG=tools/benchmarks/agentx/configs/pd-low.env HW=gb200 \
#   URL=http://proxy:18305 TOKENIZER=/models/GLM-5.3 \
#   METRICS_PREFILL="http://p0:18301" METRICS_DECODE="http://d0:18303" \
#       tools/benchmarks/agentx/run_agentx.sh
#
# Variables (a variable set in the environment wins over PRESET, PRESET over
# CONFIG, CONFIG over configs/hw/$HW.env, and that over configs/common.env):
#   PRESET              run settings configs/$PRESET.env: inferencex-fast or
#                       inferencex-standard                       (required)
#   CONFIG              load config: deployment, load point, concurrency (none)
#   HW                  hardware config configs/hw/$HW.env: GPU counts (none)
#   SCALED              1 = CONCURRENCY x CONCURRENCY_SCALE, load point <point>-scaled
#   URL                 client endpoint base URL                  (required)
#   TOKENIZER           tokenizer dir or HF id; the weights dir   (required)
#   SERVED_MODEL_NAME   model name clients send                   (common.env)
#   DATASET             AgentX public dataset name                (PRESET)
#   CONCURRENCY         AgentX session concurrency                (CONFIG)
#   MAX_CONTEXT_LENGTH  drop traces whose recorded peak exceeds it; empty = keep all (empty)
#   BENCHMARK_DURATION  submission window in s (PRESET)
#   WARMUP_REQUESTS_PER_LANE  warmup requests per lane (PRESET)
#   RANDOM_SEED, ENDPOINT, SLICE_DURATION                         (common.env)
#   METRICS_PREFILL     prefill engine base URLs, space separated (empty)
#   METRICS_DECODE      decode / Attention engine base URLs       (empty)
#                       AgentX scrapes these (--server-metrics) and URL's /metrics
#   ALLOW_DATASET_DRIFT 1 = run on a cached dataset revision the lock does not name
#   DECODE_GPUS, PREFILL_GPUS, CONCURRENCY_SCALE                  (hw/$HW.env)
#   INFERENCEX_DIR      InferenceX source fetched by setup.sh     ($AGENTX_VENV/inferencex)
#   MODEL_PREFIX, FRAMEWORK, PRECISION, SPEC_DECODING, SERVER_IMAGE,
#   PREFILL_INSTANCES, DECODE_INSTANCES, PREFILL_TP, PREFILL_EP, DECODE_TP, DECODE_EP
#                       deployment facts for that score; see README.md
#   RESULT_DIR          results root                              (/tmp/results/agentx)
#   RUN_ID              this cell's directory under RESULT_DIR    (<HW>-<DEPLOYMENT>-<LOAD_POINT>[-ctx<N>]-<time>)
#   AGENTX_VENV         venv made by setup.sh                     (empty: agentx on PATH)
#   HF_HOME             HF cache that setup.sh filled             (inherited)
#   EXTRA_ARGS          extra `agentx profile` arguments          (empty)
#   DRY_RUN             print the agentx command and exit         (empty)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

die() {
    echo "run_agentx: $*" >&2
    exit 1
}

# load_config FILE: export its KEY=value lines, except keys already set. An empty
# variable counts as unset: a Job template passes "" for what it was not given.
load_config() {
    local line key
    [[ -f $1 ]] || die "config $1 not found"
    while IFS= read -r line || [[ -n $line ]]; do
        [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
        key=${line%%=*}
        [[ -z ${!key:-} ]] && export "$key=${line#*=}"
    done < "$1"
    return 0
}

[[ ${PRESET:-} == inferencex-fast || ${PRESET:-} == inferencex-standard ]] \
    || die "set PRESET to inferencex-fast or inferencex-standard, got '${PRESET:-}'"
load_config "$HERE/configs/$PRESET.env"
[[ -n ${CONFIG:-} ]] && load_config "$CONFIG"
# hw/$HW.env counts the GPUs of one instance per role.
for role in PREFILL DECODE; do
    instances=${role}_INSTANCES gpus=${role}_GPUS
    [[ ${!instances:-1} == 1 || -n ${!gpus:-} ]] \
        || die "$instances=${!instances} needs $gpus, the GPUs of all $role instances"
done
if [[ -n ${HW:-} ]]; then
    if [[ ! -f $HERE/configs/hw/$HW.env ]]; then
        known=("$HERE"/configs/hw/*.env)
        known=("${known[@]##*/}")
        die "no configs/hw/$HW.env; HW is one of: ${known[*]%.env}"
    fi
    load_config "$HERE/configs/hw/$HW.env"
fi
load_config "$HERE/configs/common.env"

URL=${URL:?set URL to the client endpoint of the deployment, e.g. http://proxy:18305}
URL=${URL%/}
TOKENIZER=${TOKENIZER:?set TOKENIZER to the served checkpoint directory}
DATASET=${DATASET:?set DATASET or CONFIG}
CONCURRENCY=${CONCURRENCY:?set CONCURRENCY or CONFIG}
[[ $CONCURRENCY =~ ^[1-9][0-9]*$ ]] || die "CONCURRENCY must be a positive whole number, got '$CONCURRENCY'"
if [[ -n ${MAX_CONTEXT_LENGTH:-} && ! $MAX_CONTEXT_LENGTH =~ ^[1-9][0-9]*$ ]]; then
    die "MAX_CONTEXT_LENGTH must be a positive whole number, got '$MAX_CONTEXT_LENGTH'"
fi
if [[ -n ${WARMUP_REQUESTS_PER_LANE:-} && ! $WARMUP_REQUESTS_PER_LANE =~ ^[0-9]+$ ]]; then
    die "WARMUP_REQUESTS_PER_LANE must be a whole number, got '$WARMUP_REQUESTS_PER_LANE'"
fi
# The scaled point: the reference's concurrency per decode GPU on this
# hardware. Run it only after the unscaled point of the same cell, and only if
# that left the decode KV pool below 50% at P95.
if [[ ${SCALED:-} == 1 ]]; then
    [[ ${CONCURRENCY_SCALE:-} =~ ^[1-9][0-9]*$ ]] || die "SCALED=1 needs CONCURRENCY_SCALE (set HW, or set it)"
    CONCURRENCY=$((CONCURRENCY * CONCURRENCY_SCALE)) LOAD_POINT=${LOAD_POINT:-c}-scaled
fi
RESULT_DIR=${RESULT_DIR:-/tmp/results/agentx}
RUN_ID=${RUN_ID:-${HW:+$HW-}${DEPLOYMENT:-run}-${LOAD_POINT:-c$CONCURRENCY}${MAX_CONTEXT_LENGTH:+-ctx$MAX_CONTEXT_LENGTH}-$(date +%Y%m%d-%H%M%S)}
OUT=$RESULT_DIR/$RUN_ID
AGENTX=${AGENTX:-${AGENTX_VENV:+$AGENTX_VENV/bin/}agentx}
PYTHON=${PYTHON:-${AGENTX_VENV:+$AGENTX_VENV/bin/}python3}
INFERENCEX_DIR=${INFERENCEX_DIR:-${AGENTX_VENV:+$AGENTX_VENV/inferencex}}

ARGS=(profile --url "$URL" --endpoint "$ENDPOINT" --model "$SERVED_MODEL_NAME"
      --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code
      --public-dataset "$DATASET" --concurrency "$CONCURRENCY" --random-seed "$RANDOM_SEED"
      --slice-duration "$SLICE_DURATION" --ui none --output-artifact-dir "$OUT/agentx")
[[ -n ${MAX_CONTEXT_LENGTH:-} ]] && ARGS+=(--max-context-length "$MAX_CONTEXT_LENGTH")
[[ -n ${BENCHMARK_DURATION:-} ]] && ARGS+=(--benchmark-duration "$BENCHMARK_DURATION")
[[ -n ${WARMUP_REQUESTS_PER_LANE:-} ]] && ARGS+=(--warmup-requests-per-lane "$WARMUP_REQUESTS_PER_LANE")
read -ra SCRAPED <<< "${METRICS_PREFILL:-} ${METRICS_DECODE:-}"
((${#SCRAPED[@]})) && ARGS+=(--server-metrics "${SCRAPED[@]}")
read -ra EXTRA <<< "${EXTRA_ARGS:-}"
ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})

if [[ -n ${DRY_RUN:-} ]]; then
    printf '%q ' "$AGENTX" "${ARGS[@]}"
    echo
    exit 0
fi

# Preflight: the endpoint serves the model, every metrics endpoint answers, the
# client works, and the cached dataset is the locked revision. A cell that
# cannot be measured must not start.
command -v "$AGENTX" > /dev/null || die "$AGENTX not found; run setup.sh or set AGENTX_VENV"
curl -sf -m 10 "$URL/v1/models" | grep -q "\"$SERVED_MODEL_NAME\"" \
    || die "$URL/v1/models does not list $SERVED_MODEL_NAME"
for url in ${METRICS_PREFILL:-} ${METRICS_DECODE:-}; do
    curl -sf -m 10 -o /dev/null "${url%/}/metrics" || die "${url%/}/metrics does not answer"
done
[[ -e $OUT/agentx ]] && die "$OUT/agentx exists; pick a new RUN_ID"

lock_field() {  # lock_field DATASET FIELD: a field of data/datasets.lock
    awk -v d="$1" -v f="$2" '$1 == d { for (i = 2; i <= NF; i++) { split($i, kv, "="); if (kv[1] == f) print kv[2] } }' \
        "$HERE/data/datasets.lock"
}
# The dataset and tokenizer come from the cache setup.sh filled, so nothing is
# downloaded inside the measured window.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
DATASET_REPO=$(lock_field "$DATASET" repo)
[[ -n $DATASET_REPO ]] || die "$DATASET is not in data/datasets.lock"
DATASET_REVISION=$("$PYTHON" "$HERE/dataset_revision.py" "$DATASET_REPO") \
    || die "$PYTHON cannot load $DATASET_REPO offline from ${HF_HOME:-the default HF_HOME}; run setup.sh, or set AGENTX_VENV"
if [[ $DATASET_REVISION != "$(lock_field "$DATASET" revision)" ]]; then
    [[ ${ALLOW_DATASET_DRIFT:-} == 1 ]] || die "cached $DATASET_REPO is $DATASET_REVISION, the lock says $(lock_field "$DATASET" revision)"
    echo "run_agentx: WARNING cached $DATASET_REPO is $DATASET_REVISION, not the locked revision" >&2
fi
mkdir -p "$OUT"
{
    for key in URL TOKENIZER SERVED_MODEL_NAME DATASET CONCURRENCY MAX_CONTEXT_LENGTH \
               BENCHMARK_DURATION RANDOM_SEED ENDPOINT SLICE_DURATION DEPLOYMENT LOAD_POINT \
               HW DECODE_GPUS PREFILL_GPUS SCALED CONCURRENCY_SCALE METRICS_PREFILL METRICS_DECODE \
               EXTRA_ARGS PRESET WARMUP_REQUESTS_PER_LANE \
               MODEL_PREFIX FRAMEWORK PRECISION SPEC_DECODING SERVER_IMAGE \
               PREFILL_INSTANCES DECODE_INSTANCES PREFILL_TP PREFILL_EP DECODE_TP DECODE_EP; do
        echo "$key=${!key:-}"
    done
    echo "AGENTX_VERSION=$("$AGENTX" --version 2>&1 | tail -1)"
    echo "DATASET_REPO=$DATASET_REPO"
    echo "DATASET_REVISION=$DATASET_REVISION"
    echo "STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/run.env"
"$PYTHON" "$HERE/inferencex.py" check --source "$INFERENCEX_DIR" "$OUT" \
    || die "the cell could not be scored; fix the setting above, or run setup.sh"

rc=0
"$AGENTX" "${ARGS[@]}" 2>&1 | tee "$OUT/agentx.log" || rc=${PIPESTATUS[0]}
echo "FINISHED=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/run.env"
echo "AGENTX_EXIT=$rc" >> "$OUT/run.env"
"$PYTHON" "$HERE/summarize.py" "$OUT" || echo "run_agentx: summarize.py failed; the raw results are in $OUT" >&2
score_rc=0
"$PYTHON" "$HERE/inferencex.py" score --source "$INFERENCEX_DIR" "$OUT" || score_rc=$?
((rc == 0)) && rc=$score_rc
exit "$rc"

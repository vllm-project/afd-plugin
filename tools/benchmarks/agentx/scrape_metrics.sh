#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Scrape the vLLM gauges and counters a P/D comparison needs from engine
# /metrics endpoints, once per METRICS_INTERVAL_S, into a TSV file until
# killed. With data parallelism one API server reports every engine of its
# instance (label engine="<rank>"), so one URL per instance is enough.
#
# Usage:
#   METRICS_PREFILL="http://p0:18301" METRICS_DECODE="http://d0:18303" \
#       tools/benchmarks/agentx/scrape_metrics.sh metrics.tsv
#
# Columns: timestamp role endpoint metric labels value
set -uo pipefail

OUT=${1:?usage: scrape_metrics.sh OUT.tsv}
INTERVAL=${METRICS_INTERVAL_S:-1}
PATTERN=${METRICS_PATTERN:-'^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|prefix_cache_queries|prefix_cache_hits|prompt_tokens_by_source|request_success|generation_tokens)'}

printf 'timestamp\trole\tendpoint\tmetric\tlabels\tvalue\n' > "$OUT"
trap 'exit 0' TERM INT
while true; do
    ts=$(date +%s)
    for role in prefill decode; do
        urls=${METRICS_PREFILL:-}
        [[ $role == decode ]] && urls=${METRICS_DECODE:-}
        for url in $urls; do
            url=${url%/}
            curl -s -m 2 "$url/metrics" | grep -E "$PATTERN" | grep -v '_created' |
                awk -v ts="$ts" -v role="$role" -v ep="$url" '{
                    value = $NF; line = $0
                    sub(/[ \t]+[^ \t]+$/, "", line)
                    name = line; labels = ""
                    i = index(line, "{")
                    if (i) { name = substr(line, 1, i - 1); labels = substr(line, i + 1); sub(/}$/, "", labels) }
                    printf "%s\t%s\t%s\t%s\t%s\t%s\n", ts, role, ep, name, labels, value
                }' >> "$OUT"
        done
    done
    sleep "$INTERVAL" &
    wait $!
done

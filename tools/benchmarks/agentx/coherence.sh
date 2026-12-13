#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Send the fixed prompts of data/coherence_prompts.jsonl through a deployment
# at temperature 0 and write one JSON line per prompt with the answer. Run it
# on every deployment before benchmarking and compare the answers: garbled
# output invalidates every throughput number.
#
# Usage:
#   URL=http://proxy:18305 tools/benchmarks/agentx/coherence.sh > coherence.jsonl
#
# Variables (default):
#   URL                client endpoint base URL       (required)
#   SERVED_MODEL_NAME  model name clients send        (glm-5.3)
#   MAX_TOKENS         answer length                  (256)
#   PROMPTS            prompt file                    (data/coherence_prompts.jsonl)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
URL=${URL:?set URL to the client endpoint of the deployment}
export URL=${URL%/} SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm-5.3} MAX_TOKENS=${MAX_TOKENS:-256}

python3 - "${PROMPTS:-$HERE/data/coherence_prompts.jsonl}" <<'PY'
import json
import os
import sys
import time
import urllib.request

url = os.environ["URL"] + "/v1/chat/completions"
failed = 0
with open(sys.argv[1], encoding="utf-8") as prompts:
    for line in prompts:
        if not line.strip():
            continue
        prompt = json.loads(line)
        body = {
            "model": os.environ["SERVED_MODEL_NAME"],
            "messages": prompt["messages"],
            "max_tokens": int(os.environ["MAX_TOKENS"]),
            "temperature": 0,
            "seed": 0,
        }
        request = urllib.request.Request(
            url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                reply = json.load(response)
            answer = reply["choices"][0]["message"].get("content")
            error = None
        except Exception as exc:  # noqa: BLE001 - reported per prompt
            answer, error, failed = None, str(exc), failed + 1
        record = {
            "id": prompt["id"],
            "answer": answer,
            "error": error,
            "seconds": round(time.monotonic() - start, 2),
        }
        print(json.dumps(record, ensure_ascii=False), flush=True)
sys.exit(1 if failed else 0)
PY

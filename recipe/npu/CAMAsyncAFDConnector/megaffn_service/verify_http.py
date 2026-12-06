# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""Send requests to already started A/F; never start or stop another process."""
import argparse
import json
from pathlib import Path
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", required=True)
parser.add_argument("--port", type=int, default=59311)
parser.add_argument("--output", type=Path, default=Path("http-result.json"))
args = parser.parse_args()
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
results = []
for count in (8, 64, 8):
    payload = dict(model=args.model, prompt=[42]*count,
                   max_tokens=8, min_tokens=8, ignore_eos=True,
                   temperature=0, seed=42, stream=False, return_token_ids=True)
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with client.open(request, timeout=300) as response:
        row = dict(status=response.status, prompt_tokens=count, response=json.load(response))
    results.append(row)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n")
    assert row["status"] == 200 and row["response"]["usage"]["completion_tokens"] == 8, row
assert results[0]["response"]["choices"][0]["text"] == results[2]["response"]["choices"][0]["text"]
print("3 HTTP requests passed; this is not a numerical-accuracy acceptance test.")

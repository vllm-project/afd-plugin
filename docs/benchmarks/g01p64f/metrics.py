"""Recalculate the formal client metrics from local, private run files."""
import json
from pathlib import Path
import statistics
import sys

from stream_phases import report

loc = Path(sys.argv[1])
run = loc / "run"
rows = json.loads((run / "formal.json").read_bytes())
gaps = []
ttft = []
for row in rows:
    data = json.loads((run / ("req%02d.output.json" % row["index"])).read_bytes())
    ts = data["chunks"]
    if len(ts) != 1024 or row["reason"] != "length":
        raise ValueError(row["index"])
    gaps.extend((b - a) * 1000 for a, b in zip(ts, ts[1:]))
    ttft.append(ts[0] - row["start"])
if len(rows) != 25 or len(gaps) != 25575:
    raise ValueError("Incomplete workload")
start = min(row["start"] for row in rows)
percentiles = statistics.quantiles(gaps, n=100, method="inclusive")
print(json.dumps(dict(tpot_ms=statistics.mean(gaps), p95_ms=percentiles[94],
                      p99_ms=percentiles[98], ttft_s=statistics.mean(ttft),
                      pa_last_s=max(row["pa_end"] for row in rows) - start,
                      out_tps=25600 / (max(row["end"] for row in rows) - start))))
report(loc)

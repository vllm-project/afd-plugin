"""One service lifetime. Run only after the unprofiled benchmark has closed."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import stage_client


def main(root, listen, ports):
    baseline = stage_client.load(root.parents[1] / "p31_bperf1/run/formal.json")
    assert len(baseline) == 25 and all(row["ok"] for row in baseline)
    assert (root.parents[1] / "p31_bperf1/run/bench.ok").exists()
    initial = stage_client.load(root / "healthy.json")
    pids = stage_client.load(root / "pids.json")
    roles = ("pa","da")
    history = []
    def guard():
        assert not any((root / x).exists() for x in ("exit.json", "abort", "finished"))
        assert 0 <= time.time() - (root / "heartbeat").stat().st_mtime < 35
        assert stage_client.load(root / "pids.json") == pids
        owners = listen()
        for port in ports.values():
            assert owners.get(port) and sorted(owners[port]) == sorted(initial[str(port)])

    def post(role, action):
        guard()
        t = time.time()
        endpoint = f"http://127.0.0.1:{ports[role]}/{action}_profile"
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}), stage_client.NoRedirect())
        request = urllib.request.Request(endpoint, method="POST")
        with client.open(request, timeout=300) as response:
            assert response.status == 200
            response.read()
        print("PROFILE", role, action, "OK", time.time(), flush=True)
        return dict(role=role, action=action, begin=t, end=time.time(), status=200)

    def both(action):
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(post, role, action) for role in roles]
            errors = []
            for call in calls:
                try:
                    history.append(call.result())
                except Exception as exc:
                    errors.append(str(exc))
            stage_client.write(root / f"profile.{action}.json", dict(events=history, errors=errors, pids=pids))
            if errors:
                raise RuntimeError(errors)

    guard()
    for role in roles:
        assert not any((root / f"torch_prof_{role}").iterdir())
    stage_client.validate(stage_client.load(root / "plan.json"), stage_client.load(root / "ids.json"),
                          stage_client.load(root / "debug.json"))
    try:
        both("start")
        stage_client.main(root, listen, ports)
    finally:
        both("stop")
    guard()
    assert (root / "debug.ok").exists()
    (root / "profile.http.ok").touch(exist_ok=False)

"""Debug client for the isolated 1231 watch.py hook. CLI only checks an offline plan."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import urllib.request

PHASES = ("pa", "da", "pd")
MAX_TIMEOUT = 600


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def option(cmd, key):
    require(cmd.count(key) == 1, f"missing or repeated {key}")
    return cmd[cmd.index(key) + 1]


def validate(plan, ids, cfg):
    phases = cfg["phases"]
    require(isinstance(phases, list) and 1 <= len(phases) <= 8
            and all(name in PHASES for name in phases), "invalid phase list")
    require(set(cfg) == {"phases", "requests", "da_input", "output"}, "unknown workload settings")
    for key, low, high in (("requests", 1, 8), ("da_input", 1, 64), ("output", 2, 1024)):
        require(type(cfg[key]) is int and low <= cfg[key] <= high, key)
    require(len(ids) >= cfg["requests"] + 1, "not enough input sequences")
    for seq in ids[1:cfg["requests"] + 1]:
        require(len(seq) == 16384 and all(type(t) is int and t >= 0 for t in seq), "input tokens")
    ports = {}
    models = set()
    for role, expected in (("pa", "pa"), ("da", "da"), ("ffn", "shared_ffn")):
        cmd = plan["commands"][role]
        afd = json.loads(option(cmd, "--additional-config"))["afd"]
        extra = afd["connector_extra_config"]
        require((afd["num_attention_ranks"], afd["num_ffn_ranks"]) == (4, 4)
                and afd["ffn_compute_backend"] == "mega_ffn"
                and afd["mega_ffn_execution_mode"] == "persistent"
                and afd["connector"] == "CAMAsyncAFDConnector"
                and extra["cam_version"] == "v2" and extra["dispatch_dtype"] == "bf16"
                and extra["attention_topology"] == "mixed" and extra["num_pa_dps"] == 2
                and extra["cam_v2_pd_role"] == expected, f"incompatible topology on {role}")
        require(option(cmd, "--host") == "127.0.0.1", "only local services supported")
        ports[role] = int(option(cmd, "--port"))
        models.add(option(cmd, "--served-model-name"))
        if role != "ffn":
            kv = json.loads(option(cmd, "--kv-transfer-config"))
            require(kv["kv_connector"] == "MooncakeHybridConnector"
                    and kv["kv_role"] == ("kv_producer" if role == "pa" else "kv_consumer"), "KV role")
    require(len(set(ports.values())) == 3 and len(models) == 1, "ports or models disagree")
    return ports, models.pop()


def payload(model, tokens, n, transfer=None):
    body = dict(model=model, prompt=tokens, min_tokens=n, max_tokens=n,
                ignore_eos=True, temperature=0, stream=n > 1)
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    if transfer is not None:
        body["kv_transfer_params"] = transfer
    return body


def probe(phase, index, tokens, cfg, model, send):
    row = {"phase": phase, "index": index, "calls": []}

    def call(role, body):
        start = time.monotonic()
        reply = send(role, body)
        elapsed = time.monotonic() - start
        usage = reply["usage"]
        require(usage["prompt_tokens"] == len(body["prompt"])
                and usage["completion_tokens"] == body["max_tokens"]
                and reply["choices"][0]["finish_reason"] == "length", "incomplete response")
        row["calls"].append(dict(role=role, id=reply["id"], seconds=elapsed,
                                 input=usage["prompt_tokens"], output=usage["completion_tokens"]))
        if role == "da":
            chunks = reply["chunks"]
            require(len(chunks) >= 2 and chunks == sorted(chunks), "missing DA timing data")
            row["calls"][-1].update(
                ttft_ms=(chunks[0] - start) * 1000,
                tpot_ms=(chunks[-1] - chunks[0]) * 1000 / (usage["completion_tokens"] - 1),
                chunk_offsets_ms=[(x-start)*1000 for x in chunks],
            )
        return reply

    transfer = None
    if phase in ("pa", "pd"):
        request = None
        if phase == "pd":
            request = dict(do_remote_decode=True, do_remote_prefill=False,
                           remote_engine_id=None, remote_block_ids=None, remote_host=None, remote_port=None)
        reply = call("pa", payload(model, tokens, 1, request))
        if phase == "pd":
            transfer = reply["kv_transfer_params"]
            blocks = transfer["remote_block_ids"]
            require(transfer["do_remote_prefill"] is True and transfer["remote_engine_id"]
                    and blocks and (not isinstance(blocks[0], list) or any(blocks)), "missing fresh KV handoff")
            row["block_groups_or_ids"] = len(blocks)
    if phase in ("da", "pd"):
        prompt = tokens if phase == "pd" else tokens[:cfg["da_input"]]
        call("da", payload(model, prompt, cfg["output"], transfer))
    return row


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def read_stream(response):
    chunks = []
    result = {"chunks": chunks}
    deadline = time.monotonic() + MAX_TIMEOUT
    for line in response:
        timestamp = time.monotonic()
        require(timestamp < deadline, "stream timed out")
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if event == b"[DONE]":
            return result
        obj = json.loads(event)
        require("error" not in obj, "stream error")
        if obj.get("usage"):
            result["usage"] = obj["usage"]
        if obj.get("choices"):
            first = obj["choices"][0]
            if first.get("text"):
                chunks.append(timestamp)
            if first.get("finish_reason"):
                result.update(choices=[first], id=obj["id"])
    raise ValueError("stream missing DONE")


def run(root, listen, ports, post):
    cfg = load(root / "debug.json")
    ids = load(root / "ids.json")
    expected, model = validate(load(root / "plan.json"), ids, cfg)
    require(ports == expected, "watcher ports differ from plan")
    initial = load(root / "healthy.json")

    def guard():
        require(not any((root / x).exists() for x in ("abort", "exit.json", "finished")), "stopped")
        require((root / "client.ready").exists()
                and 0 <= time.time() - (root / "heartbeat").stat().st_mtime < 35, "watcher unavailable")
        current = listen()
        for port in ports.values():
            require(initial.get(str(port)) and sorted(current.get(port, [])) == sorted(initial[str(port)]),
                    "listener owner changed")

    def send(role, body):
        guard()
        return post(ports[role], body)

    guard()
    out = root / "debug"
    out.mkdir()
    for seq, name in enumerate(cfg["phases"]):
        print("DEBUG_BEGIN", seq, name, flush=True)
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=cfg["requests"]) as pool:
            futures = [pool.submit(probe, name, i, ids[i], cfg, model, send)
                       for i in range(1, cfg["requests"] + 1)]
            results = [job.result() for job in futures]
        guard()
        write(out / f"{seq:02d}-{name}.json", {"wall_s": time.monotonic() - start, "results": results})
        print("DEBUG_END", seq, name, flush=True)
    (root / "debug.ok").open("x").close()


def main(root, listen, ports):
    """Imported by watch.py in an isolated debug launcher. Never starts a server."""
    def post(port, body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=MAX_TIMEOUT) as response:
            require(response.status == 200, "HTTP error")
            return read_stream(response) if body["stream"] else json.load(response)

    run(root, listen, ports, post)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate files only, zero service calls.")
    parser.add_argument("run", type=Path, help="contains plan.json and ids.json")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("debug.json"))
    args = parser.parse_args()
    config = load(args.config)
    print("OFFLINE_ONLY", validate(load(args.run / "plan.json"), load(args.run / "ids.json"), config), config)

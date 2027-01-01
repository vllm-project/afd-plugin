# SPDX-License-Identifier: Apache-2.0
"""Prepare and audit the paired two-round benchmark. Never start a service."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "g01p64f"
MK = "eda5dec3c644c68f7c7a05df4dea323fdfb83ba9"
TREE = "232be844951fc26d9873d26d8542ccfb9da618c9"
MODEL = "afd_plugin/model_executor/models/npu/"
ADDITIONS = {
    MODEL + "deepseek_v41.py": "28d6166d44a84ab97b708079cdac30779071a847cc41d571e4f18d9f7f5d2bc6",
    MODEL + "v41_attn_overlap.py": "03fb74dbe9002236c413a5628a2c5b51006987bf62c6093b92365af99ad71f35",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(dest):
    manifest = dest / "sha256sums"
    files = [line.split()[1] for line in manifest.read_text().splitlines()]
    if any(Path(f).name != f for f in files):
        raise ValueError("Invalid manifest")
    manifest.write_text("".join(f"{digest(dest / f)}  {f}\n" for f in files))


def prepare(dest):
    subprocess.run([sys.executable, BASE / "render.py"], check=True)
    subprocess.run(["git", "apply", HERE / "two-rounds.patch"], cwd=dest, check=True)
    script = dest / "build-mega.sh"
    text = script.read_text()
    old = "branch --show-current) == goal/g01p64f"
    old_tree = "29dbfe27037d78d37c78b83f40acbdbe17be36f4"
    if text.count(old) != 1 or text.count(old_tree) != 1:
        raise ValueError("Unexpected build template")
    script.write_text(text.replace(old, f"rev-parse HEAD) == {MK}").replace(old_tree, TREE))
    sources = dest / "afd-sources.sha256"
    hashes = {}
    for line in sources.read_text().splitlines():
        checksum, name = line.split()
        hashes[name] = checksum
    hashes.update(ADDITIONS)
    if len(hashes) != 177:
        raise ValueError("Unexpected source inventory")
    sources.write_text("".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())))
    exp = dest / "experiment.json"
    data = json.loads(exp.read_bytes())
    data["source_commit"] = MK
    data["lib_sha256"] = dict.fromkeys(data["lib_sha256"])
    exp.write_text(json.dumps(data, indent=2))
    # Old deployment and evidence describe the previous binaries only.
    for name in ("cam-service-deployment.json", "evidence.json"):
        (dest / name).rename(dest / ("historical-" + name))
    refresh(dest)


def bind(dest):
    if (dest / "precheck.log").exists() or any((dest / "run").iterdir()):
        raise ValueError("Use an unstarted benchmark directory")
    subprocess.run(["sha256sum", "-c", "sha256sums"], cwd=dest, check=True)
    exp = dest / "experiment.json"
    data = json.loads(exp.read_bytes())
    manifest = Path(data["mk_work"]) / "output/ffn-build-manifest.json"
    built = json.loads(manifest.read_bytes())
    if data["source_commit"] != MK or built["source_commit"] != MK:
        raise ValueError("Wrong MegaFFN revision")
    if not (built["actual_cs_transport"] and built["actual_dispatch_recv"]
            and not built["test_only_local_transport"]):
        raise ValueError("Expected real transport")
    for root, key in ((manifest.parent, "files"), (manifest.parent.parent / "aicpu", "overlay_files")):
        for item in built[key]:
            if digest(root / item["path"]) != item["sha256"]:
                raise ValueError(item["path"])
    for lib in data["lib_sha256"]:
        data["lib_sha256"][lib] = digest(manifest.parent / "lib" / lib)
    subprocess.run(["sha256sum", "-c", dest / "afd-sources.sha256"],
                   cwd=data["runtime"], check=True)
    exp.write_text(json.dumps(data, indent=2))
    refresh(dest)


def report(dest, reference):
    root = dest / "run"
    ids = [json.loads((root / "warmup.json").read_bytes())]
    for n, source in enumerate((root / "round1", root), 1):
        view = dest / f"metrics{n}"
        target = view / "run"
        target.mkdir(parents=True, exist_ok=False)
        for item in [*source.glob("req*.json"), source / "formal.json", root / "ids.json"]:
            (target / item.name).symlink_to(item.resolve())
        rows = json.loads((source / "formal.json").read_bytes())
        ids.extend(rows)
        if max(x["start"] for x in rows) >= min(x["end"] for x in rows):
            raise ValueError("Concurrency below 25")
        for i in range(1, 26):
            name = f"req{i:02d}.output.json"
            text = json.loads((source / name).read_bytes())["text"]
            if not text or text != json.loads((reference / name).read_bytes())["text"]:
                raise ValueError(f"Text mismatch in round {n}, request {i}")
        subprocess.run([sys.executable, dest / "metrics.py", view], cwd=view, check=True)
    if any(len({x[k] for x in ids}) != 51 for k in ("pa_id", "da_id")):
        raise ValueError("Request ID reuse")
    print("50 matching responses, 51 distinct PA/DA pairs")


if __name__ == "__main__":
    folder = Path(os.environ["AFD_ROOT"]) / "work/g01p64f"
    if sys.argv[1:] == ["prepare"]:
        prepare(folder)
    elif sys.argv[1:] == ["bind"]:
        bind(folder)
    elif len(sys.argv) == 3 and sys.argv[1] == "report":
        report(folder, Path(sys.argv[2]))
    else:
        raise SystemExit("Use prepare, bind, or report <baseline-run-dir>")

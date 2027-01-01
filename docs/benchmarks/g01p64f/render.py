"""Render a new, private benchmark directory without starting any services."""
import hashlib
import os
from pathlib import Path
import re
import shutil

src = Path(__file__).resolve().parent
keys = ("ROOT", "MODEL", "VENV", "HOST_ENV", "CONTAINER", "CID", "GUARD")
values = {k: os.environ["AFD_" + k] for k in keys}
for key, value in values.items():
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", value):
        raise ValueError(key)
    if key in ("ROOT", "MODEL", "VENV", "HOST_ENV") and not Path(value).is_absolute():
        raise ValueError(key)
if not re.fullmatch(r"[0-9a-f]{64}", values["CID"]):
    raise ValueError("CID")
dest = Path(values["ROOT"]) / "work/g01p64f"
dest.mkdir(mode=0o700, parents=True, exist_ok=False)
(dest / "run").mkdir(mode=0o700)
for f in src.iterdir():
    if f.suffix == ".in":
        text = f.read_text(encoding="utf8")
        for key, value in values.items():
            text = text.replace("@" + key + "@", value)
        if re.search(r"@[A-Z_]+@", text):
            raise ValueError(f.name)
        (dest / f.stem).write_text(text, encoding="utf8")
    elif f.suffix in (".py", ".json", ".sha256", ".gitlink"):
        shutil.copyfile(f, dest / f.name)
names = ["watch.py", "launch.py", "env.sh", "stage_client.py", "profile_phase.py",
         "parse_profile.py", "bench.py", "experiment.json"]
with (dest / "sha256sums").open("w") as out:
    for name in names:
        digest = hashlib.sha256((dest / name).read_bytes()).hexdigest()
        print(digest, name, file=out)
print(dest)

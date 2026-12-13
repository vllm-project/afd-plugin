#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Print the revision of a Hugging Face dataset that AgentX will load.

``dataset_revision.py REPO`` loads REPO with the call AgentX makes
(``load_dataset(REPO, split="train")``, no revision) and prints the commit the
loaded copy comes from: the last directory of its cache files. Run online, it
fills the HF cache; run with ``HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1``, it
shows the revision an offline AgentX run will read. Needs the AgentX venv
(``datasets``).
"""

import sys
from pathlib import Path

from datasets import load_dataset


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: dataset_revision.py REPO", file=sys.stderr)
        return 2
    rows = load_dataset(sys.argv[1], split="train")
    if not rows.cache_files:
        print(f"{sys.argv[1]}: loaded copy has no cache files", file=sys.stderr)
        return 1
    print(f"{sys.argv[1]}: {len(rows)} traces", file=sys.stderr)
    print(Path(rows.cache_files[0]["filename"]).parent.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

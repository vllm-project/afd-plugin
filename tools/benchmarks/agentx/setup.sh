#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Prepare the AgentX client once per volume: a venv with agentx-harness, the
# trace datasets in the HF cache (fetched with the same datasets.load_dataset
# call AgentX makes, after checking each one's revision against
# data/datasets.lock), and a tokenizer check. Runs need network access only
# here; run_agentx.sh then works offline. See tools/benchmarks/agentx/README.md.
#
# Usage:
#   AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
#   TOKENIZER=/models/GLM-5.3 tools/benchmarks/agentx/setup.sh
#
# Variables (default):
#   AGENTX_VENV          venv to create or reuse                     (required)
#   AGENTX_VERSION       agentx-harness version                      (1.0.14)
#   DATASETS             AgentX dataset names, space separated       (semianalysis_cc_traces_weka_062126_256k)
#   TOKENIZER            tokenizer dir or HF id to check             (empty: skip)
#   HF_HOME              HF cache the runs will read                 (inherited)
#   ALLOW_DATASET_DRIFT  1 = warn instead of stop on a new revision  (empty)
#   VENV_PYTHON          interpreter for the venv, 3.11-3.13         (python3)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AGENTX_VENV=${AGENTX_VENV:?set AGENTX_VENV to the venv path}
AGENTX_VERSION=${AGENTX_VERSION:-1.0.14}
DATASETS=${DATASETS:-semianalysis_cc_traces_weka_062126_256k}
TOKENIZER=${TOKENIZER:-}
PY=$AGENTX_VENV/bin/python

die() {
    echo "setup: $*" >&2
    exit 1
}

lock_field() {  # lock_field DATASET FIELD
    awk -v d="$1" -v f="$2" '$1 == d { for (i = 2; i <= NF; i++) { split($i, kv, "="); if (kv[1] == f) print kv[2] } }' \
        "$HERE/data/datasets.lock"
}

# 1. The venv. The client's pins differ from vLLM's, so it never shares the
#    serving environment.
if [[ ! -x $AGENTX_VENV/bin/agentx ]]; then
    if command -v uv > /dev/null; then
        uv venv --python "${VENV_PYTHON:-python3}" "$AGENTX_VENV"
        uv pip install --python "$PY" "agentx-harness==$AGENTX_VERSION"
    else
        "${VENV_PYTHON:-python3}" -m venv "$AGENTX_VENV"
        "$PY" -m pip install --quiet "agentx-harness==$AGENTX_VERSION"
    fi
fi
installed=$("$PY" -c 'import importlib.metadata as m; print(m.version("agentx-harness"))')
[[ $installed == "$AGENTX_VERSION" ]] || die "$AGENTX_VENV has agentx-harness $installed, want $AGENTX_VERSION"
echo "agentx $installed"

# 2. The datasets, at the locked revision.
for dataset in $DATASETS; do
    repo=$(lock_field "$dataset" repo)
    revision=$(lock_field "$dataset" revision)
    [[ -n $repo ]] || die "$dataset is not in data/datasets.lock"
    current=$("$PY" -c 'import sys; from huggingface_hub import HfApi; print(HfApi().dataset_info(sys.argv[1]).sha)' "$repo")
    if [[ $current != "$revision" ]]; then
        [[ ${ALLOW_DATASET_DRIFT:-} == 1 ]] || die "$repo is at $current, the lock says $revision (ALLOW_DATASET_DRIFT=1 to accept; record it)"
        echo "setup: WARNING $repo is at $current, not the locked $revision" >&2
    fi
    # AgentX loads the default branch with this exact call; fill the cache the
    # same way, so that offline runs find it.
    "$PY" - "$repo" <<'PY'
import sys
from datasets import load_dataset

rows = load_dataset(sys.argv[1], split="train")
print(f"dataset {sys.argv[1]}: {len(rows)} traces")
PY
    echo "dataset $dataset revision $current"
done

# 3. The tokenizer AgentX will count tokens with.
if [[ -n $TOKENIZER ]]; then
    "$PY" - "$TOKENIZER" <<'PY'
import sys
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
print(f"tokenizer {type(tokenizer).__name__}: {len(tokenizer('hello world')['input_ids'])} tokens for 'hello world'")
PY
fi

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Prepare the AgentX client once per volume: a venv with agentx-harness, and
# the trace datasets in the HF cache, fetched with the call AgentX makes and
# then checked, read offline as a run reads them, against the revision in
# data/datasets.lock. It also fetches the pinned InferenceX source whose scorer
# and validator inferencex.py runs. Runs need network access only here; run_agentx.sh then
# works offline. See tools/benchmarks/agentx/README.md.
#
# Usage:
#   AGENTX_VENV=/models/.agentx-venv HF_HOME=/models/.hf_home \
#       tools/benchmarks/agentx/setup.sh
#
# Variables (default):
#   AGENTX_VENV          venv to create or reuse                     (required)
#   AGENTX_VERSION       agentx-harness version                      (1.0.15)
#   DATASETS             AgentX dataset names, space separated       (semianalysis_cc_traces_weka_062126)
#   INFERENCEX_DIR       where the InferenceX source goes            ($AGENTX_VENV/inferencex)
#   HF_HOME              HF cache the runs will read                 (inherited)
#   ALLOW_DATASET_DRIFT  1 = warn instead of stop on another revision (empty)
#   VENV_PYTHON          interpreter for the venv, 3.11-3.13         (with uv, any of them; else python3)
#   UV_PYTHON_INSTALL_DIR  where uv puts an interpreter it downloads ($AGENTX_VENV-python)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AGENTX_VENV=${AGENTX_VENV:?set AGENTX_VENV to the venv path}
AGENTX_VERSION=${AGENTX_VERSION:-1.0.15}
DATASETS=${DATASETS:-semianalysis_cc_traces_weka_062126}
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
#    The install also runs on an existing venv, which brings it to these pins.
#    PyArrow 27 cannot read the uncapped traces; InferenceX's client excludes it too.
packages=("agentx-harness==$AGENTX_VERSION" "pyarrow<27")
#    AgentX needs Python 3.11-3.13: on 3.14, which the vLLM 0.36.0 image has, its
#    services die at startup. uv does not enforce the upper bound, so the version is
#    checked here. uv downloads a missing interpreter next to the venv, where every
#    pod that mounts the volume finds it.
if command -v uv > /dev/null; then
    export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$AGENTX_VENV-python}
    [[ -x $PY ]] || uv venv --python "${VENV_PYTHON:->=3.11,<3.14}" "$AGENTX_VENV"
    uv pip install --python "$PY" "${packages[@]}"
else
    [[ -x $PY ]] || "${VENV_PYTHON:-python3}" -m venv "$AGENTX_VENV"
    "$PY" -m pip install --quiet "${packages[@]}"
fi
"$PY" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' \
    || die "$AGENTX_VENV has $("$PY" --version), AgentX needs 3.11-3.13; remove it and run setup.sh again (VENV_PYTHON picks the interpreter)"
installed=$("$PY" -c 'import importlib.metadata as m; print(m.version("agentx-harness"))')
[[ $installed == "$AGENTX_VERSION" ]] || die "$AGENTX_VENV has agentx-harness $installed, want $AGENTX_VERSION"
echo "agentx $installed"

# 2. InferenceX's scorer and validator, at the commit inferencex.py pins.
"$PY" "$HERE/inferencex.py" fetch --source "${INFERENCEX_DIR:-$AGENTX_VENV/inferencex}"

# 3. The datasets. AgentX loads the current revision (it passes none), so fetch
#    with its call, then read the copy back offline, as run_agentx.sh does, and
#    compare that revision with the lock.
for dataset in $DATASETS; do
    repo=$(lock_field "$dataset" repo)
    locked=$(lock_field "$dataset" revision)
    [[ -n $repo ]] || die "$dataset is not in data/datasets.lock"
    "$PY" "$HERE/dataset_revision.py" "$repo" > /dev/null
    cached=$(HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PY" "$HERE/dataset_revision.py" "$repo")
    if [[ $cached != "$locked" ]]; then
        [[ ${ALLOW_DATASET_DRIFT:-} == 1 ]] \
            || die "$repo is cached at $cached, the lock says $locked (ALLOW_DATASET_DRIFT=1 to accept; record it)"
        echo "setup: WARNING $repo is cached at $cached, not the locked $locked" >&2
    fi
    echo "dataset $dataset revision $cached"
done

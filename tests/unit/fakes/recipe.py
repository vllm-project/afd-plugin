# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Dry runs (``AFD_DRY_RUN=1``) of the GPU recipes on the shared launchers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Run settings the tests set themselves; the caller's values stay out.
RUN_SETTINGS = frozenset(
    {
        "FFN_LAUNCH",
        "LAYOUT",
        "POD",
        "FFN_TP",
        "ATTN_TP",
        "NUM_PREFILL",
        "SERVE_HOST",
        "FFN_STATUS_HOST",
        # pd_multipod.sh
        "ROLE",
        "POD_INDEX",
        "HW",
        "DBO",
        "MODE",
        "LEADER_HOST",
        "NIXL_HOST",
        "PREFILL_HOSTS",
        "DECODE_HOSTS",
        "PODS_PER_INSTANCE",
        "GPUS_PER_POD",
        "PD_RECIPE_LIB",
        "UCX_TLS",
        "NUM_SPECULATIVE_TOKENS",
        "NUM_SPECULATIVE_TOKENS_PREFILL",
        "CUDAGRAPH_CAPTURE_SIZES",
        "MAX_NUM_SEQS_ATTN",
        "MAX_NUM_SEQS_DECODE",
        "PREFILL_INSTANCES",
        "DECODE_INSTANCES",
        "ENABLE_MTP",
        "ENABLE_PREFIX_CACHING",
    }
)
# Attention's request shaping, which the FFN service never gets.
REQUEST_SHAPING = (
    "--max-num-seqs",
    "--max-num-batched-tokens",
    "--max-model-len",
    "--max-cudagraph-capture-size",
    "cudagraph_capture_sizes",
)


def run(recipe: Path, **env: str) -> subprocess.CompletedProcess[str]:
    launch_env = {
        key: value for key, value in os.environ.items() if key not in RUN_SETTINGS
    }
    launch_env.update(AFD_DRY_RUN="1", MODEL_PATH="/models/m", **env)
    return subprocess.run(
        ["bash", str(recipe)], env=launch_env, capture_output=True, text=True
    )


def commands(recipe: Path, **env: str) -> dict[str, str]:
    """This pod's printed command lines, keyed by log name."""
    result = run(recipe, **env)
    assert result.returncode == 0, result.stderr
    return {
        log: command
        for command, log in (
            line.rsplit("> ", 1) for line in result.stdout.splitlines()
        )
    }

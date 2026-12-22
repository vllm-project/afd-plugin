# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU DeepEP M2N launch validation happens on the CPU, before any device."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from afd_plugin.ffn_faas.platforms import get_platform_adapter

REPO_ROOT = Path(__file__).resolve().parents[3]
NATIVE_MODULES = ("torch", "vllm", "afdep", "deep_gemm")
GRAPH = ("--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}')
HUB_MODEL_ID = "Qwen/Qwen3-30B-A3B"


def _afd_config(**overrides) -> str:
    afd = {
        "role": "ffn",
        "connector": "DeepEPM2NAFDConnector",
        "port": 6239,
        "num_attention_ranks": 2,
        "num_ffn_ranks": 2,
        "compute_gate_on_attention": True,
        **overrides,
    }
    return json.dumps({"afd": afd})


@pytest.fixture
def launch_env(monkeypatch):
    """A two-rank torchrun environment for F rank 1."""
    for key, value in {"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"}.items():
        monkeypatch.setenv(key, value)


@pytest.fixture
def configure(tmp_path):
    """Parse a native ``serve`` command line and configure the GPU adapter."""
    pytest.importorskip("vllm")
    from afd_plugin.ffn_faas.__main__ import create_parser

    local_model = tmp_path / "model"
    local_model.mkdir()

    def run(*options, afd=None, data_parallel_size="2", model=str(local_model)):
        adapter = get_platform_adapter("gpu-deepep-m2n")
        args = create_parser(adapter).parse_args(
            [
                "serve",
                model,
                "--backend",
                "gpu-deepep-m2n",
                "--data-parallel-size",
                data_parallel_size,
                "--enable-expert-parallel",
                "--additional-config",
                _afd_config(**(afd or {})),
                *options,
            ]
        )
        return adapter.configure(args), args

    return run


def test_backend_selection_imports_no_native_stack():
    script = (
        "import json, sys; "
        "from afd_plugin.ffn_faas.platforms import get_platform_adapter; "
        "get_platform_adapter('gpu-deepep-m2n'); "
        f"print(json.dumps([m for m in {NATIVE_MODULES!r} if m in sys.modules]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert json.loads(result.stdout) == []


def test_valid_launch_preserves_the_model_path_and_describes_the_rank(
    launch_env, configure, tmp_path
):
    launch, args = configure(*GRAPH, "--enable-dbo")

    assert (launch.rank, launch.local_rank) == (1, 1)
    assert launch.model_path == str((tmp_path / "model").resolve())
    assert launch.backend_name == "DeepEPM2NAFDConnector"
    assert launch.initial_status == {
        "num_lanes": 2,
        "graph_mode": "FULL_DECODE_ONLY",
        "dbo": True,
        "m2n_paired": False,
    }
    # The engine arguments vLLM builds the F-only config from.
    assert args.model == launch.model_path
    assert args.data_parallel_rank == 1
    assert args.distributed_executor_backend == "external_launcher"
    assert args.skip_tokenizer_init and args.enable_ep_weight_filter


def test_a_hugging_face_model_id_not_present_locally_is_left_to_vllm(
    launch_env, configure, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)  # no folder of that name here

    launch, args = configure("--enforce-eager", model=HUB_MODEL_ID)

    assert launch.model_path == HUB_MODEL_ID
    assert args.model == HUB_MODEL_ID


def test_a_missing_absolute_model_path_is_rejected(launch_env, configure, tmp_path):
    with pytest.raises(FileNotFoundError):
        configure("--enforce-eager", model=str(tmp_path / "missing"))


def test_eager_launch_runs_one_lane(launch_env, configure):
    launch, _ = configure("--enforce-eager")

    assert launch.initial_status["graph_mode"] == "eager"
    assert launch.initial_status["num_lanes"] == 1
    assert launch.initial_status["dbo"] is False


@pytest.mark.parametrize(
    "env, options, afd, message",
    [
        ({"WORLD_SIZE": "4"}, ("--enforce-eager",), {}, "must agree"),
        ({}, (), {}, "runs --enforce-eager or"),
        (
            {},
            ("--compilation-config", '{"cudagraph_mode":"FULL"}'),
            {},
            "runs --enforce-eager or",
        ),
        (
            {},
            ("--enforce-eager", "--tensor-parallel-size", "2"),
            {},
            "--tensor-parallel-size 1",
        ),
        (
            {},
            ("--enforce-eager",),
            {"connector": "P2pNcclAFDConnector"},
            "requires DeepEPM2NAFDConnector",
        ),
        (
            {},
            ("--enforce-eager",),
            {"connector_extra_config": {"num_lanes": 2}},
            "num_lanes",
        ),
    ],
    ids=[
        "world-size",
        "unset-graph-mode",
        "full-graph-mode",
        "tensor-parallel",
        "connector",
        "lanes-vs-dbo",
    ],
)
def test_invalid_launch_is_rejected(
    launch_env, configure, monkeypatch, env, options, afd, message
):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=message):
        configure(*options, afd=afd)


def test_cli_reports_a_bad_launch_as_a_usage_error(tmp_path):
    pytest.importorskip("vllm")
    model = tmp_path / "model"
    model.mkdir()
    env = {**os.environ, "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "afd_plugin.ffn_faas",
            "serve",
            str(model),
            "--backend",
            "gpu-deepep-m2n",
            "--data-parallel-size",
            "2",
            "--enable-expert-parallel",
            "--enforce-eager",
            "--additional-config",
            _afd_config(),
            "--status-port",
            "0",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 2
    assert "must agree" in result.stderr


def test_one_ffn_rank_leaves_the_data_parallel_rank_to_vllm(monkeypatch, configure):
    """A 2P1A1F-style single FFN rank: vLLM reads an explicit DP rank as
    external DP load balancing and refuses that at DP 1."""
    for key, value in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}.items():
        monkeypatch.setenv(key, value)
    launch, args = configure(
        *GRAPH,
        "--enable-dbo",
        afd={"num_attention_ranks": 1, "num_ffn_ranks": 1},
        data_parallel_size="1",
    )

    assert (launch.rank, launch.local_rank) == (0, 0)
    assert launch.initial_status["num_lanes"] == 2
    # vLLM selects external load balancing from these two engine arguments.
    from vllm.engine.arg_utils import EngineArgs

    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.data_parallel_rank is None
    assert not engine_args.data_parallel_external_lb

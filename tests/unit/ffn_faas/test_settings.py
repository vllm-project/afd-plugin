# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Standalone launch configuration preserves the existing CAM contract."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from afd_plugin.ffn_faas.platforms.npu.adapter import AscendCAMAdapter
from afd_plugin.ffn_faas.platforms.npu.settings import (
    FFNConfig,
    validate_native_expert_map,
    validate_static_experts,
)
from tests.unit.fakes.ffn_faas import cam_cli_args


@pytest.fixture
def settings():
    return FFNConfig(Path("/model"), ffn_ranks=4)


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")


@pytest.mark.parametrize("positional", [False, True])
def test_engine_configuration_keeps_user_values(checkpoint_dir, launcher, positional):
    args = cam_cli_args(checkpoint_dir)
    if positional:
        args.model = "/unused-option-model"
        args.model_tag = str(checkpoint_dir)
    launch = AscendCAMAdapter().configure(args)
    assert (launch.rank, launch.local_rank) == (1, 1)
    assert launch.model_path == str(checkpoint_dir)
    assert args.model == str(checkpoint_dir)
    assert args.data_parallel_rank == 1
    assert args.additional_config["enable_cpu_binding"] is False
    assert args.additional_config["afd"]["connector_extra_config"] == {
        "dynamicQuant": 1,
        "attn_ranks_per_dp": 4,
    }


@pytest.mark.parametrize(
    "ffn_ranks,rank,given,expected",
    [
        pytest.param(1, 0, None, None, id="one-rank"),
        pytest.param(1, 0, 0, None, id="one-rank-given"),
        pytest.param(2, 1, None, 1, id="two-ranks"),
        pytest.param(2, 1, 1, 1, id="two-ranks-given"),
    ],
)
def test_data_parallel_rank_is_set_only_for_several_ffn_ranks(
    checkpoint_dir, monkeypatch, ffn_ranks, rank, given, expected
):
    """vLLM reads an explicit DP rank as external DP load balancing and refuses
    that at DP 1, so one FFN rank leaves it unset, even a matching one given on
    the command line. Several FFN ranks keep the launcher's RANK."""
    monkeypatch.setenv("WORLD_SIZE", str(ffn_ranks))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    args = cam_cli_args(
        checkpoint_dir, data_parallel_size=ffn_ranks, data_parallel_rank=given
    )
    args.additional_config["afd"]["num_ffn_ranks"] = ffn_ranks

    launch = AscendCAMAdapter().configure(args)

    assert (launch.rank, launch.local_rank) == (rank, rank)
    assert args.data_parallel_rank == expected


@pytest.mark.parametrize(
    "change",
    [
        {"data_parallel_size": 1},
        {"data_parallel_rank": 0},
        {"distributed_executor_backend": "mp"},
        {"receiver_shutdown_timeout": 0},
    ],
)
def test_launcher_rejects_inconsistent_engine_arguments(
    checkpoint_dir, launcher, change
):
    with pytest.raises(ValueError):
        AscendCAMAdapter().configure(cam_cli_args(checkpoint_dir, **change))


@pytest.mark.parametrize(
    "field,value", [("port", 0), ("role", "attention"), ("num_ffn_ranks", 0)]
)
def test_cli_uses_existing_afd_validation(checkpoint_dir, launcher, field, value):
    args = cam_cli_args(checkpoint_dir)
    args.additional_config["afd"][field] = value
    with pytest.raises(ValueError):
        AscendCAMAdapter().configure(args)


@pytest.mark.parametrize(
    "change",
    [
        {"ffn_ranks": 0},
        {"rank": 4},
        {"local_rank": -1},
        {"shutdown_timeout": 0},
        {"shutdown_timeout": float("nan")},
        {"shutdown_timeout": float("inf")},
    ],
)
def test_invalid_host_launch_rejected(settings, change):
    with pytest.raises(ValueError):
        replace(settings, **change)


@pytest.mark.parametrize(
    "rank,entries,owned",
    [
        (0, [0, 1, -1, -1], {0, 1}),
        (1, [-1, -1, 0, 1], {2, 3}),
    ],
)
def test_native_expert_map_matches_cam(rank, entries, owned):
    assert (
        validate_native_expert_map(
            num_experts=4, ffn_ranks=2, ffn_rank=rank, expert_map=entries
        )
        == owned
    )


@pytest.mark.parametrize(
    "entries",
    [
        [0, 0, -1, -1],
        [-1, -1, 0, 1],
        [1, 0, -1, -1],
        [0, 1],
    ],
)
def test_native_expert_map_mismatch_rejected(entries):
    with pytest.raises(ValueError):
        validate_native_expert_map(
            num_experts=4, ffn_ranks=2, ffn_rank=0, expert_map=entries
        )


@pytest.mark.parametrize("ffn_ranks", [1, 2])
def test_implicit_native_map_only_when_all_experts_are_local(ffn_ranks):
    if ffn_ranks == 1:
        assert validate_native_expert_map(
            num_experts=4, ffn_ranks=1, ffn_rank=0, expert_map=None
        ) == frozenset(range(4))
    else:
        with pytest.raises(ValueError, match="explicit map"):
            validate_native_expert_map(
                num_experts=4, ffn_ranks=2, ffn_rank=0, expert_map=None
            )


@pytest.mark.parametrize(
    "eplb,elastic,redundant,dynamic",
    [
        (True, False, 0, False),
        (False, True, 0, False),
        (False, False, 1, False),
        (False, False, 0, True),
    ],
)
def test_static_cam_adapter_rejects_expert_relocation(
    eplb, elastic, redundant, dynamic
):
    with pytest.raises(ValueError, match="static expert placement"):
        validate_static_experts(
            enable_eplb=eplb,
            enable_elastic_ep=elastic,
            redundant_experts=redundant,
            dynamic_eplb=dynamic,
        )

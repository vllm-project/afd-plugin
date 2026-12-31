# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Global role ranks and contiguous, balanced P2P Attention/FFN subgroups.

Each Attention rank a belongs to FFN rank a * F // A. Divisible layouts keep
historical grouping; the same contract also covers uneven A >= F layouts.
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.config import AFDConfig
from afd_plugin.distributed.topology import build_rank_mapping, resolve_role_rank


def _vllm_config(
    *,
    dp_size: int = 1,
    dp_rank: int = 0,
    pcp_size: int = 1,
    tp_size: int = 1,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_rank=dp_rank,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=1,
            tensor_parallel_size=tp_size,
        ),
    )


def _afd_config(
    *,
    role: str = "attention",
    num_attention_ranks: int = 1,
    num_ffn_ranks: int = 1,
):
    return AFDConfig(
        role=role,
        num_attention_ranks=num_attention_ranks,
        num_ffn_ranks=num_ffn_ranks,
    )


def _install_parallel_state(
    monkeypatch,
    *,
    pcp_rank: int = 0,
    tp_rank: int = 0,
) -> None:
    vllm_module = ModuleType("vllm")
    vllm_module.__path__ = []
    distributed_module = ModuleType("vllm.distributed")
    distributed_module.__path__ = []
    parallel_state_module = ModuleType("vllm.distributed.parallel_state")
    vars(parallel_state_module).update(
        get_pcp_group=lambda: SimpleNamespace(rank_in_group=pcp_rank),
        get_tensor_model_parallel_rank=lambda: tp_rank,
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed_module)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        parallel_state_module,
    )


@pytest.mark.parametrize(
    ("role", "local_tp_rank", "world_rank"),
    [("pa", 0, 0), ("pa", 1, 1), ("da", 0, 2), ("da", 1, 3)],
)
def test_native_pd_attention_roles_have_distinct_world_ranks(
    monkeypatch, role, local_tp_rank, world_rank
):
    _install_parallel_state(monkeypatch, tp_rank=local_tp_rank)
    config = AFDConfig(
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        num_attention_ranks=4,
        num_ffn_ranks=4,
        connector_extra_config={"cam_v2_pd_role": role, "attn_ranks_per_dp": 2},
    )

    assert resolve_role_rank(_vllm_config(tp_size=2), config) == world_rank


def _pa_placement(model_type, dp_size, pcp_size, dp_rank=0):
    vllm = _vllm_config(dp_size=dp_size, dp_rank=dp_rank, pcp_size=pcp_size)
    vllm.engram_config = SimpleNamespace(
        cpu_offload=True, dp_shared_memory=True, embedding_across_dp=False
    )
    vllm.speculative_config = None
    vllm.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type=model_type),
        enforce_eager=True,
    )
    afd = AFDConfig(
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        num_attention_ranks=dp_size * pcp_size,
        num_ffn_ranks=4,
        connector_extra_config=dict(
            cam_v2_pd_role="pa",
            attention_topology="pa",
            attn_ranks_per_dp=pcp_size,
            dynamicQuant=0,
        ),
    )
    return vllm, afd


@pytest.mark.parametrize(
    ("dp", "pcp", "expected"), [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)]
)
def test_v41_pa_pcp_members_share_a_contiguous_dp(monkeypatch, dp, pcp, expected):
    _install_parallel_state(monkeypatch, pcp_rank=pcp)
    vllm, afd = _pa_placement("deepseek_v41_text", 2, 2, dp)
    assert resolve_role_rank(vllm, afd) == expected


@pytest.mark.parametrize("quant", [None, "0"])
def test_pa_pcp_uses_connector_quantization_defaults(monkeypatch, quant):
    _install_parallel_state(monkeypatch, pcp_rank=1)
    vllm, afd = _pa_placement("deepseek_v41_text", 2, 2, 1)
    if quant is None:
        afd.connector_extra_config.pop("dynamicQuant")
    else:
        afd.connector_extra_config["dynamicQuant"] = quant
    assert resolve_role_rank(vllm, afd) == 3


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
@pytest.mark.parametrize("dbo", [False, True])
def test_v41_pa_rejects_early_eos_layout(model_type, dbo):
    vllm, afd = _pa_placement(model_type, 4, 1)
    vllm.parallel_config.enable_dbo = dbo
    with pytest.raises(ValueError, match="DP4/PCP1"):
        resolve_role_rank(vllm, afd)


@pytest.mark.parametrize(
    "model_type,dp_size,shared",
    [("deepseek_v4", 4, False), ("deepseek_v41", 1, False), ("deepseek_v41", 2, True)],
)
def test_pa_keeps_other_pcp1_layouts(model_type, dp_size, shared):
    vllm, afd = _pa_placement(model_type, dp_size, 1, dp_size - 1)
    vllm.engram_config.dp_shared_memory = shared
    assert resolve_role_rank(vllm, afd) == dp_size - 1


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41"])
def test_native_ffn_requirement_is_specific_to_v41_pa(model_type):
    vllm, afd = _pa_placement(model_type, 2, 1)
    afd = replace(afd, ffn_compute_backend="mega_ffn")
    vllm.engram_config = None
    expectation = (
        nullcontext()
        if model_type == "deepseek_v4"
        else pytest.raises(ValueError, match="requires native FFN")
    )
    with expectation:
        assert resolve_role_rank(vllm, afd) == 0


@pytest.mark.parametrize(
    "role,dp_size,dp_rank,pcp_size,pcp_rank,tp_size,tp_rank,role_size,expected",
    [
        pytest.param("attention", 1, 0, 1, 0, 1, 0, 1, 0, id="single-worker"),
        pytest.param("attention", 2, 1, 1, 0, 1, 0, 2, 1, id="dp2"),
        pytest.param("attention", 1, 0, 1, 0, 2, 1, 4, 1, id="tp2"),
        pytest.param("attention", 1, 0, 2, 1, 1, 0, 2, 1, id="pcp2"),
        pytest.param("attention", 3, 2, 8, 0, 1, 0, 24, 16, id="global-dp-pcp-first"),
        pytest.param("attention", 3, 2, 8, 7, 1, 0, 24, 23, id="global-dp-pcp-last"),
        pytest.param("attention", 2, 1, 1, 0, 2, 1, 4, 3, id="dp2-tp2"),
        pytest.param("attention", 2, 1, 2, 1, 2, 1, 8, 7, id="dp2-pcp2-tp2"),
        pytest.param("ffn", 2, 1, 1, 0, 1, 0, 2, 1, id="ffn-role-size"),
    ],
)
def test_resolve_role_rank_linearizes_global_dp_and_local_pcp_tp(
    monkeypatch,
    role,
    dp_size,
    dp_rank,
    pcp_size,
    pcp_rank,
    tp_size,
    tp_rank,
    role_size,
    expected,
):
    _install_parallel_state(monkeypatch, pcp_rank=pcp_rank, tp_rank=tp_rank)
    config = _afd_config(
        role=role,
        num_attention_ranks=role_size if role == "attention" else 1,
        num_ffn_ranks=role_size if role == "ffn" else 1,
    )
    role_rank = resolve_role_rank(
        _vllm_config(
            dp_size=dp_size, dp_rank=dp_rank, pcp_size=pcp_size, tp_size=tp_size
        ),
        config,
    )
    assert role_rank == expected


@pytest.mark.parametrize(
    "role,offsets,tp_size,tp_rank,expected",
    [
        ("attention", {"dp_rank_offset": 0}, 1, 0, 1),
        ("attention", {"dp_rank_offset": 2}, 2, 1, 7),
        ("ffn", {"ep_rank_offset": 2}, 1, 0, 3),
        ("ffn", {"ep_rank_offset": 2}, 2, 1, 5),
    ],
)
def test_independent_service_maps_native_worker_to_role_rank(
    monkeypatch, role, offsets, tp_size, tp_rank, expected
):
    _install_parallel_state(monkeypatch, tp_rank=tp_rank)
    native = _vllm_config(dp_size=2, dp_rank=1, tp_size=tp_size)
    config = AFDConfig(role=role, num_attention_ranks=8, num_ffn_ranks=8, **offsets)
    assert resolve_role_rank(native, config) == expected
    assert native.parallel_config.data_parallel_rank == 1


def test_resolve_role_rank_rejects_derived_rank_outside_role_size(monkeypatch):
    _install_parallel_state(monkeypatch, tp_rank=0)
    with pytest.raises(ValueError, match="out of range"):
        resolve_role_rank(
            _vllm_config(dp_size=2, dp_rank=1, tp_size=2),
            _afd_config(num_attention_ranks=2),
        )


# Every A >= F pair with A, F in 1..8, divisible and not.
PARTITION_LAYOUTS = tuple((a, f) for a in range(1, 9) for f in range(1, a + 1))


def _mapping(role: str, role_rank: int, attention: int, ffn: int):
    return build_rank_mapping(
        _afd_config(role=role, num_attention_ranks=attention, num_ffn_ranks=ffn),
        role_rank,
    )


@pytest.mark.parametrize(("attention", "ffn"), PARTITION_LAYOUTS)
def test_every_attention_rank_belongs_to_exactly_one_subgroup(attention, ffn):
    subgroups = {
        ffn_rank: _mapping("ffn", ffn_rank, attention, ffn).subgroup_ranks
        for ffn_rank in range(ffn)
    }

    # The FFN rank leads its own subgroup, and the Attention members partition
    # the Attention world in world order.
    assert [ranks[0] for ranks in subgroups.values()] == list(range(ffn))
    peers = [rank for ranks in subgroups.values() for rank in ranks[1:]]
    assert peers == list(range(ffn, ffn + attention))

    # Block sizes differ by at most one, and none is empty.
    sizes = [len(ranks) - 1 for ranks in subgroups.values()]
    assert min(sizes) >= 1
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(("attention", "ffn"), PARTITION_LAYOUTS)
def test_both_roles_agree_on_the_subgroup_they_share(attention, ffn):
    for attention_rank in range(attention):
        mapping = _mapping("attention", attention_rank, attention, ffn)
        owner = _mapping("ffn", mapping.subgroup_index, attention, ffn)
        assert mapping.subgroup_ranks == owner.subgroup_ranks
        assert mapping.subgroup_ranks[mapping.rank_in_subgroup] == mapping.world_rank


@pytest.mark.parametrize(("attention", "ffn"), PARTITION_LAYOUTS)
def test_world_and_p2p_ranks_follow_the_role_layout(attention, ffn):
    min_size = min(attention, ffn)
    dp_destinations: list[int] = []
    for role, size in (("ffn", ffn), ("attention", attention)):
        for role_rank in range(size):
            mapping = _mapping(role, role_rank, attention, ffn)
            assert mapping.min_size == min_size
            if role == "ffn":
                assert mapping.world_rank == role_rank
                assert mapping.p2p_rank == role_rank
            else:
                assert mapping.world_rank == ffn + role_rank
                assert mapping.p2p_rank == role_rank + min_size
            dp_destinations.extend(mapping.dp_metadata_destinations)

    # Only Attention ranks send DP metadata, and each FFN rank receives it
    # from exactly one of them.
    assert sorted(dp_destinations) == list(range(ffn))


@pytest.mark.parametrize(
    ("attention", "ffn", "expected"),
    [
        (3, 2, [(0, 2, 3), (1, 4)]),
        (5, 2, [(0, 2, 3, 4), (1, 5, 6)]),
        (5, 3, [(0, 3, 4), (1, 5, 6), (2, 7)]),
        (6, 4, [(0, 4, 5), (1, 6), (2, 7, 8), (3, 9)]),
    ],
)
def test_partition_literal_examples(attention, ffn, expected):
    assert [
        _mapping("ffn", ffn_rank, attention, ffn).subgroup_ranks
        for ffn_rank in range(ffn)
    ] == expected


@pytest.mark.parametrize(
    ("attention", "ffn"), [(a, f) for a, f in PARTITION_LAYOUTS if a % f == 0]
)
def test_divisible_layouts_keep_the_historical_grouping(attention, ffn):
    ratio = attention // ffn
    for ffn_rank in range(ffn):
        mapping = _mapping("ffn", ffn_rank, attention, ffn)
        assert len(mapping.subgroup_ranks) - 1 == ratio
        assert mapping.subgroup_ranks == (
            ffn_rank,
            *(ffn + ffn_rank * ratio + offset for offset in range(ratio)),
        )

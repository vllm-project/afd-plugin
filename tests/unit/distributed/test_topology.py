# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Global role ranks."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.config import AFDConfig
from afd_plugin.distributed.topology import resolve_role_rank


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
            prefill_context_parallel_size=pcp_size,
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


def test_resolve_role_rank_rejects_derived_rank_outside_role_size(monkeypatch):
    _install_parallel_state(monkeypatch, tp_rank=0)
    with pytest.raises(ValueError, match="out of range"):
        resolve_role_rank(
            _vllm_config(dp_size=2, dp_rank=1, tp_size=2),
            _afd_config(num_attention_ranks=2),
        )

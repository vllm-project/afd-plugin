# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The NIXL EP transport builds its AFD-mode ``ElasticBuffer`` from the context."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.connectors.gpu.deepep_m2n.layout import (  # noqa: E402
    ATTENTION_ROLE,
    FFN_ROLE,
    RankPlacement,
    TransportLayout,
    plan_transport_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (  # noqa: E402
    LaneBuildContext,
    load_transport,
)

NIXL_EP_MODULE = "afd_plugin.connectors.gpu.deepep_m2n.nixl_ep"
STORE = object()
# Role world F0 F1 A0 A1 A2 A3; host letters are NVLink domains.
ROLE_WORLD = [(FFN_ROLE, 0), (FFN_ROLE, 1)] + [(ATTENTION_ROLE, r) for r in range(4)]


class FakeElasticBuffer:
    """Records the keywords; numbers ranks as NIXL does by default."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.rank_id = kwargs["group"].rank()

    def get_logical_domain_size(self) -> tuple[int, int]:
        return (1, len(ROLE_WORLD))


@pytest.fixture
def transport(monkeypatch):
    ep = SimpleNamespace(
        ElasticBuffer=FakeElasticBuffer, AFDRole=str, topk_idx_t=torch.int64
    )
    monkeypatch.setitem(sys.modules, "nixl.runtime", SimpleNamespace(ep=ep))
    # Import the transport against the stand-in, and unload it afterwards.
    monkeypatch.setitem(sys.modules, NIXL_EP_MODULE, None)
    monkeypatch.delitem(sys.modules, NIXL_EP_MODULE)
    return load_transport("nixl_ep")


def _context(layout: TransportLayout, rank: int) -> LaneBuildContext:
    """Rank ``rank`` of ``layout`` with two lanes and 8 experts on 2 FFN ranks."""
    return LaneBuildContext(
        group=SimpleNamespace(rank=lambda: rank, get_group_store=lambda: STORE),
        num_lanes=2,
        transport_layout=layout,
        network_plan=SimpleNamespace(),  # NIXL sets up its own network
        ffn_ranks=2,
        attention_ranks=4,
        num_experts=8,
        hidden_size=16,
        top_k=2,
        capacity_tokens_per_rank=64,
        expert_alignment=128,
        use_fp8_payload=False,
        num_sms=0,
        num_qps=0,
        cpu_timeout_s=10,
        gpu_timeout_s=10,
    )


@pytest.mark.parametrize(
    ("role", "role_rank", "hosts"),
    [
        (ATTENTION_ROLE, 2, "aaaaaa"),
        # Transport order F0 A0 A2 | F1 A1 A3 (2 domains of 2A1F): F1 is rank 3.
        (FFN_ROLE, 1, "ababab"),
    ],
)
def test_lanes_are_slots_of_one_buffer_on_the_group_store(
    transport, role, role_rank, hosts
):
    """One buffer, a slot per lane, on the group's store; FFN ranks numbered
    as NIXL does."""
    layout = plan_transport_layout(
        [
            RankPlacement(*placement, host)
            for placement, host in zip(ROLE_WORLD, hosts, strict=True)
        ],
        ffn_size=2,
    )

    lanes = transport.build_lanes(
        _context(layout, layout.transport_rank(role, role_rank))
    )

    assert len(lanes) == 2
    assert all(lane.buffer is lanes[0].buffer for lane in lanes)
    assert (lanes[0].role, lanes[0].role_rank) == (role, role_rank)
    kwargs = lanes[0].buffer.kwargs
    # NIXL uses the store only together with a bootstrap id.
    assert (kwargs["store"], bool(kwargs["bootstrap_id"])) == (STORE, True)
    assert kwargs["role"] == role
    assert kwargs["num_slots"] == 2
    assert kwargs["num_experts_per_rank"] == 4
    assert kwargs["num_group_scaleup_ranks"] == layout.domain_size

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""The profile flag must be read inside the custom op, not traced."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

NUM_EXPERTS = 8
TOKENS = 4
TOPK = 2
OP_NAME = "afd_balance_routing_ids_"


def _ids(offset: int) -> torch.Tensor:
    flat = torch.arange(offset, offset + TOKENS * TOPK, dtype=torch.int32)
    return (flat % NUM_EXPERTS).reshape(TOKENS, TOPK)


def _balanced() -> list[int]:
    return [i % NUM_EXPERTS for i in range(TOKENS * TOPK)]


def test_balances_in_profile_and_is_inert_otherwise(
    registered_routing_ids_op, monkeypatch
):
    balance_op, _op = registered_routing_ids_op
    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: True)
    profile_ids = _ids(3)
    _op(profile_ids, NUM_EXPERTS, False)
    assert profile_ids.flatten().tolist() == _balanced()

    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: False)
    live_ids = _ids(3)
    expected = live_ids.clone()
    _op(live_ids, NUM_EXPERTS, False)
    assert torch.equal(live_ids, expected)

    second = _ids(21)
    expected_second = second.clone()
    _op(second, NUM_EXPERTS, False)
    assert torch.equal(second, expected_second)


def test_explicit_force_balances_outside_profile(
    registered_routing_ids_op, monkeypatch
):
    balance_op, _op = registered_routing_ids_op
    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: False)
    forced = _ids(5)
    _op(forced, NUM_EXPERTS, True)
    assert forced.flatten().tolist() == _balanced()


def test_attention_force_eplb_uses_remote_experts_and_preserves_live_ids(
    registered_routing_ids_op, monkeypatch
):
    from vllm.forward_context import get_forward_context

    balance_op, op = registered_routing_ids_op
    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: False)
    connector = SimpleNamespace(ffn_size=2, role_rank=1)
    extra = get_forward_context().additional_kwargs
    extra["afd_metadata"] = SimpleNamespace(connector=connector)
    config = SimpleNamespace(enable_force_eplb=True, force_eplb_peak_to_mean=1.0)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_config",
        SimpleNamespace(get_ascend_config=lambda: config),
    )

    def routes(*, ep_size, ep_rank, num_logical_experts, top_k, **kwargs):
        # One complete expert cycle, with independent source offsets.
        ids = torch.arange(num_logical_experts)
        cycle = ids.view(ep_size, -1).T.flatten().roll(-ep_rank)
        return cycle.view(-1, top_k)

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.fused_moe.force_eplb",
        SimpleNamespace(_build_round_robin_topk=routes),
    )
    ids = _ids(3)
    op(ids, NUM_EXPERTS, False)
    assert ids.tolist() == [[4, 1], [5, 2], [6, 3], [7, 0]]
    connector.role_rank = 0
    op(ids, NUM_EXPERTS, False)
    assert ids.tolist() == [[0, 4], [1, 5], [2, 6], [3, 7]]
    config.enable_force_eplb = False
    live = _ids(3)
    op(live, NUM_EXPERTS, False)
    assert torch.equal(live, _ids(3))


def test_opcheck_contract(registered_routing_ids_op, monkeypatch):
    balance_op, _op = registered_routing_ids_op
    # Profile mode is the branch that actually mutates topk_ids, so the declared
    # mutation is exercised; a schema claiming no mutation must fail here.
    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: True)
    torch.library.opcheck(
        _op,
        (_ids(1), NUM_EXPERTS, False),
        test_utils=("test_schema", "test_faketensor"),
    )


class _ThroughOp(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, ids):
        self.op(ids, NUM_EXPERTS, False)
        return ids.clone()


def _compile_once(module):
    compiled = []

    def backend(gm, example_inputs):
        fn = torch._dynamo.backends.registry.lookup_backend("eager")(gm, example_inputs)
        compiled.append((fn, example_inputs))
        return fn

    torch.compile(module, backend=backend)(_ids(9))
    assert len(compiled) == 1
    return compiled[0]


def test_reuse_without_guards_keeps_live_routing(
    registered_routing_ids_op, monkeypatch
):
    balance_op, _op = registered_routing_ids_op
    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: True)
    module = _ThroughOp(_op)
    compiled_fn, example_inputs = _compile_once(module)

    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: False)
    live = _ids(11)
    expected = live.clone()
    compiled_fn(live, *example_inputs[1:])
    assert torch.equal(live, expected)


def _inductor_available() -> bool:
    try:
        import torch._inductor  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.skipif(
    not _inductor_available(), reason="inductor unavailable on this CPU host"
)
def test_inductor_backend_keeps_live_routing(registered_routing_ids_op, monkeypatch):
    balance_op, _op = registered_routing_ids_op
    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: True)
    module = torch.compile(_ThroughOp(_op), backend="inductor")
    module(_ids(9))

    monkeypatch.setattr(balance_op, "_afd_in_profile_run", lambda: False)
    live = _ids(13)
    expected = live.clone()
    module(live)
    assert torch.equal(live, expected)

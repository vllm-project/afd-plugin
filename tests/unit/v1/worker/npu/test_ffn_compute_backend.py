# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ownership and ordering when the pooled bank cannot coexist with the model."""

from collections import namedtuple
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("fail", [False, True])
def test_stage_bank_transfers_only_after_last_layer(monkeypatch, tmp_path, fail):
    torch = pytest.importorskip("torch")
    from afd_plugin.v1.worker.npu.ffn_compute_backend import _stage_persistent_bank

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    Bank = namedtuple("Bank", "group_keys hidden intermediate w13 s13 w2 s2")
    owners, bundles = {}, {}
    for layer in (7, 2):
        values = [
            torch.full((2, 3), 10 * layer + i, dtype=torch.uint8) for i in range(4)
        ]
        a, b, c, d = values
        bundles[layer] = SimpleNamespace(
            w13=a, w13_scale=b, w2=c, w2_scale=d, num_local_experts=2
        )
        routed = SimpleNamespace(
            w13_weight=a, w13_weight_scale=b, w2_weight=c, w2_weight_scale=d
        )
        owners[layer] = SimpleNamespace(experts=SimpleNamespace(routed_experts=routed))
    model = SimpleNamespace(get_mxfp_expert_layers=lambda: owners)

    def pack(args, matrices, rank_idx, scales):
        (layer,) = matrices
        assert owners[7].experts.routed_experts.w13_weight is bundles[7].w13
        if fail and layer == 2:
            raise ValueError("bad second layer")
        a, c = matrices[layer]
        b, d = scales[layer]
        keys = tuple((layer, rank_idx * 2 + i) for i in range(2))
        return Bank(keys, 128, 64, a, b, c, d)

    def stage():
        return _stage_persistent_bank(
            model, bundles, pack, None, 3, torch.device("cpu")
        )

    if fail:
        with pytest.raises(ValueError, match="bad second layer"):
            stage()
        assert all(
            owners[i].experts.routed_experts.w2_weight is bundles[i].w2 for i in (7, 2)
        )
        return
    result = stage()
    assert result.group_keys == ((7, 6), (7, 7), (2, 6), (2, 7))
    for i, t in enumerate(result[3:]):
        assert t[:, 0].tolist() == [70 + i, 70 + i, 20 + i, 20 + i]
    assert not bundles
    for owner in owners.values():
        assert all(t is None for t in vars(owner.experts.routed_experts).values())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.model_executor.models import qwen3_moe as adapter  # noqa: E402
from tests.unit.fakes.weights import OneShotWeights as _OneShotWeights  # noqa: E402


def test_load_weights_skips_the_experts(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM's loader gets every checkpoint weight except the experts, once.

    Why: Attention routes with the checkpoint's gate and builds no experts.
    """
    names = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "lm_head.weight",
    ]
    weights = _OneShotWeights(names)
    seen: list[str] = []
    native_result = {"native.loaded_params"}

    def fake_native_loader(self, filtered_weights):
        seen.extend(name for name, _tensor in filtered_weights)
        return native_result

    monkeypatch.setattr(
        adapter.native.Qwen3MoeForCausalLM, "load_weights", fake_native_loader
    )
    model = object.__new__(adapter.AFDQwen3MoeForCausalLM)

    result = model.load_weights(weights)

    assert result is native_result
    assert seen == [*names[:3], names[4]]
    assert weights.iterations == 1


def test_model_reports_config_driven_moe_layer_indices() -> None:
    model = object.__new__(adapter.AFDQwen3MoeModel)
    object.__setattr__(
        model,
        "config",
        SimpleNamespace(
            decoder_sparse_step=2,
            mlp_only_layers=[3],
            num_experts=8,
            num_hidden_layers=6,
        ),
    )

    assert model.get_experts_layer_indices() == (1, 5)

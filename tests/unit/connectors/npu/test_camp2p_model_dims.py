# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CAMP2P dimension resolution for text and multimodal model configs."""

from types import SimpleNamespace

import pytest

from afd_plugin.connectors.npu.camp2p import model_dims


def test_text_config_prefers_hf_text_config() -> None:
    text_config = SimpleNamespace(hidden_size=6144)
    model_config = SimpleNamespace(
        hf_text_config=text_config,
        hf_config=SimpleNamespace(hidden_size=1),
    )

    assert model_dims.text_config(model_config) is text_config


def test_text_config_falls_back_to_hf_config() -> None:
    hf_config = SimpleNamespace(hidden_size=4096)
    model_config = SimpleNamespace(hf_config=hf_config)

    assert model_dims.text_config(model_config) is hf_config


@pytest.mark.parametrize(
    ("config", "candidates", "expected"),
    [
        (
            SimpleNamespace(n_routed_experts=256),
            ("n_routed_experts", "num_local_experts"),
            256,
        ),
        (
            SimpleNamespace(num_local_experts=64),
            ("n_routed_experts", "num_local_experts"),
            64,
        ),
        (
            SimpleNamespace(num_experts_per_tok=8, top_k=8),
            ("num_experts_per_tok", "top_k"),
            8,
        ),
    ],
)
def test_required_int_resolves_native_field_names(config, candidates, expected) -> None:
    assert model_dims.required_int(config, *candidates) == expected


def test_required_int_reports_missing_candidates() -> None:
    with pytest.raises(ValueError, match="n_routed_experts, num_local_experts"):
        model_dims.required_int(
            SimpleNamespace(), "n_routed_experts", "num_local_experts"
        )

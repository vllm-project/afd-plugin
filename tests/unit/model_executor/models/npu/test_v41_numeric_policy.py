# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 numeric-policy boundaries, independent of device execution."""

from dataclasses import replace
from itertools import product

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.model_executor.models.npu.v41_numeric_policy import (  # noqa: E402
    FLASH_GATE_SHAPE,
    V41NumericPolicy,
    supports_stable_v41_routing,
    uses_stable_v41_routing,
)
from tests.unit.fakes.vllm_config import npu_v41_dbo_config  # noqa: E402


def _config(*, version="v2", topology="mixed", dynamic_quant=0):
    config = npu_v41_dbo_config()
    extra = config.additional_config["afd"]["connector_extra_config"]
    extra["cam_version"] = version
    if version == "v2":
        extra["cam_v2_pd_role"] = "pa"
    if topology is None:
        extra.pop("attention_topology", None)
    else:
        extra["attention_topology"] = topology
    extra["dynamicQuant"] = dynamic_quant
    return config


def _policy(**overrides):
    values = dict(
        config=_config(),
        gate_dtype=torch.bfloat16,
        gate_shape=FLASH_GATE_SHAPE,
        has_vision_bias=True,
        norm_topk_prob=True,
        hardware_supports_fused_router=True,
    )
    values.update(overrides)
    return V41NumericPolicy.from_gate(**values)


_SUPPORTS_MATRIX = list(
    product(
        ["v1", "v2"],
        [None, "pa", "da", "mixed"],
        ["pa", "da", None],
        [0, 1],
        [False, True],
        [False, True],
        [False, True],
    )
)


@pytest.mark.parametrize(
    "version,topology,pd_role,dynamic_quant,dbo,enforce_eager,async_dp",
    _SUPPORTS_MATRIX,
)
def test_supports_stable_routing_is_orthogonal_to_transport(
    version, topology, pd_role, dynamic_quant, dbo, enforce_eager, async_dp
):
    config = _config(
        version=version, topology=topology, dynamic_quant=dynamic_quant
    )
    extra = config.additional_config["afd"]["connector_extra_config"]
    if version == "v2":
        extra["cam_v2_pd_role"] = pd_role
    config.parallel_config.enable_dbo = dbo
    config.model_config.enforce_eager = enforce_eager
    config.additional_config["afd"]["async_dp"] = async_dp
    assert supports_stable_v41_routing(config, torch.bfloat16)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda c: None, id="baseline"),
        pytest.param(
            lambda c: c.parallel_config.__setattr__(
                "tensor_parallel_size", 2
            ),
            id="tp>1",
        ),
    ],
)
def test_supports_stable_routing_rejects_tp_and_spec(mutate):
    config = _config()
    assert supports_stable_v41_routing(config, torch.bfloat16)
    if mutate(config) is not None or config.parallel_config.tensor_parallel_size != 1:
        assert not supports_stable_v41_routing(config, torch.bfloat16)
        return
    config.parallel_config.tensor_parallel_size = 2
    assert not supports_stable_v41_routing(config, torch.bfloat16)


def test_supports_stable_routing_rejects_non_bf16_and_spec():
    config = _config()
    assert not supports_stable_v41_routing(config, torch.float16)
    assert not supports_stable_v41_routing(config, torch.float32)
    config.speculative_config = object()
    assert not supports_stable_v41_routing(config, torch.bfloat16)


_USES_MATRIX = list(
    product(
        ["v1", "v2"],
        [None, "pa", "da", "mixed"],
        [0, 1],
        [False, True],
        [False, True],
        [False, True],
    )
)


@pytest.mark.parametrize(
    "version,topology,dynamic_quant,dbo,enforce_eager,async_dp", _USES_MATRIX
)
def test_uses_stable_routing_covers_full_transport_matrix(
    version, topology, dynamic_quant, dbo, enforce_eager, async_dp
):
    config = _config(
        version=version, topology=topology, dynamic_quant=dynamic_quant
    )
    config.parallel_config.enable_dbo = dbo
    config.model_config.enforce_eager = enforce_eager
    config.additional_config["afd"]["async_dp"] = async_dp
    assert uses_stable_v41_routing(config, torch.bfloat16)


def test_uses_stable_routing_rejects_unverified_scope():
    config = _config()
    assert uses_stable_v41_routing(config, torch.bfloat16)

    config = _config()
    config.additional_config["afd"]["compute_gate_on_attention"] = False
    assert not uses_stable_v41_routing(config, torch.bfloat16)

    config = _config()
    config.parallel_config.tensor_parallel_size = 2
    assert not uses_stable_v41_routing(config, torch.bfloat16)

    config = _config()
    config.speculative_config = object()
    assert not uses_stable_v41_routing(config, torch.bfloat16)

    config = _config()
    assert not uses_stable_v41_routing(config, torch.float16)

    config = _config()
    config.model_config.architecture = "DeepseekV3ForCausalLM"
    assert not uses_stable_v41_routing(config, torch.bfloat16)

    # Transport knobs (cam_version/topology/dynamicQuant/async_dp/eager) are
    # decoupled from the routing policy and must not disable it.
    config = _config(version="v1", topology="pa", dynamic_quant=1)
    config.model_config.enforce_eager = True
    config.additional_config["afd"]["async_dp"] = False
    assert uses_stable_v41_routing(config, torch.bfloat16)


@pytest.mark.parametrize(
    "parent_rows,expected",
    [
        (8, False),
        (9, True),
        (127, True),
        (128, True),
        (129, True),
        (2048, True),
        (2049, False),
    ],
)
def test_parent_extent_selects_short_prefill_tiles_at_boundaries(parent_rows, expected):
    policy = _policy()
    rows = min(parent_rows, 128) if parent_rows else 0
    assert policy.tiles_short_prefill(rows, parent_rows) is expected


@pytest.mark.parametrize("rows", [0, 2049])
def test_tile_strategy_rejects_empty_or_large_children(rows):
    assert not _policy().tiles_short_prefill(rows, 2048)


def test_tiling_uses_the_parent_extent_for_a_short_tail():
    policy = _policy()
    assert policy.tiles_short_prefill(1, 129)
    assert not policy.tiles_short_prefill(1, 8)


@pytest.mark.parametrize(
    "overrides,expected_fused,expected_tiles",
    [
        ({"gate_dtype": torch.float16}, False, False),
        ({"gate_shape": (384, 4096)}, True, False),
        ({"has_vision_bias": False}, False, False),
        ({"norm_topk_prob": False}, False, False),
        ({"hardware_supports_fused_router": False}, False, False),
        ({"config": _config(topology="pa")}, True, True),
    ],
)
def test_fused_router_and_tiles_keep_independent_eligibility(
    overrides, expected_fused, expected_tiles
):
    policy = _policy(**overrides)
    assert policy.fused_router is expected_fused
    assert policy.fixed_prefill_tiles is expected_tiles


def test_pcp_keeps_fused_routing_but_disables_parent_tiling():
    config = _config()
    config.parallel_config.prefill_context_parallel_size = 2
    policy = _policy(config=config)
    assert policy.fused_router
    assert not policy.fixed_prefill_tiles
    assert not policy.tiles_short_prefill(128, 128)


def test_policy_is_immutable_and_reusable_across_gate_and_mhc():
    policy = _policy()
    assert policy.fixed_prefill_tiles
    with pytest.raises(AttributeError):
        policy.fixed_prefill_tiles = False
    assert (
        replace(policy, fixed_prefill_tiles=False).tiles_short_prefill(128, 128)
        is False
    )

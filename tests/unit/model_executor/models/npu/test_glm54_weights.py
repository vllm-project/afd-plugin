# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host manifest and checkpoint role policy for GLM-5.4 AFD."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from afd_plugin.model_executor.ffn.execution import FfnExecutionCall
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    FFN_ROLE,
)
from afd_plugin.model_executor.models.npu.glm54_weights import (
    build_glm54_execution_plan,
    dequantize_glm54_mxfp8_kv_b_proj,
    filter_glm54_role_weights,
    flatten_glm54_runtime_quant_config,
    glm54_checkpoint_weight_roles,
    glm54_kv_b_proj_weight_name,
    map_glm54_checkpoint_weight,
)
from tests.unit.fakes.glm54 import Glm54TestLayout


@pytest.mark.parametrize("scale_suffix", ["_scale", "_scale_inv"])
@pytest.mark.parametrize("scale_first", [False, True])
def test_kv_b_proj_weight_and_scale_pair_to_same_key(scale_suffix, scale_first):
    weight_name = "model.layers.4.self_attn.kv_b_proj.weight"
    scale_name = weight_name + scale_suffix
    names = (scale_name, weight_name) if scale_first else (weight_name, scale_name)
    pairs: dict[str, list[str]] = {}
    for name in names:
        key = glm54_kv_b_proj_weight_name(name)
        assert key is not None
        pairs.setdefault(key, []).append(name)

    assert pairs == {weight_name: list(names)}


def test_full_fixture_manifest_uses_logical_physical_and_canonical_identities():
    plan = build_glm54_execution_plan(
        Glm54TestLayout(start=26, loop_layers=28, cycles=2, physical_layers=78),
        first_k_dense_replace=3,
    )

    assert len(plan.calls) == 103
    assert plan.physical_banks == tuple(range(3, 78))
    assert plan.canonical_modules == (*range(3, 54), *range(82, 106))

    first = plan.call_for_invocation(0)
    assert (first.logical_slot, first.physical_bank) == (3, 3)
    assert (first.canonical_module_slot, first.native_moe_index) == (3, 0)
    assert first.wire_bank_slot == 0

    loop1 = plan.call_for_logical(26)
    assert (loop1.invocation_index, loop1.physical_bank) == (23, 26)
    assert (loop1.canonical_module_slot, loop1.native_moe_index) == (26, 23)
    assert loop1.wire_bank_slot == 23

    loop2 = plan.call_for_logical(54)
    assert (loop2.invocation_index, loop2.physical_bank) == (51, 26)
    assert (loop2.canonical_module_slot, loop2.native_moe_index) == (26, 23)

    coda = plan.call_for_logical(82)
    assert (coda.invocation_index, coda.physical_bank) == (79, 54)
    assert (coda.canonical_module_slot, coda.native_moe_index) == (82, 51)
    assert coda.wire_bank_slot == 51

    last = plan.call_for_invocation(102)
    assert (last.logical_slot, last.physical_bank) == (105, 77)
    assert (last.canonical_module_slot, last.native_moe_index) == (105, 74)
    assert last.wire_bank_slot == 74

    for logical_slot in (0, 1, 2):
        with pytest.raises(ValueError, match="not a remote MoE call"):
            plan.call_for_logical(logical_slot)


def test_manifest_is_derived_from_layout_not_fixture_numbers():
    plan = build_glm54_execution_plan(
        Glm54TestLayout(start=2, loop_layers=2, cycles=3, physical_layers=8),
        first_k_dense_replace=1,
    )

    assert len(plan.calls) == 11
    assert plan.physical_banks == (1, 2, 3, 4, 5, 6, 7)
    assert plan.canonical_modules == (1, 2, 3, 8, 9, 10, 11)
    coda = plan.call_for_logical(8)
    assert (coda.invocation_index, coda.physical_bank) == (7, 4)
    assert coda.canonical_module_slot == 8
    assert plan.call_for_logical(4).physical_bank == 2
    assert plan.call_for_logical(6).canonical_module_slot == 2

    payload = plan.as_dict()
    assert len(payload["calls"]) == 11
    assert payload["physical_banks"] == [1, 2, 3, 4, 5, 6, 7]


def test_manifest_rejects_dense_layers_inside_loop_region():
    layout = Glm54TestLayout(start=2, loop_layers=2, cycles=2, physical_layers=6)
    with pytest.raises(ValueError, match="dense prefix must precede"):
        build_glm54_execution_plan(layout, first_k_dense_replace=3)


def test_manifest_requires_at_least_two_loop_cycles():
    layout = Glm54TestLayout(start=2, loop_layers=2, cycles=1, physical_layers=6)
    with pytest.raises(ValueError, match="at least 2 loop cycles"):
        build_glm54_execution_plan(layout, first_k_dense_replace=1)


@pytest.mark.parametrize(
    ("name", "sync_roles", "async_roles"),
    [
        (
            "model.language_model.layers.26.self_attn.q_b_proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.26.self_attn.indexer.weights_proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.26.mlp.gate.weight",
            FFN_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.26.mlp.gate.e_score_correction_bias",
            FFN_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.26.mlp.shared_experts.gate_up_proj.weight",
            FFN_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.26.mlp.experts.0.w13_weight",
            FFN_ROLE,
            FFN_ROLE,
        ),
        (
            "model.layers.0.mlp.gate_up_proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.0.mlp.gate_up_proj.weight_scale_inv",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        ("model.embed_tokens.weight", ATTENTION_ROLE, ATTENTION_ROLE),
        ("lm_head.weight", ATTENTION_ROLE, ATTENTION_ROLE),
        ("model.norm.weight", ATTENTION_ROLE, ATTENTION_ROLE),
        ("loop_region_gate_1_weight", ATTENTION_ROLE, ATTENTION_ROLE),
        (
            "model.damp_gates.0.proj.weight",
            ATTENTION_ROLE,
            ATTENTION_ROLE,
        ),
        ("model.rot.weight", ATTENTION_ROLE, ATTENTION_ROLE),
    ],
)
def test_checkpoint_roles_encode_sync_and_async_placement(
    name, sync_roles, async_roles
):
    assert glm54_checkpoint_weight_roles(name, routes_on_attention=False) == sync_roles
    assert glm54_checkpoint_weight_roles(name, routes_on_attention=True) == async_roles


@pytest.mark.parametrize(
    "name",
    [
        "model.visual.blocks.0.attn.qkv.weight",
        "visual.blocks.0.attn.qkv.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "model.mtp.layers.0.self_attn.q_proj.weight",
    ],
)
def test_vision_and_mtp_paths_are_explicitly_unowned(name):
    assert glm54_checkpoint_weight_roles(name, routes_on_attention=True) == frozenset()


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.3.unknown_op.weight",
        "model.unknown.weight",
        "model.layers.3.mlp",
        "model.layers.3.mlp.unknown_op.weight",
        "model.layers.3.mlp.router.weight",
    ],
)
def test_unknown_checkpoint_paths_are_rejected(name):
    with pytest.raises(ValueError, match="GLM-5.4"):
        glm54_checkpoint_weight_roles(name, routes_on_attention=False)


def test_map_checkpoint_weight_normalizes_language_prefix_and_indexer_name():
    name, tensor = map_glm54_checkpoint_weight(
        "model.language_model.layers.3.self_attn.indexers_proj.weight",
        "value",
        None,
    )

    assert name == "model.layers.3.self_attn.indexer.weights_proj.weight"
    assert tensor == "value"


def test_map_checkpoint_weight_normalizes_both_language_prefixes():
    for prefix in ("model.language_model.", "language_model.model."):
        name, tensor = map_glm54_checkpoint_weight(
            f"{prefix}layers.54.mlp.gate.weight",
            "value",
            None,
        )

        assert name == "model.layers.54.mlp.gate.weight"
        assert tensor == "value"


def test_map_checkpoint_weight_renames_mxfp8_scale_and_views_e8m0():
    torch = pytest.importorskip("torch")

    scale = torch.empty(2, 2, dtype=torch.float8_e8m0fnu)
    name, tensor = map_glm54_checkpoint_weight(
        "model.layers.3.self_attn.q_proj.weight_scale_inv",
        scale,
        SimpleNamespace(get_name=lambda: "mxfp8"),
    )

    assert name == "model.layers.3.self_attn.q_proj.weight_scale"
    assert tensor.dtype == torch.uint8


def test_map_checkpoint_weight_keeps_non_mxfp8_scale_inv_name():
    name, tensor = map_glm54_checkpoint_weight(
        "model.layers.3.mlp.experts.0.w13_weight_scale_inv",
        "value",
        None,
    )

    assert name == "model.layers.3.mlp.experts.0.w13_weight_scale_inv"
    assert tensor == "value"


def test_both_language_prefixes_reach_native_canonical_layer_remap():
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.models.glm54.layout import (
        Glm54Layout,
        remap_glm54_weight_name,
    )

    layout = Glm54Layout(26, 28, 2, 78)
    for prefix in ("model.language_model.", "language_model.model."):
        name, _ = map_glm54_checkpoint_weight(
            f"{prefix}layers.54.mlp.gate.weight",
            "value",
            None,
        )

        assert name == "model.layers.54.mlp.gate.weight"
        assert (
            remap_glm54_weight_name(name, layout) == "model.layers.82.mlp.gate.weight"
        )


def test_flatten_runtime_quant_config_projects_exclusions_to_flat_model_names():
    quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=[
            "language_model.model.layers.0.self_attn.kv_b_proj",
            "language_model.model.layers.104.mlp.experts.0.w2_weight",
            "language_model.lm_head.weight",
        ],
        ignored_layers=("language_model.model.layers.54.mlp.gate.weight",),
        quant_description={
            "language_model.model.layers.54.mlp.gate.weight": "W8A8",
            "optional": {"format": "mx"},
        },
    )

    flattened = flatten_glm54_runtime_quant_config(quant_config)

    assert flattened is not quant_config
    assert flattened.exclude_modules == [
        "model.layers.0.self_attn.kv_b_proj",
        "model.layers.104.mlp.experts.0.w2_weight",
        "lm_head.weight",
    ]
    assert flattened.ignored_layers == ("model.layers.54.mlp.gate.weight",)
    assert flattened.quant_description == {
        "model.layers.54.mlp.gate.weight": "W8A8",
        "optional": {"format": "mx"},
    }
    assert quant_config.exclude_modules == [
        "language_model.model.layers.0.self_attn.kv_b_proj",
        "language_model.model.layers.104.mlp.experts.0.w2_weight",
        "language_model.lm_head.weight",
    ]
    assert quant_config.ignored_layers == (
        "language_model.model.layers.54.mlp.gate.weight",
    )


def test_dequantize_mxfp8_kv_b_proj_expands_ue8m0_block_scales():
    torch = pytest.importorskip("torch")
    weight = torch.ones(2, 64, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[127, 128], [127, 127]], dtype=torch.uint8)

    result = dequantize_glm54_mxfp8_kv_b_proj(weight, scale)

    expected = torch.ones(2, 64, dtype=torch.bfloat16)
    expected[0, 32:] = 2
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_flattened_quant_exclusions_match_modelopt_matcher():
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMxFp8Config,
    )

    quant_config = SimpleNamespace(
        exclude_modules=[
            "language_model.model.layers.0.self_attn.kv_b_proj",
            "language_model.model.layers.3.mlp.shared_experts.gate_proj",
            "language_model.model.layers.3.mlp.shared_experts.up_proj",
            "language_model.model.layers.54.mlp.experts",
            "language_model.model.layers.104.self_attn.q_b_proj",
            "language_model.lm_head",
        ],
    )
    flattened = flatten_glm54_runtime_quant_config(quant_config)
    config = ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=flattened.exclude_modules,
    )
    fused_shared = "model.layers.3.mlp.shared_experts.gate_up_proj"
    config.packed_modules_mapping = {}

    assert not config.is_layer_excluded(fused_shared)
    config.packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    assert config.is_layer_excluded(fused_shared)
    assert config.is_layer_excluded("model.layers.0.self_attn.kv_b_proj")
    assert config.is_layer_excluded("model.layers.54.mlp.experts")
    assert config.is_layer_excluded("model.layers.104.self_attn.q_b_proj")
    assert config.is_layer_excluded("lm_head")
    assert not config.is_layer_excluded("model.layers.0.self_attn.q_b_proj")


def test_filter_yields_only_selected_role_weights():
    weights = [
        ("model.layers.0.self_attn.q_proj.weight", "attn"),
        ("model.layers.0.mlp.experts.0.w13_weight", "routed"),
        ("model.layers.0.mlp.gate.weight", "gate"),
        ("model.visual.blocks.0.weight", "vision"),
    ]
    sync_ffn = [
        name
        for name, _ in filter_glm54_role_weights(
            weights,
            role="ffn",
            routes_on_attention=False,
        )
    ]
    async_attention = [
        name
        for name, _ in filter_glm54_role_weights(
            weights,
            role="attention",
            routes_on_attention=True,
        )
    ]

    assert sync_ffn == [
        "model.layers.0.mlp.experts.0.w13_weight",
        "model.layers.0.mlp.gate.weight",
    ]
    assert async_attention == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate.weight",
    ]


def test_ffn_runner_plan_uses_logical_calls_and_canonical_owner_indices():
    plan = build_glm54_execution_plan(
        Glm54TestLayout(start=26, loop_layers=28, cycles=2, physical_layers=78),
        first_k_dense_replace=3,
    )

    calls = plan.ffn_execution_calls()
    by_logical = {call.logical_layer_idx: call for call in calls}
    assert len(calls) == 103
    assert calls[0] == FfnExecutionCall(3, 3)
    assert by_logical[54] == FfnExecutionCall(54, 26)
    assert by_logical[82] == FfnExecutionCall(82, 82)


def test_ffn_modules_deduplicate_physical_banks_with_canonical_prefixes():
    plan = build_glm54_execution_plan(
        Glm54TestLayout(start=26, loop_layers=28, cycles=2, physical_layers=78),
        first_k_dense_replace=3,
    )

    modules = plan.ffn_modules
    assert len(modules) == 75
    assert [module.canonical_module_slot for module in modules] == list(
        plan.canonical_modules
    )
    assert [module.physical_bank for module in modules] == list(plan.physical_banks)
    coda = next(module for module in modules if module.canonical_module_slot == 82)
    assert coda.physical_bank == 54
    assert coda.native_moe_index == 51
    assert coda.module_prefix == "model.layers.82.mlp"
    assert all(
        module.module_prefix == f"model.layers.{module.canonical_module_slot}.mlp"
        for module in modules
    )

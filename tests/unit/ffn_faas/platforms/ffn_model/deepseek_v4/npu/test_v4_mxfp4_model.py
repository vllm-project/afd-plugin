# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""MXFP4-E8M0 routed checkpoint metadata, dispatch and empty-view contracts."""

from __future__ import annotations

import json
from math import prod
from types import SimpleNamespace

import pytest

from afd_plugin.config import parse_afd_config
from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_mxfp4 import (
    MXFP4CheckpointDescription,
    V4MXFP4ModelAdapter,
)
from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_model import (
    V4ModelAdapter,
)
from afd_plugin.ffn_faas.platforms.npu import get_model


def _owner_config() -> SimpleNamespace:
    """The routed-owner constructor's config surface, without native state."""
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            enable_elastic_ep=False,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
    )


def _afd_config(backend: str):
    return parse_afd_config(
        {
            "afd": {
                "role": "ffn",
                "connector": "CAMAsyncAFDConnector",
                "async_dp": True,
                "compute_gate_on_attention": True,
                "num_attention_ranks": 1,
                "num_ffn_ranks": 1,
                "ffn_compute_backend": backend,
                "connector_extra_config": {"dynamicQuant": 1, "attn_ranks_per_dp": 1},
            }
        },
        expected_role="ffn",
    )


def test_mxfp4_routed_metadata_without_parameter_allocation(mxfp4_checkpoint_dir):
    checkpoint = MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)
    assert checkpoint.layer_indices == (0, 1)
    assert len(checkpoint.routed_weight_map) == 2 * 4 * 3 * 2
    model = get_model(mxfp4_checkpoint_dir, ffn_ranks=1, ffn_rank=0)
    assert model.get_experts_layer_indices() == (0, 1)
    assert model.parameter_bytes > 0
    with pytest.raises(RuntimeError, match="not been loaded"):
        _ = model.native_view


@pytest.mark.parametrize(
    "name,value",
    [
        ("hidden_act", "gelu"),
        ("swiglu_limit", -1),
        ("hidden_size", 0),
        ("num_experts_per_tok", 5),
        ("num_hash_layers", 3),
        ("expert_dtype", "int8"),
        ("architectures", ["DeepseekV3ForCausalLM"]),
    ],
)
def test_incompatible_mxfp4_metadata_rejected(mxfp4_checkpoint_dir, name, value):
    config_path = mxfp4_checkpoint_dir / "config.json"
    config = json.loads(config_path.read_text())
    config[name] = value
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)


@pytest.mark.parametrize(
    "key,value",
    [
        ("quant_method", "awq"),
        ("fmt", "e5m2"),
        ("scale_fmt", "fp32"),
        ("weight_block_size", [32, 32]),
    ],
)
def test_incompatible_mxfp4_quantization_rejected(mxfp4_checkpoint_dir, key, value):
    config_path = mxfp4_checkpoint_dir / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization_config"][key] = value
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)


def test_missing_mxfp4_scale_rejected_before_loading(mxfp4_checkpoint_dir):
    index_path = mxfp4_checkpoint_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    del index["weight_map"]["layers.1.ffn.experts.3.w3.scale"]
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="missing"):
        MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)


def test_modelslim_checkpoint_is_not_mxfp4(checkpoint_dir):
    # The ModelSlim export owns no safetensors index; format dispatch must
    # keep it on the W4A8 description instead of failing inside this one.
    with pytest.raises(ValueError, match="model.safetensors.index.json"):
        MXFP4CheckpointDescription.read(checkpoint_dir)


def test_mxfp4_adapter_selects_only_local_checkpoint_sources(
    mxfp4_checkpoint_dir,
):
    adapter = V4MXFP4ModelAdapter(
        MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)
    )
    sources = adapter.local_sources(1, frozenset({2, 3}))
    assert len(sources) == 2 * 3 * 2
    assert ("layers.1.ffn.experts.2.w1.weight", "weights.safetensors") in sources
    assert ("layers.1.ffn.experts.3.w3.scale", "weights.safetensors") in sources
    assert all(name.startswith("layers.1.ffn.experts.") for name, _ in sources)
    assert not any("experts.0." in name or "experts.1." in name for name, _ in sources)


@pytest.mark.parametrize("dimension", ["hidden_size", "moe_intermediate_size"])
def test_mxfp4_dimensions_must_fit_paired_scale_layout(mxfp4_checkpoint_dir, dimension):
    config_path = mxfp4_checkpoint_dir / "config.json"
    config = json.loads(config_path.read_text())
    config[dimension] = 96  # Whole K/32 groups, but not whole K/64 pairs.
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="divisible by 64"):
        MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)


def test_mxfp4_estimated_parameter_bytes_counts_packed_matrices_and_scales(
    mxfp4_checkpoint_dir,
):
    config_path = mxfp4_checkpoint_dir / "config.json"
    config = json.loads(config_path.read_text())
    config.update(hidden_size=4096, moe_intermediate_size=2048)
    config_path.write_text(json.dumps(config))
    checkpoint = MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)
    adapter = V4MXFP4ModelAdapter(checkpoint)
    # Per-expert physical scale shapes [K/64, N, 2] contain one byte per entry.
    w13_scale_bytes = prod((64, 4096, 2))
    w2_scale_bytes = prod((32, 4096, 2))
    assert (w13_scale_bytes, w2_scale_bytes) == (524_288, 262_144)
    # Packed shapes are W13 [4096, 2048] and W2 [4096, 1024].
    packed_bytes = prod((4096, 2048)) + prod((4096, 1024))
    estimate = adapter.estimated_parameter_bytes(local_experts=2)
    copies = len(checkpoint.layer_indices) * 2
    assert estimate - copies * packed_bytes == copies * (
        w13_scale_bytes + w2_scale_bytes
    )
    assert estimate == 53_477_376


def test_model_selection_dispatches_the_qualified_checkpoint_format(
    mxfp4_checkpoint_dir, checkpoint_dir, tmp_path
):
    assert isinstance(
        get_model(mxfp4_checkpoint_dir, ffn_ranks=1, ffn_rank=0).adapter,
        V4MXFP4ModelAdapter,
    )
    assert isinstance(
        get_model(checkpoint_dir, ffn_ranks=2, ffn_rank=0).adapter,
        V4ModelAdapter,
    )
    with pytest.raises(ValueError, match="unsupported V4 FFN checkpoint"):
        get_model(tmp_path / "empty", ffn_ranks=1, ffn_rank=0)


def test_loaded_mxfp4_model_reports_no_native_dynamic_quant_views(
    mxfp4_checkpoint_dir,
):
    model = get_model(mxfp4_checkpoint_dir, ffn_ranks=1, ffn_rank=0)
    # Simulate the post-loading state _load_native establishes for a format
    # whose owner exports no native executor views.
    model._loaded = True
    model._views = ()
    assert model.native_view == ()
    views, reason = model.get_quantized_expert_weights()
    assert views == []
    assert reason == V4MXFP4ModelAdapter.quantized_view_note
    assert "mega_ffn" in reason


def test_loaded_modelslim_model_keeps_its_native_views(checkpoint_dir):
    model = get_model(checkpoint_dir, ffn_ranks=1, ffn_rank=0)
    model._loaded = True
    model._views = (object(),)
    views, reason = model.get_quantized_expert_weights()
    assert len(views) == 1
    assert reason == ""


def test_mxfp4_owner_exports_no_native_views(mxfp4_checkpoint_dir):
    weights = pytest.importorskip(
        "afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu."
        "v4_mxfp4_weights",
        reason="native Ascend V4 loader unavailable on this host",
    )
    checkpoint = MXFP4CheckpointDescription.read(mxfp4_checkpoint_dir)
    owner = weights.V4MXFP4RoutedWeightOwner(checkpoint, _owner_config())
    assert owner.weight_views() == ()


def test_standalone_device_type_gates_only_the_native_backend():
    environment = pytest.importorskip(
        "afd_plugin.ffn_faas.platforms.npu.environment",
    )
    from vllm_ascend.utils import AscendDeviceType

    environment.validate_standalone_device_type(
        _afd_config("native"), AscendDeviceType.A3
    )
    environment.validate_standalone_device_type(
        _afd_config("mega_ffn"), AscendDeviceType.A5
    )
    environment.validate_standalone_device_type(
        _afd_config("mega_ffn"), AscendDeviceType.A3
    )
    with pytest.raises(ValueError, match="910C/A3"):
        environment.validate_standalone_device_type(
            _afd_config("native"), AscendDeviceType.A5
        )

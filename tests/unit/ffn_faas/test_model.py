# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU model-resource boundary; native loading is qualified on the NPU."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.ffn_faas.platforms.npu.model import CAMRoutedModel  # noqa: E402
from tests.unit.fakes.ffn_faas import MetadataModelAdapter  # noqa: E402


def test_resource_uses_adapter_routed_layers_and_loading_estimate(tmp_path):
    model = CAMRoutedModel(MetadataModelAdapter(tmp_path), ffn_ranks=2, ffn_rank=1)
    assert model.root == tmp_path
    assert model.get_experts_layer_indices() == (2, 7)
    assert model.parameter_bytes == 2048
    with pytest.raises(RuntimeError, match="not been loaded"):
        model.get_quantized_expert_weights()
    with pytest.raises(RuntimeError, match="not finished loading"):
        _ = model.native_owner
    model.close()
    with pytest.raises(RuntimeError, match="not been loaded"):
        _ = model.native_view


@pytest.mark.parametrize("world,rank", [(0, 0), (3, 0), (2, 2), (2, -1)])
def test_resource_rejects_incompatible_f_topology_before_native_loading(
    tmp_path, world, rank
):
    with pytest.raises(ValueError):
        CAMRoutedModel(MetadataModelAdapter(tmp_path), ffn_ranks=world, ffn_rank=rank)


def test_offload_loader_moves_owner_parameters(tmp_path):
    """The PD startup offloads through the native owner, not torch recursion."""
    model = CAMRoutedModel(MetadataModelAdapter(tmp_path), ffn_ranks=2, ffn_rank=1)
    with pytest.raises(RuntimeError, match="native routed parameters"):
        model.offload_loader_to_cpu(lambda tensor: tensor)
    parameters = [
        SimpleNamespace(data=torch.tensor([0.0, 0.0])),
        SimpleNamespace(data=torch.tensor([1.0, 1.0])),
    ]
    model._loaded = True
    model._owner = SimpleNamespace(parameters=lambda: iter(parameters))
    model.offload_loader_to_cpu(lambda tensor: tensor + 1)
    assert parameters[0].data.tolist() == [1.0, 1.0]
    assert parameters[1].data.tolist() == [2.0, 2.0]


@dataclass(frozen=True)
class _BundleAdapter:
    """Adapter facts for bundle export, without any native loading."""

    layer_indices: tuple[int, ...]
    routed_scaling_factor: float
    num_experts: int = 4

    def estimated_parameter_bytes(self, local_experts: int) -> int:
        return 1024 * local_experts


def _bf16_routed(
    num_experts: int = 2, hidden: int = 8, intermediate: int = 16
) -> SimpleNamespace:
    # Bundle contract shapes: w13=[E, H, 2I], w2=[E, I, H].
    return SimpleNamespace(
        w13_weight=torch.zeros(
            num_experts, hidden, 2 * intermediate, dtype=torch.bfloat16
        ),
        w2_weight=torch.zeros(num_experts, intermediate, hidden, dtype=torch.bfloat16),
        activation=SimpleNamespace(value="silu"),
        dynamic_eplb=False,
    )


def _moe_config() -> SimpleNamespace:
    return SimpleNamespace(
        swiglu_limit=10.0,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )


def _loaded_bundle_model(routed, owner_adapter: _BundleAdapter) -> CAMRoutedModel:
    """A model whose owner already holds ``routed``, as after load()."""
    model = CAMRoutedModel(owner_adapter, ffn_ranks=2, ffn_rank=1)
    model._owner = SimpleNamespace(routed_experts=lambda layer_index: routed)
    model._loaded = True
    return model


def test_bundle_export_reads_nested_native_experts():
    """Loaded BF16 routed experts export through the producer contract.

    The producer reads ``moe.experts.routed_experts`` and
    ``moe.experts.moe_config``, so the FaaS adapter must wrap its native
    owner in exactly that nesting; a flat namespace cannot be exported.
    """
    routed = _bf16_routed()
    routed.moe_config = _moe_config()
    model = _loaded_bundle_model(
        routed, _BundleAdapter(layer_indices=(2, 7), routed_scaling_factor=1.5)
    )
    bundles = model.get_expert_weight_bundles()
    assert tuple(sorted(bundles)) == (2, 7)
    for layer, bundle in bundles.items():
        assert bundle.layer_idx == layer
        assert bundle.quant_format == "BF16"
        # Golden evidence keeps the original loaded tensor references.
        assert bundle.w13 is routed.w13_weight
        assert bundle.w2 is routed.w2_weight
        assert bundle.w13_scale is None and bundle.w2_scale is None
        assert bundle.geometry() == (2, 8, 16)
        assert bundle.activation == "silu"
        assert bundle.swiglu_limit == 10.0
        assert bundle.swiglu_alpha is None and bundle.swiglu_beta is None
        assert bundle.routed_scaling_factor == 1.5
        assert bundle.shared_experts is False
        assert bundle.dynamic_eplb is False


def test_bundle_export_rejects_w4a8_with_producer_format_error():
    """ModelSlim V4 W4A8 experts fail fast in the shared producer.

    Fixing the export interface does not make FaaS W4A8 MegaFFN-capable:
    the dynamic-quant layout is explicitly unsupported, with the producer's
    format error instead of a silent reinterpretation.
    """
    routed = SimpleNamespace(
        w13_weight=torch.zeros(2, 8, 32, dtype=torch.int32),
        w2_weight=torch.zeros(2, 16, 8, dtype=torch.int32),
        w13_weight_scale=torch.zeros(2, 8, 32, dtype=torch.int64),
        w2_weight_scale=torch.zeros(2, 16, 8, dtype=torch.int64),
        # Native RoutedExperts always carries moe_config (vLLM routed_experts).
        moe_config=_moe_config(),
    )
    model = _loaded_bundle_model(
        routed, _BundleAdapter(layer_indices=(2,), routed_scaling_factor=2.5)
    )
    with pytest.raises(ValueError, match="unsupported routed-expert format.*W4A8"):
        model.get_expert_weight_bundles()


def test_loaded_routed_weights_can_be_irrevocably_retired():
    routed = _bf16_routed()
    routed.moe_config = _moe_config()
    model = _loaded_bundle_model(
        routed, _BundleAdapter(layer_indices=(2,), routed_scaling_factor=1.5)
    )

    model.release_expert_weight_layers((2,))

    assert routed.w13_weight is None
    assert routed.w2_weight is None
    with pytest.raises(RuntimeError, match="already retired"):
        model.release_expert_weight_layers((2,))

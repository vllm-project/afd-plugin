# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Loaded expert tensors and shared quantized layout contracts; no native ops."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch

INT4_PER_INT32 = 8


@dataclass(frozen=True)
class QuantizedExpertWeights:
    layer_idx: int
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    w13_bias: torch.Tensor | None
    w2_bias: torch.Tensor | None
    per_channel: bool
    swiglu_limit: float
    routed_scaling_factor: float
    # Async CAM quantizes to INT8; the existing W4A8 MLP returns BF16.
    output_dtype: torch.dtype = torch.bfloat16
    quantization: Literal["W4A8", "W8A8"] = "W4A8"

    def signature(self) -> tuple:
        return (
            tuple(
                (tuple(t.shape), t.dtype, t.stride(), t.device)
                if t is not None
                else None
                for t in (
                    self.w13,
                    self.w2,
                    self.w13_scale,
                    self.w2_scale,
                    self.w13_bias,
                    self.w2_bias,
                )
            ),
            self.per_channel,
            self.swiglu_limit,
            self.routed_scaling_factor,
            self.output_dtype,
            self.quantization,
        )


def validate_expert_weights(
    layers: list[QuantizedExpertWeights],
) -> list[QuantizedExpertWeights]:
    layers = sorted(layers, key=lambda layer: layer.layer_idx)
    if not layers:
        raise ValueError("layered GMM requires at least one quantized MoE layer")
    layer_ids = tuple(layer.layer_idx for layer in layers)
    if layer_ids[0] < 0 or len(set(layer_ids)) != len(layers):
        raise ValueError("layered GMM requires unique nonnegative model layer IDs")
    if any(layer.signature() != layers[0].signature() for layer in layers):
        raise ValueError("layered GMM requires homogeneous quantized layers")
    for layer in layers:
        _validate_layer(layer)
    return layers


def expert_geometry(layer: QuantizedExpertWeights) -> tuple[int, int, int]:
    """Return (experts, hidden, intermediate) from the loaded weight layout.

    INT4 weights pack eight nibbles per INT32, so the stored last dimension
    is a quarter of the gate/up width; INT8 stores that width directly.
    Callers that need only the logical geometry must not re-derive it.
    """
    experts, hidden, last = layer.w13.shape
    if layer.quantization == "W8A8":
        if last % 2:
            raise ValueError("layered GMM requires an even W13 gate/up width")
        return experts, hidden, last // 2
    return experts, hidden, last * INT4_PER_INT32 // 2


def expert_weight_signature(layers: list[QuantizedExpertWeights], capacity: int) -> str:
    """Serialize admitted weights, including Layered's W8A8 zero-bias layout."""
    layers = sorted(layers, key=lambda layer: layer.layer_idx)
    first = layers[0]
    tensors = [
        first.w13,
        first.w2,
        first.w13_scale,
        first.w2_scale,
        first.w13_bias,
        first.w2_bias,
    ]
    if first.quantization == "W8A8":
        # Meta describes zeros_like's layout without allocating a device buffer.
        tensors[-1] = torch.empty_like(first.w2_scale, dtype=torch.int32, device="meta")
    return json.dumps(
        {
            "capacity": capacity,
            "layers": tuple(layer.layer_idx for layer in layers),
            "weights": [
                (tuple(t.shape), str(t.dtype), t.stride()) if t is not None else None
                for t in tensors
            ],
            "per_channel": first.per_channel,
            "quantization": first.quantization,
            "limit": first.swiglu_limit,
            "routed_scaling": first.routed_scaling_factor,
            "output_dtype": str(first.output_dtype),
        },
        sort_keys=True,
    )


def _validate_layer(layer: QuantizedExpertWeights) -> None:
    prefix = f"layered GMM layer {layer.layer_idx}: "
    if layer.quantization == "W8A8":
        _validate_w8a8_layer(layer)
        return
    if layer.quantization != "W4A8":
        raise ValueError(prefix + "requires W4A8 or W8A8 dynamic quantization")
    if layer.w13.dim() != 3 or layer.w2.dim() != 3:
        raise ValueError(prefix + "weights must be packed [E, K, N/8] tensors")
    experts, hidden, packed_intermediate = layer.w13.shape
    intermediate = packed_intermediate * INT4_PER_INT32 // 2
    if layer.w2.shape != (experts, intermediate, hidden // INT4_PER_INT32):
        raise ValueError(prefix + "W13/W2 hidden and intermediate dimensions disagree")
    for name, tensor in (("w13", layer.w13), ("w2", layer.w2)):
        if tensor.dtype != torch.int32 or not tensor.is_contiguous():
            raise ValueError(
                prefix + name + " requires contiguous INT32-packed INT4 storage"
            )
    for name, scale, width, k in (
        ("w13_scale", layer.w13_scale, 2 * intermediate, hidden),
        ("w2_scale", layer.w2_scale, hidden, intermediate),
    ):
        expected_rank = 2 if name == "w13_scale" and layer.per_channel else 3
        if (
            scale.dtype != torch.int64
            or scale.dim() != expected_rank
            or scale.shape[0] != experts
            or scale.shape[-1] != width
        ):
            raise ValueError(
                prefix + name + " has incompatible shape or encoded INT64 dtype"
            )
        if scale.dim() == 3:
            groups = scale.shape[1]
            if groups <= 0 or k % groups or (layer.per_channel and groups != 1):
                raise ValueError(
                    prefix + name + " has incompatible quantization groups"
                )
    for name, bias, width in (
        ("w13_scale_bias", layer.w13_bias, 2 * intermediate),
        ("w2_scale_bias", layer.w2_bias, hidden),
    ):
        if (
            bias is None
            or bias.dtype != torch.float32
            or bias.shape != (experts, width)
        ):
            raise ValueError(prefix + name + " requires [E, N] FP32 compensation")
    tensors = (
        layer.w2,
        layer.w13_scale,
        layer.w2_scale,
        cast(torch.Tensor, layer.w13_bias),
        cast(torch.Tensor, layer.w2_bias),
    )
    if any(t.device != layer.w13.device for t in tensors):
        raise ValueError(
            prefix + "all weights, scales and compensation must share a device"
        )


def _validate_w8a8_layer(layer: QuantizedExpertWeights) -> None:
    prefix = f"layered GMM layer {layer.layer_idx}: "
    if layer.w13.dim() != 3 or layer.w2.dim() != 3:
        raise ValueError(prefix + "W8A8 weights require [E, K, N] tensors")
    experts, hidden, gate_up = layer.w13.shape
    if gate_up % 2 or layer.w2.shape != (experts, gate_up // 2, hidden):
        raise ValueError(prefix + "W13/W2 hidden and intermediate dimensions disagree")
    if any(
        t.dtype != torch.int8 or not t.is_contiguous() for t in (layer.w13, layer.w2)
    ):
        raise ValueError(prefix + "W8A8 requires contiguous INT8 weights")
    if not layer.per_channel or layer.w13_scale.dtype != torch.float32:
        raise ValueError(prefix + "W8A8 requires FP32 per-channel W13 scales")
    if layer.w13_scale.shape != (experts, gate_up):
        raise ValueError(prefix + "W8A8 w13_scale requires [E, 2I]")
    if layer.w2_scale.shape != (experts, hidden):
        raise ValueError(prefix + "W8A8 w2_scale requires [E, H] scales")
    if layer.w2_scale.dtype != torch.bfloat16 or layer.output_dtype != torch.bfloat16:
        raise ValueError(prefix + "W8A8 requires BF16 W2 scales and output")
    if layer.w13_bias is not None or layer.w2_bias is not None:
        raise ValueError(prefix + "W8A8 does not use W4A8 compensation")
    if any(
        t.device != layer.w13.device
        for t in (layer.w2, layer.w13_scale, layer.w2_scale)
    ):
        raise ValueError(prefix + "all weights and scales must share a device")


ExpertWeightFormat = Literal["BF16", "MXFP4_E8M0"]
"""Routed-expert export formats understood by FFN compute backends.

``BF16`` stores unpacked matrices ``w13=[E, H, 2I]`` / ``w2=[E, I, H]`` with
no scales. ``MXFP4_E8M0`` stores nibble-packed uint8 weights with E8M0
group-32 scales, and reaches the bundle in either of two layouts the
MegaKernel packer accepts (verified against
``blockrt/models/mega_ffn/weight_loader.py: _expand_mxfp4``):

- ND canonical: ``w13=[E, 2I, H/2]`` / ``w2=[E, H, I/2]`` with 3-D scales
  ``w13_scale=[E, 2I, H/32]`` / ``w2_scale=[E, H, I/32]``.
- Ascend post-load: vLLM-Ascend's ``process_weights_after_loading`` casts
  the experts to FRACTAL_NZ and transposes, so ``w13=[E, H/2, 2I]`` /
  ``w2=[E, I/2, H]`` arrive with paired 4-D scales
  ``w13_scale=[E, H/64, 2I, 2]`` / ``w2_scale=[E, I/64, H, 2]``. The packer
  transposes and format-casts this form itself before the exact
  MXFP4→MXFP8 expansion; no scale value is re-encoded.

The E8M0 scale byte arrives either as raw uint8 or as torch's
``float8_e8m0fnu`` (the same exponent byte); the producer exports the
zero-copy ``view(torch.uint8)``. Bundle validation therefore checks
dtypes, the expert axis and rank — never the dimension order, because the
load pipeline is free to choose between the layouts above and the packer
owns that layout contract. Dynamic-quant GMM layouts (W4A8 INT32-packed,
W8A8 INT8 weights with FP32 scales) are native-executor inputs and must
never be exported as bundles; their dtypes are rejected explicitly so an
INT8 W8A8 tensor cannot be misread as packed MXFP4.
"""


def release_routed_expert_weights(
    layers: tuple[int, ...],
    routed_experts: Mapping[int, Any],
) -> None:
    """Withdraw ownership of loaded routed tensors after host staging.

    Models call this only after every layer has been copied into a backend's
    independent representation. Preflight the complete directory before
    changing any layer so a bad request cannot leave a partially retired model.
    The caller must not fall back to native expert execution afterwards.
    """
    if len(set(layers)) != len(layers):
        raise ValueError("routed expert retirement requires unique layer IDs")
    missing = [layer for layer in layers if layer not in routed_experts]
    if missing:
        raise ValueError(
            f"routed expert layers are unavailable for retirement: {missing}"
        )
    non_weights = [
        layer
        for layer in layers
        if routed_experts[layer].w13_weight is None
        or routed_experts[layer].w2_weight is None
    ]
    if non_weights:
        raise RuntimeError(
            f"routed expert weights were already retired or never loaded: {non_weights}"
        )
    for layer in layers:
        routed = routed_experts[layer]
        routed.w13_weight = None
        routed.w2_weight = None
        routed.w13_weight_scale = None
        routed.w2_weight_scale = None


@dataclass(frozen=True)
class ExpertWeightBundle:
    """One loaded routed-expert layer exported without model internals.

    AFD produces this bundle from the loaded model; FFN compute backends
    convert it into their own kernel layouts. Tensors are borrowed from the
    model, never copied or reinterpreted here.
    """

    layer_idx: int
    w13: torch.Tensor
    w2: torch.Tensor
    # None for BF16 matrices; E8M0 group scales for MXFP4.
    w13_scale: torch.Tensor | None
    w2_scale: torch.Tensor | None
    quant_format: ExpertWeightFormat
    hidden_size: int
    intermediate_size: int
    num_local_experts: int
    activation: str
    swiglu_limit: float
    swiglu_alpha: float | None
    swiglu_beta: float | None
    activation_situ_beta: float | None
    activation_situ_linear_beta: float | None
    # Model routing scale. A backend applies it only when it owns the gate;
    # with compute_gate_on_attention the Attention side already weighted the
    # routing, so the FFN side must use 1.0 regardless of this value.
    routed_scaling_factor: float
    shared_experts: bool
    dynamic_eplb: bool

    def geometry(self) -> tuple[int, int, int]:
        """Return (experts, hidden, intermediate) logical geometry."""
        return self.num_local_experts, self.hidden_size, self.intermediate_size


def expert_weight_bundle(
    layer_idx: int,
    moe: Any,
    *,
    routed_scaling_factor: float,
) -> ExpertWeightBundle:
    """Export one loaded MoE layer's routed experts as a backend bundle.

    ``moe`` is the model's MoE module (for example ``DeepseekV4MoE``):
    weights and geometry are read from ``moe.experts.routed_experts`` and MoE
    semantics from ``moe.experts``. The weight format is detected from tensor
    dtypes so dynamic-quant layouts are rejected with an explicit error
    instead of being silently reinterpreted.
    """
    experts = moe.experts
    routed = experts.routed_experts
    moe_config = experts.moe_config
    w13, w2 = routed.w13_weight, routed.w2_weight
    w13_scale = getattr(routed, "w13_weight_scale", None)
    w2_scale = getattr(routed, "w2_weight_scale", None)
    if w13.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16:
        quant_format: ExpertWeightFormat = "BF16"
        hidden_size, intermediate_size = int(w13.shape[1]), int(w2.shape[1])
        w13_scale = w2_scale = None
    elif (
        w13.dtype == torch.uint8
        and w2.dtype == torch.uint8
        and w13_scale is not None
        and w2_scale is not None
        and w13_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and w2_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
    ):
        quant_format = "MXFP4_E8M0"
        # Packed shapes cannot carry logical geometry; the routed owner holds
        # the post-roundup authoritative dimensions.
        hidden_size = int(getattr(routed, "hidden_size", 0) or 0)
        intermediate_size = int(
            getattr(routed, "intermediate_size_per_partition", 0) or 0
        )
        if not hidden_size or not intermediate_size:
            raise ValueError(
                f"expert bundle layer {layer_idx}: packed MXFP4 experts require "
                "routed hidden_size/intermediate_size_per_partition geometry"
            )
        # E8M0 scales arrive either as raw uint8 codes or as torch's
        # float8_e8m0fnu, whose bit pattern is the same exponent byte. Export
        # the zero-copy byte view so every backend packer sees one canonical
        # dtype; no scale value is converted or re-encoded here.
        w13_scale = w13_scale.view(torch.uint8)
        w2_scale = w2_scale.view(torch.uint8)
    else:
        raise ValueError(
            f"expert bundle layer {layer_idx}: unsupported routed-expert format "
            f"(w13={getattr(w13, 'dtype', None)}, w2={getattr(w2, 'dtype', None)}, "
            f"w13_scale={getattr(w13_scale, 'dtype', None)}, "
            f"w2_scale={getattr(w2_scale, 'dtype', None)}); expected BF16 matrices "
            "or MXFP4 E8M0 uint8 weights with uint8/E8M0 scales, not dynamic-quant "
            "W4A8/W8A8 layouts"
        )
    return ExpertWeightBundle(
        layer_idx=layer_idx,
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
        quant_format=quant_format,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=int(w13.shape[0]),
        activation=str(routed.activation.value),
        swiglu_limit=float(
            moe_config.swiglu_limit if moe_config.swiglu_limit is not None else 0.0
        ),
        swiglu_alpha=moe_config.swiglu_alpha,
        swiglu_beta=moe_config.swiglu_beta,
        activation_situ_beta=moe_config.activation_situ_beta,
        activation_situ_linear_beta=moe_config.activation_situ_linear_beta,
        routed_scaling_factor=float(routed_scaling_factor),
        shared_experts=getattr(experts, "_shared_experts", None) is not None,
        dynamic_eplb=bool(getattr(routed, "dynamic_eplb", False)),
    )


def validate_expert_weight_bundles(
    bundles: Mapping[int, ExpertWeightBundle],
    *,
    allow_variable_expert_count: bool = False,
) -> dict[int, ExpertWeightBundle]:
    """Validate exported bundles and return them keyed by ascending layer.

    Each bundle is checked against the canonical structure of its declared
    format, then every layer must be homogeneous with the lowest-indexed
    (canonical) layer. Comparing against a fixed canonical layer, instead of
    the last one seen in a loop, prevents a divergent final layer from
    passing validation by serving as the reference.
    """
    if not bundles:
        raise ValueError("FFN compute backend requires at least one expert layer")
    ordered = dict(sorted(bundles.items()))
    if any(layer < 0 for layer in ordered):
        raise ValueError("expert bundles require nonnegative model layer IDs")
    for layer, bundle in ordered.items():
        _validate_bundle(layer, bundle)
    canonical_key = min(ordered)
    canonical = ordered[canonical_key]
    for layer, bundle in ordered.items():
        if layer == canonical_key:
            continue
        for field in (
            "quant_format",
            "hidden_size",
            "intermediate_size",
            "num_local_experts",
            "activation",
            "swiglu_limit",
            "swiglu_alpha",
            "swiglu_beta",
            "activation_situ_beta",
            "activation_situ_linear_beta",
            "routed_scaling_factor",
            "shared_experts",
            "dynamic_eplb",
        ):
            if field == "num_local_experts" and allow_variable_expert_count:
                continue
            if getattr(bundle, field) != getattr(canonical, field):
                raise ValueError(
                    f"expert bundle layer {layer}: {field} differs from layer "
                    f"{canonical.layer_idx}; heterogeneous expert layers are "
                    "unsupported"
                )
    return ordered


def _validate_bundle(layer: int, bundle: ExpertWeightBundle) -> None:
    """Structural checks for one bundle against its declared format."""
    prefix = f"expert bundle layer {layer}: "
    experts, hidden, intermediate = bundle.geometry()
    if experts <= 0 or hidden <= 0 or intermediate <= 0:
        raise ValueError(prefix + "requires positive expert geometry")
    if len(tuple(bundle.w13.shape)) != 3 or len(tuple(bundle.w2.shape)) != 3:
        raise ValueError(prefix + "weights must be rank-3 [E, N, K] tensors")
    if bundle.quant_format == "MXFP4_E8M0":
        if hidden % 2 or intermediate % 2 or hidden % 32 or intermediate % 32:
            raise ValueError(
                prefix + "MXFP4 requires hidden/intermediate divisible by 32"
            )
        # vLLM-ascend keeps loaded MXFP4 experts either in ND or in the NZ
        # (transposed, format-cast) layout its process_weights_after_loading
        # produced, and MegaKernel's packer owns that layout contract.
        # Validate the byte contract and the expert axis, not a dimension
        # order the load pipeline is free to choose.
        expected = {
            "w13": (experts, 3, torch.uint8),
            "w2": (experts, 3, torch.uint8),
            "w13_scale": (experts, None, torch.uint8),
            "w2_scale": (experts, None, torch.uint8),
        }
        for name, (experts_dim, rank, dtype) in expected.items():
            tensor = getattr(bundle, name)
            if tensor is None:
                raise ValueError(prefix + f"missing {name}")
            shape = tuple(tensor.shape)
            if rank is not None and len(shape) != rank:
                raise ValueError(
                    prefix + f"{name} requires a rank-{rank} packed tensor, "
                    f"got shape {shape}"
                )
            if shape[0] != experts_dim:
                raise ValueError(
                    prefix + f"{name} leads with {shape[0]} experts, "
                    f"expected {experts_dim}"
                )
            if tensor.dtype != dtype:
                raise ValueError(
                    prefix + f"{name} requires {dtype}, got {tensor.dtype}"
                )
    elif bundle.quant_format == "BF16":
        expected = {
            "w13": ((experts, hidden, 2 * intermediate), torch.bfloat16),
            "w2": ((experts, intermediate, hidden), torch.bfloat16),
            "w13_scale": None,
            "w2_scale": None,
        }
        for name, expectation in expected.items():
            tensor = getattr(bundle, name)
            if expectation is None:
                if tensor is not None:
                    raise ValueError(prefix + f"{name} must be absent for BF16")
                continue
            shape, dtype = expectation
            if tensor is None:
                raise ValueError(prefix + f"missing {name}")
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    prefix + f"{name} requires shape {shape}, got {tuple(tensor.shape)}"
                )
            if tensor.dtype != dtype:
                raise ValueError(
                    prefix + f"{name} requires {dtype}, got {tensor.dtype}"
                )
    else:
        raise ValueError(prefix + f"unknown quant format {bundle.quant_format!r}")
    weights_and_scales = [
        tensor
        for name in ("w13", "w2", "w13_scale", "w2_scale")
        if (tensor := getattr(bundle, name)) is not None
    ]
    if any(t.device != bundle.w13.device for t in weights_and_scales):
        raise ValueError(
            prefix + "all exported weights and scales must share one device"
        )

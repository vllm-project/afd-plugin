# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side GLM-5.4 FFN manifest and checkpoint role ownership.

The manifest consumes a layout object with the same geometry fields as
vLLM-Ascend's ``Glm54Layout``.  It does not import vLLM-Ascend, so the host
mapping can be tested on CPU-only hosts.  The adapter passes the native layout
through the ``Glm54LayoutView`` contract.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeVar

from afd_plugin.model_executor.ffn.execution import FfnExecutionCall
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)

if TYPE_CHECKING:
    import torch
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

_Weight = TypeVar("_Weight")

MIN_GLM54_LOOP_CYCLES: Final[int] = 2
_LAYER_PREFIXES: Final[tuple[str, ...]] = (
    "model.language_model.",
    "language_model.model.",
)
_EXCLUDED_PREFIXES: Final[tuple[str, ...]] = (
    "visual.",
    "model.visual.",
    "mtp.",
    "model.mtp.",
)
_HOST_ATTENTION_PREFIXES: Final[tuple[str, ...]] = (
    "model.embed_tokens.",
    "embed_tokens.",
    "model.norm.",
    "norm.",
    "lm_head.",
    "model.rot.",
    "rot.",
    "loop_region_gate_",
    "model.damp_gates.",
    "damp_gates.",
)
_DENSE_MLP_HEADS: Final[frozenset[str]] = frozenset(
    ("gate_proj", "up_proj", "down_proj", "gate_up_proj")
)


class Glm54LayoutView(Protocol):
    """Geometry subset consumed by the execution manifest."""

    start: int
    loop_layers: int
    cycles: int
    physical_layers: int

    def physical_layer(self, slot: int) -> int:
        """Return the physical layer backing one logical slot."""


@dataclass(frozen=True)
class Glm54FfnCall:
    """One remote MoE invocation in the shared A/F execution manifest."""

    invocation_index: int
    logical_slot: int
    physical_bank: int
    canonical_module_slot: int
    native_moe_index: int
    wire_bank_slot: int


@dataclass(frozen=True)
class Glm54FfnModule:
    """One deduplicated FFN parameter owner, keyed by canonical slot."""

    canonical_module_slot: int
    physical_bank: int
    native_moe_index: int
    module_prefix: str


@dataclass(frozen=True)
class Glm54ExecutionPlan:
    """Read-only invocation, physical-bank and canonical-module manifest."""

    calls: tuple[Glm54FfnCall, ...]
    physical_banks: tuple[int, ...]
    canonical_modules: tuple[int, ...]

    def call_for_logical(self, logical_slot: int) -> Glm54FfnCall:
        for call in self.calls:
            if call.logical_slot == logical_slot:
                return call
        raise ValueError(
            f"GLM-5.4 logical slot {logical_slot} is not a remote MoE call"
        )

    def call_for_invocation(self, invocation_index: int) -> Glm54FfnCall:
        if not 0 <= invocation_index < len(self.calls):
            raise IndexError(
                f"GLM-5.4 invocation index {invocation_index} is outside "
                f"[0, {len(self.calls)})"
            )
        call = self.calls[invocation_index]
        if call.invocation_index != invocation_index:
            raise ValueError("GLM-5.4 invocation manifest is not contiguous")
        return call

    def canonical_for_physical(self, physical_bank: int) -> int:
        for call in self.calls:
            if call.physical_bank == physical_bank:
                return call.canonical_module_slot
        raise ValueError(
            f"GLM-5.4 physical bank {physical_bank} is not a remote MoE bank"
        )

    def ffn_execution_calls(self) -> tuple[FfnExecutionCall, ...]:
        """Return the generic runner plan: logical calls over canonical owners."""
        return tuple(
            FfnExecutionCall(
                logical_layer_idx=call.logical_slot,
                moe_layer_idx=call.canonical_module_slot,
            )
            for call in self.calls
        )

    @property
    def ffn_modules(self) -> tuple[Glm54FfnModule, ...]:
        """Return one canonical FFN module per unique physical MoE bank.

        The module prefix uses the canonical layer index, not the physical
        bank, because the GLM checkpoint remapper places shared weights at the
        canonical module location.  The physical bank remains available as a
        separate lookup key.
        """
        by_canonical: dict[int, Glm54FfnCall] = {}
        for call in self.calls:
            previous = by_canonical.get(call.canonical_module_slot)
            if previous is not None and previous.physical_bank != call.physical_bank:
                raise ValueError("GLM-5.4 canonical module has multiple physical banks")
            if previous is None:
                by_canonical[call.canonical_module_slot] = call
        return tuple(
            Glm54FfnModule(
                canonical_module_slot=canonical,
                physical_bank=call.physical_bank,
                native_moe_index=call.native_moe_index,
                module_prefix=f"model.layers.{canonical}.mlp",
            )
            for canonical, call in sorted(by_canonical.items())
        )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the manifest."""
        return {
            "calls": [
                {
                    "invocation_index": call.invocation_index,
                    "logical_slot": call.logical_slot,
                    "physical_bank": call.physical_bank,
                    "canonical_module_slot": call.canonical_module_slot,
                    "native_moe_index": call.native_moe_index,
                    "wire_bank_slot": call.wire_bank_slot,
                }
                for call in self.calls
            ],
            "physical_banks": list(self.physical_banks),
            "canonical_modules": list(self.canonical_modules),
        }


def _effective_slot_order(
    start: int,
    loop_layers: int,
    cycles: int,
    physical_layers: int,
) -> Iterator[int]:
    first_loop_end = start + loop_layers
    yield from range(start)
    for cycle in range(cycles):
        offset = cycle * loop_layers
        yield from range(start + offset, first_loop_end + offset)
    coda_start = start + cycles * loop_layers
    effective_layers = physical_layers + (cycles - 1) * loop_layers
    yield from range(coda_start, effective_layers)


def build_glm54_execution_plan(
    layout: Glm54LayoutView,
    *,
    first_k_dense_replace: int,
) -> Glm54ExecutionPlan:
    """Derive the remote FFN invocation manifest from a GLM loop layout.

    Dense prefix layers remain on Attention and therefore consume neither a
    remote invocation nor a physical MoE bank.  The coda canonical slot is the
    first logical slot that owns a physical bank; for example a physical bank
    in the first coda layer normally maps to a canonical slot shifted by the
    loop-region offset.
    """

    start = int(layout.start)
    loop_layers = int(layout.loop_layers)
    cycles = int(layout.cycles)
    physical_layers = int(layout.physical_layers)
    dense_prefix = int(first_k_dense_replace)

    if physical_layers < 1 or start < 0 or loop_layers < 1:
        raise ValueError("Invalid GLM-5.4 loop geometry")
    if cycles < MIN_GLM54_LOOP_CYCLES:
        raise ValueError(
            f"GLM-5.4 requires at least {MIN_GLM54_LOOP_CYCLES} loop cycles"
        )
    if start + loop_layers > physical_layers:
        raise ValueError("GLM-5.4 loop region exceeds physical layers")
    if not 0 <= dense_prefix <= physical_layers:
        raise ValueError("GLM-5.4 dense prefix is outside physical layers")
    if dense_prefix > start:
        raise ValueError("GLM-5.4 dense prefix must precede the loop region")

    canonical_by_physical: dict[int, int] = {}
    pending: list[tuple[int, int, int]] = []
    for logical_slot in _effective_slot_order(
        start, loop_layers, cycles, physical_layers
    ):
        physical_bank = int(layout.physical_layer(logical_slot))
        if not 0 <= physical_bank < physical_layers:
            raise ValueError(
                f"GLM-5.4 logical slot {logical_slot} maps to physical layer "
                f"{physical_bank}, outside [0, {physical_layers})"
            )
        if physical_bank not in canonical_by_physical:
            canonical_by_physical[physical_bank] = logical_slot
        if physical_bank < dense_prefix:
            continue
        pending.append(
            (logical_slot, physical_bank, canonical_by_physical[physical_bank])
        )

    physical_banks = tuple(sorted({physical_bank for _, physical_bank, _ in pending}))
    canonical_modules = tuple(sorted({canonical for _, _, canonical in pending}))
    wire_bank_slots = {
        physical_bank: slot for slot, physical_bank in enumerate(physical_banks)
    }
    native_moe_indices = {
        canonical: index for index, canonical in enumerate(canonical_modules)
    }
    calls = tuple(
        Glm54FfnCall(
            invocation_index=invocation_index,
            logical_slot=logical_slot,
            physical_bank=physical_bank,
            canonical_module_slot=canonical,
            native_moe_index=native_moe_indices[canonical],
            wire_bank_slot=wire_bank_slots[physical_bank],
        )
        for invocation_index, (
            logical_slot,
            physical_bank,
            canonical,
        ) in enumerate(pending)
    )
    return Glm54ExecutionPlan(
        calls=calls,
        physical_banks=physical_banks,
        canonical_modules=canonical_modules,
    )


def map_glm54_checkpoint_weight(
    name: str,
    tensor: torch.Tensor,
    quant_config: QuantizationConfig | None,
) -> tuple[str, torch.Tensor]:
    """Map one checkpoint tensor to the 0.34 GLM loader names.

    The 0.34-era GLM snapshot does not carry the newer
    ``map_glm54_checkpoint_weight`` helper.  Keep the same name, scale and
    dtype normalization in the AFD compatibility layer so A/F role filters see
    the native 0.34 loader layout.
    """

    for prefix in _LAYER_PREFIXES:
        if name.startswith(prefix):
            name = "model." + name.removeprefix(prefix)
            break
    name = name.replace(
        ".self_attn.indexers_proj.",
        ".self_attn.indexer.weights_proj.",
    )
    if (
        name.endswith(".weight_scale_inv")
        and quant_config is not None
        and quant_config.get_name() in ("mxfp8", "modelopt_mxfp8")
    ):
        name = name.removesuffix("_inv")
        import torch

        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is not None and tensor.dtype == e8m0:
            tensor = tensor.view(torch.uint8)
    return name, tensor


def _normalize_checkpoint_prefix(name: str) -> str:
    for prefix in _LAYER_PREFIXES:
        if name.startswith(prefix):
            return "model." + name.removeprefix(prefix)
    return name


def glm54_checkpoint_weight_roles(
    name: str,
    *,
    routes_on_attention: bool,
) -> frozenset[str]:
    """Return the AFD owner of one target-normalized GLM-5.4 checkpoint tensor.

    ``routes_on_attention`` selects the async placement: the router and shared
    experts stay on Attention.  With it disabled, the synchronous CAMP2P path
    keeps those parameters on FFN.  Routed experts always belong to FFN.
    Embedding, head, norms, attention/indexer, loop gates and dense MLPs remain
    on Attention for both paths.

    Vision and MTP tensors are explicitly unowned so callers can skip them;
    unknown paths raise instead of being silently dropped.  Target MTP layers
    must already be removed by the checkpoint name mapper.
    """

    normalized = _normalize_checkpoint_prefix(name)
    if normalized.startswith(_EXCLUDED_PREFIXES):
        return frozenset()

    layer_path = layer_weight_path(normalized)
    if layer_path is None:
        if normalized.startswith(_HOST_ATTENTION_PREFIXES):
            return ATTENTION_ROLE
        raise ValueError(f"Unknown GLM-5.4 checkpoint weight path: {name}")

    _, stage, remainder = layer_path
    if stage in ("self_attn", "attn"):
        return ATTENTION_ROLE
    if stage in ("input_layernorm", "post_attention_layernorm", "norm"):
        return ATTENTION_ROLE
    if stage == "mlp":
        if not remainder:
            raise ValueError(f"GLM-5.4 MoE/MLP path has no parameter: {name}")
        head = remainder[0]
        if head == "experts":
            return FFN_ROLE
        if head in ("gate", "shared_experts"):
            return ATTENTION_ROLE if routes_on_attention else FFN_ROLE
        if head in _DENSE_MLP_HEADS:
            return ATTENTION_ROLE
        raise ValueError(f"Unknown GLM-5.4 MLP weight path: {name}")
    raise ValueError(f"Unknown GLM-5.4 checkpoint weight path: {name}")


def filter_glm54_role_weights(
    weights: Iterable[tuple[str, _Weight]],
    *,
    role: str,
    routes_on_attention: bool,
) -> Iterator[tuple[str, _Weight]]:
    """Yield one role's checkpoint weights without consuming the source twice."""

    return filter_role_weights(
        weights,
        role=role,
        classify=lambda name: glm54_checkpoint_weight_roles(
            name,
            routes_on_attention=routes_on_attention,
        ),
    )


def _flatten_glm54_runtime_quant_name(name: str) -> str:
    for prefix in (
        "language_model.model.",
        "model.language_model.",
    ):
        if name.startswith(prefix):
            return "model." + name.removeprefix(prefix)
    if name.startswith("language_model."):
        return name.removeprefix("language_model.")
    return name


def flatten_glm54_runtime_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Copy a quant config whose exclusions target the flat A/F model prefixes.

    The native conditional wrapper normalizes exclusions under
    ``language_model.model.*`` for the nested checkpoint.  AFD constructs
    the A and F models with top-level ``model.*`` / ``lm_head`` modules, so
    each role needs a private copy with the same exclusions projected onto
    that flat namespace.
    """
    if quant_config is None:
        return None
    flattened = copy(quant_config)
    for attribute in (
        "exclude_modules",
        "ignored_layers",
        "modules_to_not_convert",
        "ignore",
    ):
        value = getattr(quant_config, attribute, None)
        if isinstance(value, (list, tuple)):
            setattr(
                flattened,
                attribute,
                type(value)(_flatten_glm54_runtime_quant_name(name) for name in value),
            )
    for attribute in ("quant_description", "quantized_layers"):
        value = getattr(quant_config, attribute, None)
        if isinstance(value, dict):
            setattr(
                flattened,
                attribute,
                {
                    _flatten_glm54_runtime_quant_name(name): description
                    for name, description in value.items()
                },
            )
    return flattened


def validate_glm54_routed_expert_exclusions(quant_config) -> None:
    """Reject partial routed-expert exclusions before F-role construction.

    Pinned vLLM's fused-expert fallback treats any child exclusion under
    ``mlp.experts`` as excluding the whole expert bank.  The AFD F shell has no
    per-expert quant config seam, so a mixed exclusion would silently change
    all experts.  Require the entire bank to be excluded or not excluded at all.
    """
    if quant_config is None:
        return
    for attribute in (
        "exclude_modules",
        "ignored_layers",
        "modules_to_not_convert",
        "ignore",
    ):
        exclusions = getattr(quant_config, attribute, None)
        if not isinstance(exclusions, (list, tuple)):
            continue
        for name in exclusions:
            marker = ".mlp.experts"
            index = name.find(marker)
            if index < 0:
                continue
            suffix = name[index + len(marker) :]
            if suffix not in ("", "*", ".*"):
                raise ValueError(
                    "GLM-5.4 F role cannot use partial routed-expert quantization "
                    f"exclusions; exclude the whole .mlp.experts bank or none: {name}"
                )


def dequantize_glm54_mxfp8_kv_b_proj(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Expand an MXFP8 kv_b_proj into dense BF16 for SFA absorption.

    SFA splits the absorbed projection into W_UK/W_UV while it is dense.  The
    checkpoint stores the projection as E4M3 values with one UE8M0 scale per
    1x32 block, so the loader must decode the exponent bytes and multiply the
    block before handing the tensor to the unquantized linear method.
    """
    import torch

    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D kv_b_proj weight, got {tuple(weight.shape)}")
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected an E4M3 kv_b_proj weight, got {weight.dtype}")
    if scale.ndim != 2 or scale.shape[0] != weight.shape[0]:
        raise ValueError(
            "kv_b_proj scale shape does not match weight rows: "
            f"{tuple(scale.shape)} vs {tuple(weight.shape)}"
        )
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    scale_columns = (weight.shape[1] + 31) // 32
    if scale.shape[1] != scale_columns:
        raise ValueError(
            "kv_b_proj scale columns do not match the 1x32 MXFP8 groups: "
            f"{tuple(scale.shape)} vs ({scale.shape[0]}, {scale_columns})"
        )

    scale = scale.to(device=weight.device)
    scale_fp32 = torch.exp2(scale.to(torch.float32) - 127.0)
    expanded = scale_fp32.repeat_interleave(32, dim=1)[:, : weight.shape[1]]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)


def glm54_kv_b_proj_weight_name(name: str) -> str | None:
    """Return the owning kv_b_proj weight name for a weight or either scale."""
    if name.endswith(".self_attn.kv_b_proj.weight"):
        return name
    for suffix in (
        ".self_attn.kv_b_proj.weight_scale_inv",
        ".self_attn.kv_b_proj.weight_scale",
    ):
        if name.endswith(suffix):
            return name.rsplit(".", 1)[0] + ".weight"
    return None


__all__ = [
    "Glm54ExecutionPlan",
    "Glm54FfnCall",
    "Glm54FfnModule",
    "Glm54LayoutView",
    "build_glm54_execution_plan",
    "dequantize_glm54_mxfp8_kv_b_proj",
    "filter_glm54_role_weights",
    "flatten_glm54_runtime_quant_config",
    "glm54_checkpoint_weight_roles",
    "glm54_kv_b_proj_weight_name",
    "map_glm54_checkpoint_weight",
    "validate_glm54_routed_expert_exclusions",
]

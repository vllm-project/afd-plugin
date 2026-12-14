# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: DeepSeek-V4-Flash MXFP4 experts on Ascend 950 AFD_ASYNC slices.
# Create: 2026-11-17
# Note: Only BF16 dispatch needs input quantization at the receiver.
# History: 2026-11-17 create
# Adapted from the A5 eager executor in afd-plugin commit bd1e4d28271a.
"""Compute the (layer, local expert) groups selected by a AFD_ASYNC transaction."""

from __future__ import annotations

import os
from enum import Enum
from typing import TYPE_CHECKING

import torch
import torch_npu

from afd_plugin.connectors.npu.async_cam_runtime.io_log import cam_logger

if TYPE_CHECKING:
    from vllm_ascend.models.deepseek_v4.model import DeepseekV4MoE

    from afd_plugin.connectors.npu.async_cam_runtime.transaction_layout import LayerRows


def mxfp4_grouped_matmul(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Multiply native FP8 activations by post-load packed FP4 expert weights."""
    # torch-npu infers E4M3FN from x. Its x_dtype override is for packed FP4
    # and HIFLOAT8. Supplying E4M3FN as an override fails on CANN 9.2.
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        antiquant_scale=[weight_scale],
        per_token_scale=[x_scale],
        group_list=counts,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=torch.bfloat16,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
    )[0]


def _layered_weight(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover the NZ [expert, N, K/2] view of a native A5 model weight."""
    if weight.ndim != 3 or scale.ndim != 4 or scale.size(-1) != 2:
        raise ValueError("Layered MXFP expects packed weight and paired E8M0 scales")
    for view in (weight, weight.transpose(-1, -2)):
        if not view.is_contiguous():
            continue
        experts, width, packed_inner = view.shape
        expected = (experts, width, (packed_inner + 31) // 32, 2)
        for scale_view in (scale, scale.transpose(1, 2)):
            if scale_view.shape == expected:
                packed = view.view(torch.float4_e2m1fn_x2)
                return packed, scale_view.contiguous().view(torch.float8_e8m0fnu)
    raise ValueError(
        f"Unsupported model MXFP weight and scale geometry: "
        f"{weight.shape}, {scale.shape}"
    )


class AfdAsyncMXFPExecutor:
    """Select the received layer and run its native, routed-only W4A8MXFP MLP."""

    def __init__(
        self,
        layers: dict[int, DeepseekV4MoE],
        local_experts: int,
        *,
        device_layered: bool = False,
    ) -> None:
        from vllm_ascend.quantization.quant_type import QuantType

        if not layers:
            raise ValueError("Ascend 950 Async CAM requires loaded MXFP4 expert layers")
        self.layers = layers
        self.local_experts = local_experts
        self.device_layered = device_layered
        signatures = []
        for index, moe in sorted(layers.items()):
            experts = moe.experts
            owner = experts.routed_experts
            activation = (
                owner.activation.value
                if isinstance(owner.activation, Enum)
                else owner.activation
            )
            if (
                experts.quant_type != QuantType.W4A8MXFP
                or owner.dynamic_eplb
                or experts._shared_experts is not None
                or activation != "silu"
                or owner.quant_method.quant_method.group_size != 32
            ):
                raise ValueError(
                    f"Ascend 950 Async CAM layer {index} requires static routed-only "
                    "W4A8MXFP SiLU experts with group size 32"
                )
            # Native post-load may retain only Mega's per-expert lists. Eager GMM
            # consumes the finalized non-Mega tensors and their block scales.
            geometry = []
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            ):
                weight = owner._parameters.get(name)
                if (
                    weight is None
                    or not weight.numel()
                    or weight.shape[0] != local_experts
                ):
                    raise ValueError(
                        f"Ascend 950 Async CAM layer {index} requires non-Mega "
                        f"{name} for {local_experts} local experts"
                    )
                geometry.append((tuple(weight.shape), str(weight.dtype)))
            signatures.append(
                (
                    index,
                    geometry,
                    str(owner.activation),
                    experts.moe_config.swiglu_limit,
                )
            )
        self.signature = "afd_async_mxfp4:" + repr(signatures)
        if device_layered:
            slots = tuple(sorted(layers))
            limits = {
                layers[layer].experts.moe_config.swiglu_limit or 0.0 for layer in slots
            }
            if len(limits) != 1:
                raise ValueError(
                    "Device-selected MXFP layers require the same SwiGLU clamp"
                )
            self._layered_clamp = limits.pop()
            self._layered_slots = slots
            self._layered_oracle = (
                os.environ.get("AFD_CAM_V2_A5_DEVICE_LAYER_ORACLE") == "1"
            )
            self._verified_slots: set[int] = set()
            self._gate_up_initialized = False
            bank13, bank2 = [], []
            for layer in slots:
                owner = layers[layer].experts.routed_experts
                bank13.append(_layered_weight(owner.w13_weight, owner.w13_weight_scale))
                bank2.append(_layered_weight(owner.w2_weight, owner.w2_weight_scale))
            self._layered_w13, self._layered_s13 = tuple(zip(*bank13, strict=True))
            self._layered_w2, self._layered_s2 = tuple(zip(*bank2, strict=True))
            self.signature = "device_layered:" + self.signature

    @staticmethod
    def _gate_operands(rows: torch.Tensor, dispatch_scale: torch.Tensor | None):
        if dispatch_scale is None:
            if rows.dtype != torch.bfloat16:
                raise ValueError("MXFP8 rows require dispatch scales")
            return torch_npu.npu_dynamic_mx_quant(rows, dst_type=torch.float8_e4m3fn)
        if (
            rows.dtype != torch.float8_e4m3fn
            or dispatch_scale.dtype != torch.int16
            or dispatch_scale.device != rows.device
            or dispatch_scale.shape != (rows.size(0), rows.size(1) // 64)
            or not dispatch_scale.is_contiguous()
        ):
            raise ValueError(
                "MXFP8 dispatch requires one packed scale pair per 64 features"
            )
        # torch-npu consumes two adjacent E8M0 codes per scale pair.
        return rows, dispatch_scale.view(torch.uint8)

    def _layered_gate_up(
        self,
        rows: torch.Tensor,
        group_list: torch.Tensor,
        layer: torch.Tensor,
        dispatch_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_ascend.ops.fused_moe.moe_utils import (
            maybe_normalize_mxfp_scale_layout,
        )

        gmm = torch.ops.afd_ascend.grouped_matmul_layered
        x, scale = self._gate_operands(rows, dispatch_scale)
        x_scale = (
            maybe_normalize_mxfp_scale_layout(scale)
            .contiguous()
            .view(torch.float8_e8m0fnu)
        )
        (gate_up,) = gmm(
            [x], self._layered_w13, [], self._layered_s13, layer, group_list, x_scale
        )
        return gate_up

    def prepare_first_receive(self) -> None:
        if not self._gate_up_initialized:
            self.warm_up_layered_gate_up()
            self._gate_up_initialized = True

    def warm_up_layered_gate_up(self) -> None:
        """Initialize the W13 tiler before admitting the first transaction."""
        # W13 can see zero platform core counts on first use after a receive.
        # Prime it with one row per local expert, on the service stream.
        # No registered buffer or routing state participates in this operation.
        weight = self._layered_w13[0]
        device = weight.device
        # The model stores two FP4 values in each byte of the packed K axis.
        hidden = weight.size(-1) * 2
        rows = torch.ones(
            (self.local_experts, hidden), device=device, dtype=torch.bfloat16
        )
        counts = torch.ones(self.local_experts, device=device, dtype=torch.int64)
        layer = torch.zeros(1, device=device, dtype=torch.int64)
        self._layered_gate_up(rows, counts, layer)
        torch.npu.current_stream(device).synchronize()
        cam_logger.info("CAM V2 initialized layered MXFP gate-up on %s", device)

    def run_device_selected(
        self,
        rows: torch.Tensor,
        group_list: torch.Tensor,
        layer: torch.Tensor,
        output: torch.Tensor,
        *,
        dispatch_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_ascend.ops.fused_moe.moe_utils import (
            maybe_normalize_mxfp_scale_layout,
        )

        if rows.size(0) == 0:
            return output
        gmm = torch.ops.afd_ascend.grouped_matmul_layered
        gate_up = self._layered_gate_up(rows, group_list, layer, dispatch_scale)
        activation, scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
            gate_up,
            topk_weight=None,
            group_index=group_list,
            dst_type=torch.float8_e4m3fn,
            quant_mode=2,
            clamp_value=self._layered_clamp,
        )
        mid_scale = (
            maybe_normalize_mxfp_scale_layout(scale)
            .contiguous()
            .view(torch.float8_e8m0fnu)
        )
        (value,) = gmm(
            [activation],
            self._layered_w2,
            [],
            self._layered_s2,
            layer,
            group_list,
            mid_scale,
        )
        if value.shape != output.shape or value.dtype != output.dtype:
            raise ValueError(
                "Device-selected MXFP output does not match the completed route slice"
            )
        output.copy_(value)
        if self._layered_oracle and len(self._verified_slots) < 2:
            slot = int(layer.item())
            if slot not in self._verified_slots:
                model_layer = self._layered_slots[slot]
                reference = self._run_layer(
                    self.layers[model_layer], rows, group_list, dispatch_scale
                )
                torch.testing.assert_close(value, reference, atol=0, rtol=0)
                self._verified_slots.add(slot)
                cam_logger.info(
                    "CAM V2 device layer matched native packed weights "
                    "slot=%d layer=%d rows=%d dispatch=%s",
                    slot,
                    model_layer,
                    rows.size(0),
                    "mxfp8" if dispatch_scale is not None else "bf16",
                )
        return output

    def __call__(
        self,
        hidden_states: torch.Tensor,
        groups: tuple[LayerRows, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or output.shape != hidden_states.shape
            or output.device != hidden_states.device
            or output.dtype != torch.bfloat16
        ):
            raise ValueError(
                "AFD_ASYNC MXFP4 requires matching BF16 receive and return slices"
            )
        cursor = 0
        for group in groups:
            end = group.end
            if group.layer_id not in self.layers:
                raise ValueError(
                    f"AFD_ASYNC selected an unknown FFN layer {group.layer_id}"
                )
            if (
                len(group.counts) != self.local_experts
                or any(n < 0 for n in group.counts)
                or group.begin != cursor
                or end > hidden_states.shape[0]
            ):
                raise ValueError(
                    "AFD_ASYNC expert counts do not match the physical slice"
                )
            if end == cursor:
                continue
            rows = hidden_states[cursor:end]
            counts = torch.tensor(group.counts, dtype=torch.int64, device=rows.device)
            value = self._run_layer(self.layers[group.layer_id], rows, counts)
            target = output[cursor:end]
            if (
                value.shape != target.shape
                or value.dtype != target.dtype
                or value.device != target.device
            ):
                raise ValueError(
                    "MXFP4 output does not match the registered return rows"
                )
            target.copy_(value)
            cursor = end
        if cursor != output.size(0):
            raise ValueError("AFD_ASYNC expert groups do not cover the physical slice")
        return output

    @staticmethod
    def _run_layer(
        moe: DeepseekV4MoE,
        rows: torch.Tensor,
        group_list: torch.Tensor,
        dispatch_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_ascend.ops.fused_moe.moe_utils import (
            maybe_normalize_mxfp_scale_layout,
        )

        # Preserve the same W4A8MXFP SiLU reference and count-type groups.
        owner = moe.experts.routed_experts
        x, scale = AfdAsyncMXFPExecutor._gate_operands(rows, dispatch_scale)
        gate_up = mxfp4_grouped_matmul(
            x,
            maybe_normalize_mxfp_scale_layout(scale),
            owner.w13_weight,
            owner.w13_weight_scale,
            group_list,
        )
        activation, scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
            gate_up,
            topk_weight=None,
            group_index=group_list,
            dst_type=torch.float8_e4m3fn,
            quant_mode=2,
            clamp_value=moe.experts.moe_config.swiglu_limit or 0.0,
        )
        return mxfp4_grouped_matmul(
            activation,
            maybe_normalize_mxfp_scale_layout(scale),
            owner.w2_weight,
            owner.w2_weight_scale,
            group_list,
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Shared-expert numeric paths for V4.1 on the Attention role."""

from __future__ import annotations

from copy import copy

import torch
import torch_npu
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm_ascend.models.deepseek_v41.model import DeepseekV41MLP
from vllm_ascend.ops.fused_moe.shared_experts import (
    SITU_MX_DST_TYPE_E4M3FN,
    SWIGLU_MX_QUANT_MODE,
    SharedExpertMLPPath,
)
from vllm_ascend.quantization.quant_type import QuantType


def resolve_v41_routed_quant_type(
    quant_config: QuantizationConfig | None,
    routed_experts: RoutedExperts,
    prefix: str,
    *,
    lora_enabled: bool = False,
) -> QuantType:
    """Resolve the routed quantization that native shared execution selects on.

    AFD's routed layer is weightless and deliberately has no local quant
    config. Querying the model's real quantization config preserves the native
    routed quant type without allocating or loading routed expert weights.
    """
    if quant_config is None or lora_enabled:
        return QuantType.NONE
    # ModelSlim installs a weight_loader on its argument. Keep the remote
    # descriptor intact, including its native weightless loader.
    method = quant_config.get_quant_method(copy(routed_experts), prefix)
    return getattr(getattr(method, "quant_method", None), "quant_type", QuantType.NONE)


def select_v41_shared_expert_path(
    layer: torch.nn.Module,
    routed_quant_type: QuantType,
) -> SharedExpertMLPPath:
    """Select only the native W4A8MXFP fused path; keep other modes on linears."""
    has_shared_scales = hasattr(layer.gate_up_proj, "weight_scale") and hasattr(
        layer.down_proj, "weight_scale"
    )
    if routed_quant_type == QuantType.W4A8MXFP and has_shared_scales:
        return SharedExpertMLPPath.A8_MXFP_FUSED
    return SharedExpertMLPPath.LINEAR_WRAPPER


class AFDDeepseekV41SharedExperts(DeepseekV41MLP):
    """Preserve native shared-expert math when AFD runs it outside the MoE runner."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        swiglu_limit: float | None,
        quant_config: QuantizationConfig | None,
        reduce_results: bool,
        is_sequence_parallel: bool,
        prefix: str,
        *,
        routed_quant_type: QuantType,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act=hidden_act,
            swiglu_limit=swiglu_limit,
            quant_config=quant_config,
            reduce_results=reduce_results,
            is_sequence_parallel=is_sequence_parallel,
            prefix=prefix,
        )
        self.routed_quant_type = routed_quant_type
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)

    # Ascend 7dcdb690: AscendSharedExperts._run_a8_mxfp_mlp. CAM owns
    # overlap and reductions here. Retain the registered V4.1 projections.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ### PATCH START: run the native MX pipeline outside the MoE runner.
        if (
            x.dtype != torch.bfloat16
            or select_v41_shared_expert_path(self, self.routed_quant_type)
            is SharedExpertMLPPath.LINEAR_WRAPPER
        ):
            return super().forward(x)

        quantized_x, gate_up_scale = torch_npu.npu_dynamic_mx_quant(
            x,
            dst_type=torch.float8_e4m3fn,
        )
        gate_up, _ = self.gate_up_proj((quantized_x, gate_up_scale))
        if isinstance(self.act_fn, SituAndMul):
            quantized_act, act_scale = torch.ops._C_ascend.situ_mx_quant(
                x=gate_up,
                beta=self.act_fn.beta,
                linear_beta=self.act_fn.linear_beta or 0.0,
                activate_left=True,
                dst_type=SITU_MX_DST_TYPE_E4M3FN,
            )
        else:
            quantized_act, act_scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
                gate_up,
                topk_weight=None,
                group_index=None,
                dst_type=torch.float8_e4m3fn,
                quant_mode=SWIGLU_MX_QUANT_MODE,
                clamp_value=self.swiglu_limit,
            )
        shared_out, _ = self.down_proj((quantized_act, act_scale))
        return shared_out
        # ### PATCH END: shared MX pipeline.

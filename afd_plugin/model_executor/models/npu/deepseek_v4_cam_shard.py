# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4 FFN expert placement across independently numbered services."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm_ascend.models.deepseek_v4 import model as native
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

if TYPE_CHECKING:
    from transformers import DeepseekV2Config
    from vllm.config import LoadConfig, ModelConfig, ParallelConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.model_executor.layers.quantization import QuantizationConfig


class CAMRoutedExperts(AscendRoutedExperts):
    """Install the CAM expert map before Ascend allocates weights and scales."""

    def __init__(
        self,
        layer_name: str,
        params_dtype: torch.dtype,
        moe_config: FusedMoEConfig,
        quant_config: QuantizationConfig | None,
        *,
        expert_map_manager: ExpertMapManager,
        ffn_rank: int,
        ffn_size: int,
        **kwargs,
    ):
        # Only the map uses CAM coordinates. Native collectives continue using
        # the factory's service-local parallel config and process groups.
        manager = ExpertMapManager(
            max_num_batched_tokens=expert_map_manager.max_num_batched_tokens,
            top_k=expert_map_manager.top_k,
            global_num_experts=expert_map_manager.global_num_experts,
            num_redundant_experts=0,
            num_expert_group=None,
            moe_parallel_config=replace(
                moe_config.moe_parallel_config,
                ep_rank=ffn_rank,
                ep_size=ffn_size,
                use_ep=ffn_size > 1,
            ),
            placement_strategy="linear",
            enable_eplb=False,
        )
        moe_config.num_local_experts = manager.local_num_experts
        super().__init__(
            layer_name,
            params_dtype,
            moe_config,
            quant_config,
            expert_map_manager=manager,
            **kwargs,
        )


class CAMShardModelLoader(DefaultModelLoader):
    def __init__(self, load_config: LoadConfig, ffn_rank: int, experts_per_rank: int):
        super().__init__(load_config)
        start = ffn_rank * experts_per_rank
        self.expert_ids = range(start, start + experts_per_rank)

    # DefaultModelLoader._init_ep_weight_filter uses the native EP group.
    # Check target and draft maps against the connector shard. The
    # default iterator still handles the checkpoint format and quant metadata.
    def _init_ep_weight_filter(
        self, model: nn.Module, model_config: ModelConfig
    ) -> None:
        for owner in model.modules():
            if not isinstance(owner, CAMRoutedExperts):
                continue
            manager = owner.expert_map_manager
            mapping = manager.expert_map
            if mapping is None:
                matches = self.expert_ids == range(manager.global_num_experts)
            else:
                expected = torch.full_like(mapping, -1)
                expected[self.expert_ids.start : self.expert_ids.stop] = torch.arange(
                    len(self.expert_ids), device=mapping.device, dtype=mapping.dtype
                )
                matches = torch.equal(mapping, expected)
            if not matches:
                raise ValueError(
                    f"{owner.layer_name}: expected CAM shard {self.expert_ids}"
                )
        self.local_expert_ids = (
            set(self.expert_ids)
            if get_current_vllm_config().parallel_config.enable_ep_weight_filter
            else None
        )


def build_cam_sharded_moe(
    *,
    config: DeepseekV2Config,
    parallel_config: ParallelConfig,
    quant_config: QuantizationConfig | None,
    prefix: str,
    is_draft_layer: bool,
    ffn_rank: int,
    ffn_size: int,
) -> native.DeepseekV4MoE:
    # Ascend 7dcdb690 binds its factory by name inside DeepseekV4MoE.__init__.
    # Use its routed_experts_cls extension for this synchronous worker-local
    # construction. Drop the scoped binding once Ascend exposes the factory
    # as a constructor argument.
    previous = native.FusedMoEFactory
    # ### PATCH START: select the CAM owner before quantization allocates weights
    native.FusedMoEFactory = partial(
        fused_moe.FusedMoEFactory,
        routed_experts_cls=CAMRoutedExperts,
        routed_experts_args={"ffn_rank": ffn_rank, "ffn_size": ffn_size},
    )
    try:
        moe = native.DeepseekV4MoE(
            config=config,
            parallel_config=parallel_config,
            quant_config=quant_config,
            prefix=prefix,
            is_draft_layer=is_draft_layer,
        )
    finally:
        native.FusedMoEFactory = previous
    moe.ep_rank, moe.ep_size = ffn_rank, ffn_size
    moe.n_local_physical_experts = moe.n_physical_experts // ffn_size
    moe.physical_expert_start = ffn_rank * moe.n_local_physical_experts
    moe.physical_expert_end = moe.physical_expert_start + moe.n_local_physical_experts
    # ### PATCH END: select the CAM owner before quantization allocates weights
    return moe

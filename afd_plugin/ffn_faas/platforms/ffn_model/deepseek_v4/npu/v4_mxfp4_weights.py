# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""MXFP4-E8M0 routed parameter owner reusing the pinned native V4 loader.

The construction, name mapping and ``process_weights_after_loading`` are the
ModelSlim owner's, because the native factory and quant method are selected by
``vllm_config.quant_config`` (MXFP4 here, W4A8 there), not by this class. The
only format-specific behavior is the exported view contract: MXFP4 experts
carry block scales instead of dynamic-quant channel views, so the native
layered GMM executor has nothing to consume and the loaded experts export
through the shared ExpertWeightBundle producer instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_model import (
    V4CheckpointDescription,
)
from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_mxfp4 import (
    MXFP4CheckpointDescription,
)
from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_weights import (
    V4RoutedWeightOwner,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        QuantizedExpertWeights,
    )


class V4MXFP4RoutedWeightOwner(V4RoutedWeightOwner):
    """Native routed parameters for an MXFP4-E8M0 checkpoint.

    ``create_layer``/``load_weights``/``finish_layer`` stay inherited: the
    factory constructs RoutedExperts with the MXFP4 quant method resolved
    from ``vllm_config.quant_config``, the pinned native loader maps the
    ``w{1,2,3}.{weight,scale}`` checkpoint names, and the native
    ``process_weights_after_loading`` performs the block-scale and layout
    post-processing before the bundle export reads the loaded tensors.
    """

    def __init__(
        self,
        checkpoint: MXFP4CheckpointDescription | V4CheckpointDescription,
        vllm_config,
    ) -> None:
        # The base owner is duck-typed on the description: model_layers,
        # layer_indices and swiglu_limit drive construction; the ModelSlim
        # scale fields are never read on this path.
        super().__init__(checkpoint, vllm_config)  # type: ignore[arg-type]

    def weight_views(self) -> tuple["QuantizedExpertWeights", ...]:
        """MXFP4 experts export no native dynamic-quant views.

        The native layered GMM executor consumes ``QuantizedExpertWeights``
        (per-channel W4A8/W8A8 with compensation biases). MXFP4-E8M0 block
        scales have no such representation, so the routed owner reports an
        empty view directory: ``get_quantized_expert_weights`` then explains
        the native backend's unsupported-format failure, while the MegaFFN
        service consumes the exported ``ExpertWeightBundle`` contract.
        """
        return ()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""Ascend CAM device and explicitly supported model selection."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from afd_plugin.ffn_faas.platforms.npu.model import (
        CAMRoutedModel,
        RoutedModelAdapter,
    )

MODELSLIM_DESCRIPTION = "quant_model_description.json"
MXFP4_INDEX = "model.safetensors.index.json"


def _describe_checkpoint(model_path: Path) -> RoutedModelAdapter:
    """Select the one qualified checkpoint format; others fail on CPU.

    The ModelSlim W4A8_DYNAMIC export and the MXFP4-E8M0 export share the
    native construction and loader; each description keeps its own strict
    checkpoint contract, so an incompatible directory fails before any
    device allocation instead of inside the native loader.
    """
    if (model_path / MODELSLIM_DESCRIPTION).is_file():
        from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_model import (
            V4CheckpointDescription,
            V4ModelAdapter,
        )

        return V4ModelAdapter(V4CheckpointDescription.read(model_path))
    if (model_path / MXFP4_INDEX).is_file():
        from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_mxfp4 import (
            MXFP4CheckpointDescription,
            V4MXFP4ModelAdapter,
        )

        return V4MXFP4ModelAdapter(MXFP4CheckpointDescription.read(model_path))
    raise ValueError(
        "unsupported V4 FFN checkpoint: expected a ModelSlim W4A8_DYNAMIC export "
        f"({MODELSLIM_DESCRIPTION}) or the MXFP4-E8M0 export ({MXFP4_INDEX} with "
        "expert_dtype=fp4)"
    )


def get_model(model_path: Path, ffn_ranks: int, ffn_rank: int) -> CAMRoutedModel:
    """Select a qualified checkpoint format; incompatible checkpoints fail on CPU.

    This is a loading boundary, not a model registry or multi-model support
    claim. Both formats require the existing V4 HF configuration; the ModelSlim
    export feeds the native W4A8 layered executor, the MXFP4 export feeds the
    MegaFFN service through the shared ExpertWeightBundle producer.
    """
    from afd_plugin.ffn_faas.platforms.npu.model import CAMRoutedModel

    adapter = _describe_checkpoint(Path(model_path))
    return CAMRoutedModel(adapter, ffn_ranks, ffn_rank)

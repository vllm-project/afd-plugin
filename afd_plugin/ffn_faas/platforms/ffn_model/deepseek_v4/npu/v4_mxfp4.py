# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the aFD plugin project
"""CPU-only checkpoint description and loading adapter for V4 MXFP4-E8M0.

Keep checkpoint names intact. Device loading must delegate the MXFP4 unpacking,
block-scale layout and any packed conversion to the pinned Ascend loader and its
``process_weights_after_loading``; this description does not allocate tensors or
initialize native runtime state. The export contract shared with vLLM serve is
the ``ExpertWeightBundle`` producer, not the native W4A8 dynamic-quant views.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from afd_plugin.ffn_faas.platforms.npu.model import RoutedWeightOwner

PACKED_WEIGHTS_PER_BYTE = 2
PROJECTIONS_PER_EXPERT = 3
SOURCE_PARAMETERS_PER_PROJECTION = 2
MXFP4_SCALE_GROUP_SIZE = 32
MXFP4_SCALE_GROUPS_PER_PAIR = 2
WEIGHT_BLOCK_SIZE = [128, 128]


@dataclass(frozen=True)
class MXFP4CheckpointDescription:
    """The MXFP4-E8M0 DeepSeek-V4 Flash routed-expert checkpoint contract."""

    root: Path
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    model_layers: int
    hash_layers: int
    routed_scaling_factor: float
    swiglu_limit: float
    weight_map: Mapping[str, str]
    routed_weight_map: Mapping[str, str]

    @property
    def layer_indices(self) -> tuple[int, ...]:
        # Same main-model routed contract as the ModelSlim description: the
        # pinned V4 decoder constructs routed MoE on every retained layer.
        # MTP layers ("mtp.*" names) are outside this service's contract.
        return tuple(range(self.model_layers))

    @classmethod
    def read(cls, model_path: str | Path) -> MXFP4CheckpointDescription:
        root = Path(model_path).resolve(strict=True)
        names = ("config.json", "model.safetensors.index.json")
        for name in names:
            if not (root / name).is_file():
                raise ValueError(f"V4 MXFP4 checkpoint is missing its {name}")
        raw = {name: (root / name).read_bytes() for name in names}
        config, index = (json.loads(raw[name]) for name in names)
        if config["architectures"] != ["DeepseekV4ForCausalLM"]:
            raise ValueError("V4 FFN weights require DeepseekV4ForCausalLM")
        if config["hidden_act"] != "silu" or config["scoring_func"] != "sqrtsoftplus":
            raise ValueError("V4 FFN adapter requires SiLU and sqrtsoftplus routing")
        if config.get("torch_dtype", "bfloat16") != "bfloat16":
            raise ValueError("V4 FFN activation contract requires BF16")
        if config.get("expert_dtype") != "fp4":
            raise ValueError("this adapter requires expert_dtype=fp4 (MXFP4)")
        quantization = config.get("quantization_config")
        if not isinstance(quantization, dict):
            raise ValueError("V4 MXFP4 checkpoint requires a quantization_config")
        if (
            quantization.get("quant_method") != "fp8"
            or quantization.get("fmt") != "e4m3"
            or quantization.get("scale_fmt") != "ue8m0"
        ):
            raise ValueError(
                "V4 MXFP4 experts require fp8 e4m3 weights with ue8m0 scales"
            )
        if list(quantization.get("weight_block_size", ())) != WEIGHT_BLOCK_SIZE:
            raise ValueError(
                f"V4 MXFP4 experts require weight_block_size={WEIGHT_BLOCK_SIZE}"
            )

        def positive(name: str) -> int:
            value = config[name]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"V4 checkpoint {name} must be a positive integer")
            return value

        hidden_size = positive("hidden_size")
        intermediate_size = positive("moe_intermediate_size")
        # The MegaFFN layout stores two E8M0 groups per K/64 entry,
        # without padding. Both dimensions serve as K in an expert projection.
        scale_pair_size = MXFP4_SCALE_GROUP_SIZE * MXFP4_SCALE_GROUPS_PER_PAIR
        if hidden_size % scale_pair_size or intermediate_size % scale_pair_size:
            raise ValueError(
                "V4 MXFP4 requires hidden_size and moe_intermediate_size "
                f"divisible by {scale_pair_size}"
            )

        layers = positive("num_hidden_layers")
        experts = positive("n_routed_experts")
        top_k = positive("num_experts_per_tok")
        hash_layers = config["num_hash_layers"]
        if (
            not isinstance(hash_layers, int)
            or isinstance(hash_layers, bool)
            or not 0 <= hash_layers <= layers
            or top_k > experts
        ):
            raise ValueError("invalid V4 Hash layer or routed top-k count")
        scale, limit = (
            float(config["routed_scaling_factor"]),
            float(config["swiglu_limit"]),
        )
        if (
            not math.isfinite(scale)
            or scale <= 0
            or not math.isfinite(limit)
            or limit < 0
        ):
            raise ValueError("invalid V4 routed scale or SwiGLU limit")
        mapping = index["weight_map"]
        if not isinstance(mapping, dict) or not all(
            isinstance(name, str) and isinstance(shard, str)
            for name, shard in mapping.items()
        ):
            raise ValueError("invalid V4 safetensors weight index")
        for shard in set(mapping.values()):
            # Lexical containment, not physical: the qualified export may keep
            # its shards as symlinks into the original weights tree (the vLLM
            # serve loader follows them). Traversal, subdirectory and absolute
            # shard names stay rejected before any device allocation.
            shard_path = root / shard
            if shard_path.parent != root or not shard_path.exists():
                raise ValueError("V4 checkpoint shard is outside its root")
        routed = {}
        for name, shard in mapping.items():
            match = re.fullmatch(
                r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(weight|scale)",
                name,
            )
            if match is None or int(match[1]) >= layers:
                continue
            if int(match[2]) >= experts:
                raise ValueError(f"V4 routed expert is outside the model: {name}")
            routed[name] = shard
        # Fail before device allocation, including missing block scales. This
        # checks source names; the native loader owns the packed mapping.
        for layer in range(layers):
            for expert in range(experts):
                for projection in ("w1", "w2", "w3"):
                    for suffix in ("weight", "scale"):
                        name = (
                            f"layers.{layer}.ffn.experts.{expert}.{projection}.{suffix}"
                        )
                        if name not in routed:
                            raise ValueError(
                                f"V4 routed checkpoint tensor is missing: {name}"
                            )
        return cls(
            root,
            hidden_size,
            intermediate_size,
            experts,
            top_k,
            layers,
            hash_layers,
            scale,
            limit,
            MappingProxyType(mapping),
            MappingProxyType(routed),
        )


class V4MXFP4ModelAdapter:
    """Interpret the validated V4 Flash MXFP4-E8M0 routed-expert contract."""

    # Loaded MXFP4 experts export ExpertWeightBundle views for the MegaFFN
    # service; the native layered GMM executor has no dynamic-quant views.
    quantized_view_note = (
        "MXFP4-E8M0 experts export ExpertWeightBundle only; the native layered "
        "GMM executor requires a ModelSlim W4A8_DYNAMIC checkpoint (use "
        "ffn_compute_backend=mega_ffn)"
    )

    def __init__(self, checkpoint: MXFP4CheckpointDescription) -> None:
        self.checkpoint = checkpoint
        self._sources: dict[int, list[tuple[int, str, str]]] = {
            layer: [] for layer in checkpoint.layer_indices
        }
        for name, shard in checkpoint.routed_weight_map.items():
            fields = name.split(".", 5)
            layer = int(fields[1])
            if layer in self._sources:
                self._sources[layer].append((int(fields[4]), name, shard))

    @property
    def root(self) -> Path:
        return self.checkpoint.root

    @property
    def layer_indices(self) -> tuple[int, ...]:
        return self.checkpoint.layer_indices

    @property
    def num_experts(self) -> int:
        return self.checkpoint.num_experts

    @property
    def routed_scaling_factor(self) -> float:
        # The checkpoint's true model factor. Compute backends derive their
        # own FFN-side scaling from the gate-placement premise; this value
        # documents the model contract in every exported bundle.
        return self.checkpoint.routed_scaling_factor

    def estimated_parameter_bytes(self, local_experts: int) -> int:
        # The resource replaces this estimate with actual storage after loading.
        checkpoint = self.checkpoint
        hidden, intermediate = checkpoint.hidden_size, checkpoint.intermediate_size
        matrices = (
            PROJECTIONS_PER_EXPERT * hidden * intermediate // PACKED_WEIGHTS_PER_BYTE
        )
        # One E8M0 byte per K-axis group: W13 is [2I, H], W2 is [H, I].
        w13_scales = 2 * intermediate * (hidden // MXFP4_SCALE_GROUP_SIZE)
        w2_scales = hidden * (intermediate // MXFP4_SCALE_GROUP_SIZE)
        return len(checkpoint.layer_indices) * local_experts * (
            matrices + w13_scales + w2_scales
        )

    def local_sources(
        self, layer_index: int, owned: frozenset[int]
    ) -> list[tuple[str, str]]:
        selected = [
            (name, shard)
            for expert, name, shard in self._sources[layer_index]
            if expert in owned
        ]
        required = (
            len(owned) * PROJECTIONS_PER_EXPERT * SOURCE_PARAMETERS_PER_PROJECTION
        )
        if len(selected) != required:
            raise ValueError("V4 layer is missing local native source parameters")
        return selected

    def create_owner(self, config: VllmConfig) -> RoutedWeightOwner:
        from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_mxfp4_weights import (
            V4MXFP4RoutedWeightOwner,
        )

        return V4MXFP4RoutedWeightOwner(self.checkpoint, config)

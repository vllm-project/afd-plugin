# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Routed parameter lifetime for the existing Ascend CAM model seam.

Model adapters supply checkpoint names and native construction at load time.
The mature runtime borrows cached weight views, without per-step adaptation:
ModelSlim W4A8 exports native dynamic-quant views for the layered executor;
MXFP4-E8M0 exports none and serves through the bundle producer.
This module is CPU-importable; native dependencies are loaded inside load().
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from afd_plugin.ffn_faas.model_utils import parameter_storage_bytes
from afd_plugin.ffn_faas.platforms.npu.settings import validate_native_expert_map

if TYPE_CHECKING:
    import torch
    from torch import nn
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        ExpertWeightBundle,
        QuantizedExpertWeights,
    )


class RoutedWeightOwner(Protocol):
    """Native routed modules retained until CAM and compute groups retire."""

    def create_layer(self, layer_index: int) -> nn.Module: ...
    def routed_experts(self, layer_index: int) -> RoutedExperts: ...
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]: ...
    def finish_layer(self, layer_index: int) -> None: ...
    def weight_views(self) -> tuple[QuantizedExpertWeights, ...]: ...
    def parameters(self) -> Iterator[nn.Parameter]: ...


class RoutedModelAdapter(Protocol):
    """Only facts and loading hooks consumed by this CAM integration."""

    @property
    def root(self) -> Path: ...
    @property
    def layer_indices(self) -> tuple[int, ...]: ...
    @property
    def num_experts(self) -> int: ...
    @property
    def routed_scaling_factor(self) -> float: ...
    def estimated_parameter_bytes(self, local_experts: int) -> int: ...
    def local_sources(
        self, layer_index: int, owned: frozenset[int]
    ) -> list[tuple[str, str]]: ...
    def create_owner(self, config: VllmConfig) -> RoutedWeightOwner: ...


class CAMRoutedModel:
    """Own loading and native resources; lend the existing runtime its views."""

    def __init__(
        self, adapter: RoutedModelAdapter, ffn_ranks: int, ffn_rank: int
    ) -> None:
        if ffn_ranks <= 0 or adapter.num_experts % ffn_ranks:
            raise ValueError("routed experts must divide across F ranks")
        if not 0 <= ffn_rank < ffn_ranks:
            raise ValueError("FFN rank is outside the F-only loading world")
        self.adapter, self.ffn_ranks, self.ffn_rank = adapter, ffn_ranks, ffn_rank
        self.local_experts = adapter.num_experts // ffn_ranks
        self._owner: RoutedWeightOwner | None = None
        self._views: tuple[QuantizedExpertWeights, ...] | None = None
        self._loading = False
        self._loaded = False
        self._parameter_bytes = adapter.estimated_parameter_bytes(self.local_experts)

    @property
    def root(self) -> Path:
        return self.adapter.root

    @property
    def parameter_bytes(self) -> int:
        return self._parameter_bytes

    @property
    def native_view(self) -> tuple[QuantizedExpertWeights, ...]:
        if not self._loaded or self._views is None:
            raise RuntimeError("FFN weights have not been loaded")
        return self._views

    @property
    def native_owner(self) -> RoutedWeightOwner:
        if not self._loaded or self._owner is None:
            raise RuntimeError("native routed parameters have not finished loading")
        return self._owner

    def offload_loader_to_cpu(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """Offload every loader parameter through the native owner's views.

        This model is not an ``nn.Module``: the packed native owner owns the
        parameters and torch recursion would skip or mishandle them. The
        MegaFFN PD startup calls this to drop the loader copies from the NPU
        once the packed service weights exist.
        """
        for parameter in self.native_owner.parameters():
            parameter.data = fn(parameter.data)

    def load(
        self,
        device: torch.device,
        vllm_config: VllmConfig,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        if self._loading or self._owner is not None or self._loaded:
            raise RuntimeError("FFN weights are already loading or loaded")
        self._loading = True
        try:
            self._load_native(device, vllm_config, progress)
        finally:
            self._loading = False

    def _load_native(
        self,
        device: torch.device,
        config: VllmConfig,
        progress: Callable[[int, int], None] | None,
    ) -> None:
        import torch
        from safetensors import safe_open
        from vllm.config import set_current_vllm_config
        from vllm.distributed.parallel_state import get_ep_group

        group = get_ep_group()
        if group.world_size != self.ffn_ranks or group.rank_in_group != self.ffn_rank:
            raise ValueError("native expert group differs from the F world")
        adapter = self.adapter
        total = len(adapter.layer_indices) * self.local_experts
        completed = 0
        with set_current_vllm_config(config):
            with torch.device(device):
                owner = adapter.create_owner(config)
            # A partial layer/packing failure must leave its owner reachable.
            self._owner = owner
            for layer_index in adapter.layer_indices:
                with torch.device(device):
                    owner.create_layer(layer_index)
                routed = owner.routed_experts(layer_index)
                if routed.local_num_experts != self.local_experts:
                    raise ValueError(
                        "native local expert count differs from the F topology"
                    )
                mapping = routed.expert_map
                owned = validate_native_expert_map(
                    num_experts=adapter.num_experts,
                    ffn_ranks=self.ffn_ranks,
                    ffn_rank=self.ffn_rank,
                    expert_map=mapping.cpu().tolist() if mapping is not None else None,
                )
                selected = adapter.local_sources(layer_index, owned)
                with ExitStack() as stack:
                    readers = {
                        shard: stack.enter_context(
                            safe_open(
                                str(adapter.root / shard), framework="pt", device="cpu"
                            )
                        )
                        for shard in sorted({shard for _, shard in selected})
                    }
                    owner.load_weights(
                        (name, readers[shard].get_tensor(name))
                        for name, shard in selected
                    )
                    owner.finish_layer(layer_index)
                    # Startup-only fence: source mappings and packing temporaries
                    # can retire before the next layer, and progress means packed.
                    torch.npu.synchronize(device)
                completed += len(owned)
                if progress is not None:
                    progress(completed, total)
            views = owner.weight_views()
            # Dynamic-quant formats (ModelSlim W4A8) expose native executor
            # views; they must cover every routed layer. MXFP4-E8M0 exports
            # no such views and serves through the bundle producer instead.
            if (
                views
                and tuple(view.layer_idx for view in views) != adapter.layer_indices
            ):
                raise ValueError("native views do not match the routed model layers")
            self._views = views
            self._parameter_bytes = parameter_storage_bytes(owner)
        self._loaded = True

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.adapter.layer_indices

    def get_mxfp_expert_layers(self) -> dict[int, Any]:
        raise NotImplementedError(
            "the standalone FaaS model exposes no native MXFP4 layer "
            "directory; MXFP4-E8M0 checkpoints serve through expert weight "
            "bundles and the MegaFFN service backend"
        )

    def get_quantized_expert_weights(self) -> tuple[list[QuantizedExpertWeights], str]:
        views = list(self.native_view)
        if views:
            return views, ""
        # An empty view directory is a format statement, not a loading failure:
        # MXFP4-E8M0 experts serve through the bundle producer, and the native
        # backend fails fast on this reason instead of misreading the format.
        return [], getattr(
            self.adapter,
            "quantized_view_note",
            "loaded checkpoint exports no native dynamic-quant expert views",
        )

    def get_expert_weight_bundles(self) -> dict[int, ExpertWeightBundle]:
        """Export loaded routed experts as backend-agnostic bundles.

        The FaaS adapter shares the model-side bundle producer so vllm serve
        and FaaS export identical contracts. The ModelSlim W4A8 checkpoint is
        rejected by that producer, so the native layered executor remains its
        only compute backend; the MXFP4-E8M0 checkpoint exports bundles the
        MegaFFN service consumes, matching the vLLM serve loading chain.
        """
        from types import SimpleNamespace

        from afd_plugin.model_executor.ffn.npu.expert_weights import (
            expert_weight_bundle,
        )

        owner = self.native_owner
        return {
            layer_index: expert_weight_bundle(
                layer_index,
                # The producer reads moe.experts.{routed_experts, moe_config,
                # _shared_experts}. FaaS constructs no shared experts.
                SimpleNamespace(
                    experts=SimpleNamespace(
                        routed_experts=owner.routed_experts(layer_index),
                        moe_config=owner.routed_experts(layer_index).moe_config,
                        _shared_experts=None,
                    )
                ),
                routed_scaling_factor=self.adapter.routed_scaling_factor,
            )
            for layer_index in self.adapter.layer_indices
        }

    def release_expert_weight_layers(self, layers: tuple[int, ...]) -> None:
        """Withdraw owner tensors after the backend has copied every layer."""
        from afd_plugin.model_executor.ffn.npu.expert_weights import (
            release_routed_expert_weights,
        )

        owner = self.native_owner
        release_routed_expert_weights(
            layers,
            {
                layer_index: owner.routed_experts(layer_index)
                for layer_index in self.adapter.layer_indices
            },
        )

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        group_list: torch.Tensor | None,
        dynamic_scales: torch.Tensor | None,
    ) -> torch.Tensor:
        raise RuntimeError("standalone CAM requires the native layered W4A8 executor")

    def close(self) -> None:
        """The backend retires execution and its compute environment first."""
        if self._loading:
            raise RuntimeError("cannot close FFN weights during loading")
        self._views = None
        self._owner = None
        self._loaded = False

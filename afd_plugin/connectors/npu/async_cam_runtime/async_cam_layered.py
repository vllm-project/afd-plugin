# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NPU Async CAM compute: independent Layered and Mega native calls."""

from __future__ import annotations

from typing import cast

import torch

from afd_plugin.model_executor.ffn.npu.expert_weights import (
    QuantizedExpertWeights,
    validate_expert_weights,
)

CAM_LAYER_INDEX = 2


class AsyncCAMLayeredExecutor:
    """Device-controlled Layered FFN; retains only compute tensors and mappings."""

    def __init__(self, layers: list[QuantizedExpertWeights]) -> None:
        layers = validate_expert_weights(layers)
        self.layer_ids = tuple(layer.layer_idx for layer in layers)
        first = layers[0]
        self.w13 = [layer.w13 for layer in layers]
        self.w2 = [layer.w2 for layer in layers]
        self.w13_scale = [layer.w13_scale for layer in layers]
        self.w2_scale = [layer.w2_scale for layer in layers]
        self.quantization = first.quantization
        self.w13_bias: list[torch.Tensor]
        self.w2_bias: list[torch.Tensor]
        if first.quantization == "W8A8":
            self.w13_bias = []
            # The existing W2 binding requires a bias for each layer. Symmetric
            # W8A8 has none: share one zero INT32 tensor across the entire table.
            # Adding zero preserves the integer accumulator without changing
            # the native binding or allocating compensation per model layer.
            zero_bias = torch.zeros_like(first.w2_scale, dtype=torch.int32)
            self.w2_bias = [zero_bias] * len(layers)
        else:
            self.w13_bias = [cast(torch.Tensor, layer.w13_bias) for layer in layers]
            self.w2_bias = [cast(torch.Tensor, layer.w2_bias) for layer in layers]
        self.per_channel = first.per_channel
        # W4A8 applies the model limit; W8A8 keeps its unclipped computation.
        self.swiglu_limit = first.swiglu_limit
        self.applied_swiglu_limit = (
            first.swiglu_limit if first.quantization == "W4A8" else 0.0
        )
        self.output_dtype = first.output_dtype
        self.routed_scaling_factor = first.routed_scaling_factor
        self.layer_id_to_slot = None
        if self.layer_ids != tuple(range(len(layers))):
            mapping = [-1] * (self.layer_ids[-1] + 1)
            for slot, layer_idx in enumerate(self.layer_ids):
                mapping[layer_idx] = slot
            self.layer_id_to_slot = torch.tensor(
                mapping,
                dtype=torch.int64,
                device=first.w13.device,
            )
        # Resolve both operators once, before dispatch can receive work.
        self.w13_op = torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered
        self.w2_op = torch.ops.afd_ascend.grouped_matmul_layered

    def __call__(
        self,
        hidden_states: torch.Tensor,
        dynamic_scales: torch.Tensor,
        group_list: torch.Tensor,
        batch_info: torch.Tensor,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        layer_index = batch_info[CAM_LAYER_INDEX : CAM_LAYER_INDEX + 1]
        if self.layer_id_to_slot is not None:
            layer_index = self.layer_id_to_slot.index_select(0, layer_index)
        else:
            # The CANN tiling path checks the storage shape. A slice still
            # carries batch_info's larger storage, so materialize one element.
            layer_index = layer_index.clone()
        activation, scale = self.w13_op(
            hidden_states,
            self.w13,
            self.w13_scale,
            self.w13_bias,
            dynamic_scales,
            group_list,
            layer_index,
            dequant_mode=0 if self.per_channel else 1,
            quant_mode=0,
            group_list_type=1,
            swiglu_limit=self.applied_swiglu_limit,
        )
        output = self.w2_op(
            [activation],
            self.w2,
            self.w2_bias,
            self.w2_scale,
            layer_index,
            group_list,
            per_token_scale=scale,
            group_list_type=1,
            split_item=3,
            output_dtype=self.output_dtype,
        )[0]
        if retained_tensors is not None:
            # A graph session owns these capture-time addresses through its
            # last replay. Eager calls retain only the usual stream lifetimes.
            retained_tensors.extend((layer_index, activation, scale, output))
        if self.routed_scaling_factor != 1.0:
            output.mul_(self.routed_scaling_factor)
        return output


class AsyncCAMBF16Executor:
    """V2-Lite BF16 variant of the device-selected CAM layered FFN.

    Keep all BF16 layers resident. GMM uses per-group counts, with
    zero rows for layers outside this transaction.
    No host read of the layer index or expert counts is needed.
    """

    def __init__(
        self, layer_ids: tuple[int, ...], owners: list[torch.nn.Module], capacity: int
    ) -> None:
        if layer_ids != tuple(range(1, 27)) or len(owners) != len(layer_ids):
            raise ValueError("V2-Lite CAM requires all 26 MoE layers")
        first = owners[0].w13_weight
        self.experts = first.shape[0]
        if self.experts * len(owners) > 1024:
            raise ValueError("BF16 GMM exceeds 1024 groups")
        self.layer_ids = layer_ids

        def pack(name: str, k: int, n: int) -> torch.Tensor:
            # AscendUnquantizedFusedMoEMethod already transposed the matrices.
            # Repoint each loaded parameter, retaining a single weight copy.
            weights = torch.empty(
                (len(owners) * self.experts, k, n),
                dtype=torch.bfloat16,
                device=first.device,
            )
            for owner, view in zip(owners, weights.split(self.experts), strict=True):
                param = getattr(owner, name)
                if param.dtype != weights.dtype or param.shape != view.shape:
                    raise ValueError(f"Invalid {name}: {param.dtype} {param.shape}")
                view.copy_(param.detach())
                param.data = view
            return weights

        self.w13 = pack("w13_weight", 2048, 2816)
        self.w2 = pack("w2_weight", 1408, 2048)
        self.signature = (
            f"bf16-counts:{capacity}:{self.w13.shape}:{self.w2.shape}:{layer_ids}"
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        dynamic_scales: torch.Tensor,
        group_list: torch.Tensor,
        batch_info: torch.Tensor,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        import torch_npu

        from .async_cam_bf16 import dense_groups

        layer = batch_info[CAM_LAYER_INDEX : CAM_LAYER_INDEX + 1]
        counts = dense_groups(group_list, layer, self.w13.shape[0])

        def gmm(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            return torch_npu.npu_grouped_matmul(
                [x],
                [weights],
                group_list=counts,
                split_item=2,
                group_list_type=1,
                group_type=0,
            )[0]

        gate_up = gmm(hidden_states, self.w13)
        activation = torch_npu.npu_swiglu(gate_up)
        output = gmm(activation, self.w2)
        if retained_tensors is not None:
            retained_tensors.extend((counts, gate_up, activation, output))
        return output


def _load_layered_library(path):
    import ctypes
    import re

    try:
        lib = ctypes.CDLL(str(path))
        identity = lib.afd_layered_identity_v1
        identity.argtypes = []
        identity.restype = ctypes.c_char_p
        build = identity()
        if not build or not re.fullmatch(rb"910B3:v1:[0-9a-f]{64}", build):
            raise RuntimeError("Incompatible Layered BF16 target or ABI")
        enqueue = lib.afd_layered_enqueue_v1
        enqueue.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int]
        enqueue.restype = ctypes.c_int
        return enqueue, build.decode("ascii")
    except (OSError, AttributeError) as exc:
        raise RuntimeError("Cannot load Layered BF16 v1 library") from exc


def _validate_layered_weights(owners, device, get_format):
    for owner in owners:
        for name, k, n in (("w13_weight", 2048, 2816), ("w2_weight", 1408, 2048)):
            param = getattr(owner, name)
            if (
                param.dtype != torch.bfloat16
                or param.device != device
                or param.shape != (16, k, n)
                or int(get_format(param)) != 2
            ):
                raise ValueError(f"Expected ND BF16 {name} with shape {(16, k, n)}")


class AsyncCAMLayeredBF16Executor:
    """A2 BF16 port of the two device-indexed CAM layered operators."""

    def __init__(
        self, layer_ids: tuple[int, ...], owners: list[torch.nn.Module], capacity: int
    ) -> None:
        from pathlib import Path

        import torch_npu

        if layer_ids != tuple(range(1, 27)) or len(owners) != 26:
            raise ValueError("V2-Lite CAM requires all 26 MoE layers")
        self.layer_ids = layer_ids
        self.device = owners[0].w13_weight.device
        if self.device.type != "npu":
            raise ValueError("Expected NPU BF16 weights")
        if torch.npu.get_device_name(self.device) != "Ascend910B3":
            raise ValueError("Layered BF16 requires Ascend910B3")
        self.enqueue, build = _load_layered_library(
            Path(__file__).resolve().parents[3] / "_layered_bf16.so"
        )
        # Check both projections on every layer before changing any parameter.
        _validate_layered_weights(owners, self.device, torch_npu.get_npu_format)
        self.weights: list[torch.Tensor] = []

        def pack(name: str, k: int, n: int) -> torch.Tensor:
            ptrs = []
            for owner in owners:
                param = getattr(owner, name)
                if name == "w13_weight":
                    # Pair gate/up 128-column tiles and store in BF16 NZ.
                    packed = (
                        param.detach()
                        .reshape(16, k, 2, 11, 8, 16)
                        .permute(0, 3, 2, 4, 1, 5)
                        .contiguous()
                    )
                else:
                    packed = param.detach().contiguous()
                param.data = packed
                self.weights.append(packed)
                ptrs.append(packed.data_ptr())
            # ListTensorDesc: first uint64 gives pointer-table offset in bytes.
            return torch.tensor([8, *ptrs], dtype=torch.int64, device=self.device)

        self.w13 = pack("w13_weight", 2048, 2816)
        self.w2 = pack("w2_weight", 1408, 2048)
        self.signature = f"bf16-layered:{build}:{capacity}:16:{layer_ids}"

    def __call__(
        self,
        hidden_states: torch.Tensor,
        dynamic_scales: torch.Tensor,
        group_list: torch.Tensor,
        batch_info: torch.Tensor,
        *,
        retained_tensors: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = hidden_states
        if (
            x.ndim != 2
            or not (0 < x.shape[0] <= 256 or x.shape[0] == 4096)
            or x.shape[1] != 2048
            or x.dtype != torch.bfloat16
            or group_list.numel() != 16
            or group_list.dtype != torch.int64
            or batch_info.numel() <= CAM_LAYER_INDEX
            or batch_info.dtype != torch.int64
            or any(
                t.device != self.device or not t.is_contiguous()
                for t in (x, group_list, batch_info)
            )
        ):
            raise ValueError(
                f"Invalid CAM BF16 payload {x.shape}/{x.dtype} "
                f"{group_list.shape}/{group_list.dtype} "
                f"{batch_info.shape}/{batch_info.dtype}"
            )
        capacity = x.shape[0]
        tmp = x.new_empty((capacity, 2816))
        act = x.new_empty((capacity, 1408))
        output = torch.empty_like(x)
        stream = torch.npu.current_stream(self.device)
        layer = batch_info.view(-1)[CAM_LAYER_INDEX:]
        if self.enqueue(
            stream.npu_stream,
            x.data_ptr(),
            self.w13.data_ptr(),
            self.w2.data_ptr(),
            group_list.data_ptr(),
            layer.data_ptr(),
            tmp.data_ptr(),
            act.data_ptr(),
            output.data_ptr(),
            capacity,
        ):
            raise RuntimeError("Failed to enqueue CAM layered BF16 kernels")
        if retained_tensors is not None:
            retained_tensors.extend((tmp, act, output))
        return output

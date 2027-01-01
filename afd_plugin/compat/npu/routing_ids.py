# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Opaque boundary for profile and benchmark expert-ID balancing."""

from __future__ import annotations

import torch
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op


def _afd_in_profile_run() -> bool:
    """Read the flag at execution time; never snapshot it at import time."""
    # Lazy: vllm_ascend is unavailable on hosts that only collect unit tests.
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    return bool(_EXTRA_CTX.in_profile_run)


def _force_balanced_topk_ids(
    topk_ids: torch.Tensor, *, num_logical_experts: int
) -> torch.Tensor:
    """Overwrite ``topk_ids`` with a balanced logical-ID layout, in place."""
    balanced = torch.arange(topk_ids.numel(), device=topk_ids.device, dtype=torch.int64)
    topk_ids.copy_(
        balanced.reshape(topk_ids.shape)
        .remainder(num_logical_experts)
        .to(topk_ids.dtype)
    )
    return topk_ids


def _remote_force_eplb_ids(ids: torch.Tensor, num_experts: int) -> torch.Tensor | None:
    """Use Ascend's synthetic routes with the remote FFN expert placement."""
    extra = get_forward_context().additional_kwargs
    metadata = extra.get("afd_metadata")
    if metadata is None or not ids.numel():
        return None

    # Standalone routing checks have no Ascend worker or initialized config.
    from vllm_ascend.ascend_config import get_ascend_config

    config = get_ascend_config()
    if not config.enable_force_eplb:
        return None

    from vllm_ascend.ops.fused_moe.force_eplb import _build_round_robin_topk

    # The weightless Attention proxy has no local expert group. Use the
    # source rank for Ascend's offset and the destination count for placement.
    connector = metadata.connector
    ep_size, ep_rank = connector.ffn_size, connector.role_rank
    peak = config.force_eplb_peak_to_mean
    # Share across layers of one microbatch without retaining old batch shapes.
    cache = extra.setdefault("afd_force_eplb_topk", {})
    key = (ids.shape, num_experts, ep_size, ep_rank, ids.dtype, ids.device, peak)
    if key not in cache:
        cache[key] = _build_round_robin_topk(
            num_tokens=ids.shape[0],
            top_k=ids.shape[1],
            num_logical_experts=num_experts,
            ep_size=ep_size,
            ep_rank=ep_rank,
            device=ids.device,
            dtype=ids.dtype,
            peak_to_mean=peak,
        )
    return cache[key]


def afd_balance_routing_ids_(
    topk_ids: torch.Tensor,
    num_experts: int,
    force_balance: bool,
) -> None:
    """Balance ``topk_ids`` in place, keeping the profile read inside the op."""
    synthetic = None if force_balance else _remote_force_eplb_ids(topk_ids, num_experts)
    if synthetic is not None:
        topk_ids.copy_(synthetic)
    elif force_balance or _afd_in_profile_run():
        _force_balanced_topk_ids(topk_ids, num_logical_experts=num_experts)


def _afd_balance_routing_ids_fake(
    topk_ids: torch.Tensor,
    num_experts: int,
    force_balance: bool,
) -> None:
    return None


direct_register_custom_op(
    op_name="afd_balance_routing_ids_",
    op_func=afd_balance_routing_ids_,
    mutates_args=["topk_ids"],
    fake_impl=_afd_balance_routing_ids_fake,
)

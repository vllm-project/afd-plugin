# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-safe AFD rank topology helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from afd_plugin.config import AFDConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def topology_from_config(config: AFDConfig) -> tuple[int, int]:
    """Return ``(attention_size, ffn_size)`` for an AFD config."""

    return config.num_attention_ranks, config.num_ffn_ranks


def resolve_role_rank(vllm_config: VllmConfig, config: AFDConfig) -> int:
    """Resolve this worker's connector-independent AFD role rank.

    The resolver linearizes vLLM's global DP rank and local PCP/TP coordinates.
    Connectors receive the result as runtime state and map it to their own
    communication-world rank.
    """

    parallel_config = vllm_config.parallel_config
    dp_size = int(parallel_config.data_parallel_size)
    pcp_size = int(parallel_config.prefill_context_parallel_size)
    tp_size = int(parallel_config.tensor_parallel_size)

    # vLLM's data_parallel_rank is global and already includes any configured
    # data_parallel_start_rank.
    dp_rank = int(parallel_config.data_parallel_rank) if dp_size > 1 else 0
    # Import rank accessors lazily so this topology module remains importable in
    # CPU-only configuration and documentation tests.
    if pcp_size > 1:
        from vllm.distributed.parallel_state import get_pcp_group

        pcp_rank = int(get_pcp_group().rank_in_group)
    else:
        pcp_rank = 0
    if tp_size > 1:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        tp_rank = int(get_tensor_model_parallel_rank())
    else:
        tp_rank = 0

    role_rank = (dp_rank * pcp_size + pcp_rank) * tp_size + tp_rank
    if config.role == "attention":
        role_size = config.num_attention_ranks
    elif config.role == "ffn":
        role_size = config.num_ffn_ranks
    else:
        raise ValueError(f"unknown AFD role {config.role!r}")
    if not 0 <= role_rank < role_size:
        raise ValueError(
            "AFD role rank derived from distributed ranks is out of range: "
            f"role={config.role!r}, dp_rank={dp_rank}, pcp_rank={pcp_rank}, "
            f"tp_rank={tp_rank}, role_size={role_size}",
        )
    return role_rank


__all__ = [
    "resolve_role_rank",
    "topology_from_config",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Config compatibility adjustments for AFD Ascend workers."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    MEGA_CONNECTOR,
    is_afd_async_dp,
    is_v41_attention,
    parse_afd_config,
    uses_shared_engram,
)
from afd_plugin.config_utils import cam_dynamic_quant, cam_version
from afd_plugin.distributed.cam_v2_pd import configured_da_window_count_enabled
from afd_plugin.execution_plan import resolve_execution_plan

if TYPE_CHECKING:
    from vllm.config import VllmConfig

FLASHINFER_ALL2ALLV_BACKEND = "flashinfer_all2allv"


def uses_v41_local_replay(config: VllmConfig) -> bool:
    """V2 shared tables need no per-step DP gather, even with DBO disabled."""
    if not is_v41_attention(config):
        return False
    afd = parse_afd_config(config, validate=False)
    return (
        afd.async_dp
        and afd.compute_gate_on_attention
        and config.speculative_config is None
        and config.parallel_config.tensor_parallel_size == 1
        and cam_version(afd.connector_extra_config, role="attention") == "v2"
        and cam_dynamic_quant(afd.connector_extra_config) == 0
        and (
            uses_shared_engram(config)
            or (
                afd.ffn_compute_backend == "native"
                and config.parallel_config.data_parallel_size == 1
            )
        )
    )


def v41_single_batch_config(config: VllmConfig) -> VllmConfig:
    """Validate Engram and construct native replay for one V4.1 stage."""
    child = copy(config)
    child.parallel_config = copy(config.parallel_config)
    child.parallel_config.enable_dbo = False
    child.parallel_config.ubatch_size = 0
    return child


def uses_serial_microbatch(vllm_config: VllmConfig) -> bool:
    """Return whether the resolved execution plan selects serial microbatch."""
    afd_config = parse_afd_config(vllm_config, validate=False)
    return resolve_execution_plan(vllm_config, afd_config).uses_serial_microbatch


def configure_async_cam_dbo(vllm_config: VllmConfig) -> None:
    """Normalize native ubatching to DBO on every Attention DP size."""
    afd_config = parse_afd_config(vllm_config)
    parallel = vllm_config.parallel_config
    if (
        afd_config.connector not in (AFD_ASYNC_CONNECTOR, MEGA_CONNECTOR)
        or not afd_config.is_attention_server
    ):
        return
    if not parallel.use_ubatching:
        return

    plan = resolve_execution_plan(vllm_config, afd_config)

    if configured_da_window_count_enabled(afd_config) and not plan.uses_dbo:
        # vLLM's explicit DBO mode fixes the width at two. Native ubatching
        # already carries the configured width for the CAM V2 DA connector.
        return

    if (
        afd_config.execution_plan is None
        and parallel.use_ubatching
        and getattr(parallel, "ubatch_size", 0) == 0
    ):
        # Legacy SimpleNamespace callers (e.g. test_runtime_config.py) rely on
        # the original normalization and threshold validation.
        parallel.enable_dbo = True
        if (
            min(
                parallel.dbo_decode_token_threshold,
                parallel.dbo_prefill_token_threshold,
            )
            < parallel.num_ubatches
        ):
            raise ValueError(
                "dbo_decode_token_threshold and dbo_prefill_token_threshold must "
                f"be at least the number of microbatches ({parallel.num_ubatches})."
            )
        return

    if plan.uses_serial_microbatch:
        # Explicit serial microbatch selection must not be normalized to DBO.
        parallel.enable_dbo = False
        if (
            min(
                parallel.dbo_decode_token_threshold,
                parallel.dbo_prefill_token_threshold,
            )
            < parallel.num_ubatches
        ):
            raise ValueError(
                "dbo_decode_token_threshold and dbo_prefill_token_threshold must "
                f"be at least the number of microbatches ({parallel.num_ubatches})."
            )
        return

    if (
        afd_config.execution_plan is None
        and not parallel.enable_dbo
        and getattr(parallel, "ubatch_size", 0) > 1
    ):
        # Explicit --ubatch-size 2 --no-enable-dbo selects serial microbatch.
        return

    parallel.enable_dbo = True
    # Normalizing ubatching happens after ParallelConfig validation.
    # Repeat its native threshold guard so no empty child can be selected.
    if (
        min(
            parallel.dbo_decode_token_threshold,
            parallel.dbo_prefill_token_threshold,
        )
        < parallel.num_ubatches
    ):
        raise ValueError(
            "dbo_decode_token_threshold and dbo_prefill_token_threshold must "
            f"be at least the number of microbatches ({parallel.num_ubatches})."
        )


def uses_async_cam_dbo(vllm_config: VllmConfig) -> bool:
    return is_afd_async_dp(vllm_config) and (
        vllm_config.parallel_config.enable_dbo
        or vllm_config.parallel_config.use_ubatching
    )


def npu_afd_num_ubatches(vllm_config: VllmConfig) -> int:
    parallel_config = vllm_config.parallel_config
    if parallel_config.use_ubatching:
        return int(parallel_config.num_ubatches)
    return 1


def fix_all2all_backend_for_afd(vllm_config: VllmConfig) -> None:
    """Keep configured model SP while preserving the non-SP worker fallback.

    Target Ascend derives SP from ParallelConfig.use_sequence_parallel_moe.
    AscendConfig first applies the effective FlashComm config switch to the
    backend. Preserve that result, including for explicit AFD worker classes.
    Rewriting its all2all backend disables model-owned token sharding even
    when EP/DP/TP requested it. Non-SP workers keep the legacy backend fix.
    """
    parallel_config = vllm_config.parallel_config
    if (
        not parallel_config.use_sequence_parallel_moe
        and parallel_config.all2all_backend != FLASHINFER_ALL2ALLV_BACKEND
    ):
        parallel_config.all2all_backend = FLASHINFER_ALL2ALLV_BACKEND


__all__ = [
    "configure_async_cam_dbo",
    "fix_all2all_backend_for_afd",
    "npu_afd_num_ubatches",
    "uses_async_cam_dbo",
    "uses_serial_microbatch",
    "uses_v41_local_replay",
    "v41_single_batch_config",
]

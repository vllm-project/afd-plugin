# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Validation for AFD features supported by the Ascend runtime.
# Create: 2026-07-09
# Note: Both roles use the Attention TP width when checking A5 source-row capacity.
# History: 2026-07-09 create
"""Validation for AFD features supported by the Ascend runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from afd_plugin.compat.npu.afd_async_mxfp_stack import check_afd_async_mxfp_stack
from afd_plugin.compat.patches.npu.v41_dbo import is_v41_attention, v41_ubatch_error
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    CAMP2P_CONNECTOR,
    MEGA_CONNECTOR,
    AFDConfig,
    parse_afd_config,
    uses_v41_dspark_layout,
)
from afd_plugin.connectors.npu.async_cam_runtime.backend import (
    CAMBackend,
    select_cam_backend,
)
from afd_plugin.connectors.npu.async_cam_runtime.transaction_layout import (
    AFD_ASYNC_MAX_SOURCE_ROWS,
)
from afd_plugin.distributed.cam_v2_pd import (
    configured_da_window_count_enabled,
)
from afd_plugin.validation import cam_receive_capacity

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from afd_plugin.connectors.base import ConnectorExtraInfo


def fail_if_unsupported_npu_afd_features(
    vllm_config: VllmConfig,
    *,
    afd_config: AFDConfig | None = None,
) -> None:
    """Check additional NPU features after common Worker deployment admission."""

    afd_config = afd_config or parse_afd_config(vllm_config)
    is_dsv4 = _is_dsv4_target(vllm_config)
    if afd_config.connector == AFD_ASYNC_CONNECTOR and not is_dsv4:
        raise RuntimeError("Async CAM requires DeepSeek V4 routed experts")
    from afd_plugin.connectors.factory import AFDConnectorFactory

    extra_info = AFDConnectorFactory.parse_connector_extra_info(
        afd_config.connector,
        vllm_config,
    )

    if afd_config.connector == MEGA_CONNECTOR:
        from afd_plugin.connectors.npu.async_mega import validate_mega_config
        from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
            get_mega_model_spec,
        )

        validate_mega_config(vllm_config, afd_config, get_mega_model_spec(vllm_config))
        return

    if afd_config.connector == AFD_ASYNC_CONNECTOR:
        _fail_if_unsupported_npu_afd_async_features(
            vllm_config,
            afd_config,
            extra_info,
        )
        return

    if afd_config.compute_gate_on_attention:
        _fail_if_unsupported_sync_attention_gate(
            vllm_config, afd_config, extra_info, is_dsv4=is_dsv4
        )
    from afd_plugin.connectors.npu.camp2p import CAMP2PExtraInfo

    if not isinstance(extra_info, CAMP2PExtraInfo):
        raise TypeError(
            "CAMP2pAFDConnector requires CAMP2PExtraInfo, got "
            f"{type(extra_info).__name__}",
        )
    extra_info.validate_supported()
    uses_ubatching = vllm_config.parallel_config.use_ubatching
    model_config = vllm_config.model_config
    # Mirror the pinned NPUModelRunner's attention backend selection: a sparse
    # (SFA) or compressor (DSA) configuration selects a backend whose
    # graph-params update is a no-op, so only plain MLA takes the MLA DBO full
    # graph path that owns the merged registry.
    hf_text_config = model_config.hf_text_config
    uses_sparse_mla = hasattr(hf_text_config, "index_topk")
    uses_mla_compressor = hasattr(hf_text_config, "compress_ratios")
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
    uses_mla_dbo_full_graph = (
        uses_ubatching
        and model_config.use_mla
        and not uses_sparse_mla
        and not uses_mla_compressor
        and cudagraph_mode.has_full_cudagraphs()
    )
    if uses_mla_dbo_full_graph and cudagraph_mode.name != "FULL_DECODE_ONLY":
        raise RuntimeError(
            "AFD NPU MLA DBO graph execution requires FULL_DECODE_ONLY",
        )


def _is_dsv4_target(vllm_config: VllmConfig) -> bool:
    """Return whether the target model is DeepSeek V4."""
    model_config = vllm_config.model_config
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        hf_config = getattr(model_config, "hf_text_config", None)
    if hf_config is None:
        return False
    if getattr(hf_config, "model_type", None) == "deepseek_v4":
        return True
    architectures = getattr(hf_config, "architectures", ()) or ()
    return any("DeepseekV4" in str(architecture) for architecture in architectures)


def _fail_if_unsupported_sync_attention_gate(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
    extra_info: object,
    *,
    is_dsv4: bool,
) -> None:
    """Validate the V4 TP=1 routing channel and its two-stage DBO configuration."""

    parallel = vllm_config.parallel_config
    # The routing travels on each rank's own activation, and only the TP=1 shape has
    # been verified end to end; a wider TP would split the activation without a
    # matching routing split on the Attention side.
    if int(parallel.tensor_parallel_size) != 1:
        raise RuntimeError(
            "Attention-side gate is only supported at tensor-parallel size 1; got "
            f"TP={int(parallel.tensor_parallel_size)}",
        )
    if bool(parallel.enable_dbo) or bool(parallel.use_ubatching):
        if int(parallel.num_ubatches) != 2:
            raise RuntimeError(
                "Attention-side gate with the synchronous connector requires "
                f"exactly two microbatches; got {int(parallel.num_ubatches)}",
            )
        # At DP=1 the runtime never builds the ubatch runner, so accepting the
        # configuration here would silently run without overlap.
        if (
            getattr(afd_config, "role", None) == "attention"
            and int(parallel.data_parallel_size) <= 1
        ):
            raise RuntimeError(
                "Attention-side gate with the synchronous connector requires "
                "Attention DP > 1 for DBO/ubatching; at DP=1 the runtime does not "
                "build the ubatch runner and DBO would not run. Got "
                f"DP={int(parallel.data_parallel_size)}",
            )
    if afd_config.connector != CAMP2P_CONNECTOR:
        raise RuntimeError(
            "Attention-side gate is only supported with "
            f"{CAMP2P_CONNECTOR}, got {afd_config.connector!r}",
        )
    if not is_dsv4:
        raise RuntimeError(
            "Attention-side gate is only supported for the DeepSeek V4 target",
        )
    from afd_plugin.connectors.npu.camp2p import CAMP2PExtraInfo

    if not isinstance(extra_info, CAMP2PExtraInfo):
        raise TypeError(
            "CAMP2pAFDConnector requires CAMP2PExtraInfo, got "
            f"{type(extra_info).__name__}",
        )


def _fail_if_unsupported_npu_afd_async_features(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
    extra_info: ConnectorExtraInfo,
) -> None:
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    from afd_plugin.connectors.npu.async_cam import (
        ATTN_RANKS_PER_DP_CONFIG_KEY,
        AFDAsyncExtraInfo,
    )

    if not isinstance(extra_info, AFDAsyncExtraInfo):
        raise TypeError(
            "CAMAsyncAFDConnector requires AFDAsyncExtraInfo, got "
            f"{type(extra_info).__name__}",
        )

    if vllm_config.additional_config.get("mix_placement", False):
        raise RuntimeError(
            "Async CAM uses routed-only expert IDs and does not support mix_placement"
        )

    parallel_config = vllm_config.parallel_config
    speculative_config = vllm_config.speculative_config
    experimental_dspark = uses_v41_dspark_layout(
        vllm_config, afd_config, dynamic_quant=extra_info.dynamic_quant
    )
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    backend = select_cam_backend(pull=extra_info.ffn_mega_moe)
    if get_ascend_device_type() == AscendDeviceType.A5:
        import torch

        if backend is not CAMBackend.REGISTERED_BUFFER:
            raise RuntimeError(
                "Ascend 950 requires the AFD_ASYNC registered-buffer plugin build"
            )
        architectures = vllm_config.model_config.hf_config.architectures
        if architectures not in (
            ["DeepseekV4ForCausalLM"],
            ["AFDDeepseekV4ForCausalLM"],
            ["DeepseekV41ForCausalLM"],
            ["AFDDeepseekV41ForCausalLM"],
        ):
            raise RuntimeError(
                "Ascend 950 Async CAM requires DeepseekV4ForCausalLM "
                "or DeepseekV41ForCausalLM"
            )
        if afd_config.is_ffn_server and parallel_config.tensor_parallel_size != 1:
            raise RuntimeError(
                "Ascend 950 Async CAM requires F TP=1 with static expert parallelism"
            )
        if (
            afd_config.is_ffn_server
            and parallel_config.expert_placement_strategy != "linear"
        ):
            raise RuntimeError(
                "AFD_ASYNC requires linear expert placement on each FFN rank"
            )
        # Match the connector's source window. PCP members share a DP
        # transaction, but only TP divides the configured PA row capacity.
        source_shards = (
            parallel_config.tensor_parallel_size
            if afd_config.is_attention_server and extra_info.cam_v2_pd_role is not None
            else extra_info.attn_ranks_per_dp
        )
        if max_num_batched_tokens > AFD_ASYNC_MAX_SOURCE_ROWS * source_shards:
            raise RuntimeError(
                f"Ascend 950 AFD_ASYNC supports at most {AFD_ASYNC_MAX_SOURCE_ROWS} "
                f"source rows per Attention rank (max_num_batched_tokens="
                f"{max_num_batched_tokens}, source_shards={source_shards})"
            )
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise RuntimeError(
                "Ascend 950 AFD_ASYNC transport requires BF16 activations"
            )
        if extra_info.ffn_mega_moe:
            raise RuntimeError("Ascend 950 AFD_ASYNC requires Push transport")
        if (
            extra_info.dynamic_quant == 0
            and speculative_config is not None
            and not experimental_dspark
        ):
            raise RuntimeError(
                "DeepSeek-V4-Flash MXFP4 requires eager Push without draft models"
            )
        v41_dbo = is_v41_attention(vllm_config)
        if not vllm_config.model_config.enforce_eager:
            # Only V4.1 PA/DA owns the graph transaction operators. The
            # shared FFN and legacy attention roles still require eager mode.
            if not v41_dbo or extra_info.cam_v2_pd_role not in ("pa", "da"):
                raise RuntimeError("Ascend 950 Async CAM requires eager execution")
            cudagraph_mode = str(
                getattr(
                    vllm_config.compilation_config.cudagraph_mode,
                    "name",
                    vllm_config.compilation_config.cudagraph_mode,
                )
                or "NONE"
            ).upper()
            if cudagraph_mode not in ("NONE", "FULL", "FULL_DECODE_ONLY"):
                raise RuntimeError(
                    "Ascend 950 Async CAM graph execution supports only NONE, "
                    "FULL, or FULL_DECODE_ONLY cudagraph_mode; got "
                    f"{cudagraph_mode}"
                )
            if (
                parallel_config.tensor_parallel_size != 1
                or parallel_config.prefill_context_parallel_size != 1
            ):
                raise RuntimeError(
                    "Ascend 950 Async CAM graph execution requires TP=1 and PCP=1"
                )
        cam_v2_da_dbo = (
            afd_config.is_attention_server
            and configured_da_window_count_enabled(afd_config)
        )
        if extra_info.dynamic_quant == 0 and (
            parallel_config.enable_dbo or parallel_config.use_ubatching
        ):
            if v41_dbo:
                if error := v41_ubatch_error(vllm_config):
                    raise RuntimeError(f"V4.1 Async CAM DBO {error}")
            elif not cam_v2_da_dbo:
                raise RuntimeError(
                    "Ascend 950 Async CAM requires eager execution "
                    "without DBO or ubatching"
                )
        if extra_info.dynamic_quant == 0:
            check_afd_async_mxfp_stack()
    elif backend is CAMBackend.REGISTERED_BUFFER:
        raise RuntimeError(
            "The AFD_ASYNC registered-buffer plugin build requires Ascend 950/A5"
        )
    elif extra_info.dynamic_quant != 1:
        raise RuntimeError(
            "DSV4 Flash-INT8 CAMAsyncAFDConnector requires dynamicQuant=1"
        )
    if speculative_config is not None:
        if speculative_config.method == "dspark":
            if (
                not experimental_dspark
                and vllm_config.model_config.hf_text_config.model_type != "deepseek_v4"
            ):
                raise RuntimeError("AFD DSpark supports only DeepSeek-V4 on NPU")
            # The shared MRV2 validator owns PP/CP and static EP constraints.
            # Keep only the additional target/draft restrictions here.
            # Both graphs use the native decode path. Draft capture is owned
            # by native target capture, so draft-only graph mode is unsupported.
            # F keeps its independent TP1 expert execution.
            if (
                speculative_config.draft_parallel_config.tensor_parallel_size
                != parallel_config.tensor_parallel_size
                or (
                    afd_config.is_ffn_server
                    and parallel_config.tensor_parallel_size != 1
                )
            ):
                raise RuntimeError(
                    "AFD DSpark requires matching target/draft TP and F TP=1"
                )
            if (
                afd_config.is_attention_server
                and not speculative_config.enforce_eager
                and vllm_config.model_config.enforce_eager
            ):
                raise RuntimeError("DSpark draft Graph requires target Attention graph")
        elif afd_config.is_attention_server and (
            speculative_config.use_eagle() or speculative_config.uses_draft_model()
        ):
            raise RuntimeError(
                "CAMAsyncAFDConnector does not support native draft models or MTP; "
                "only DSV4 DSpark is supported",
            )

    # Only the legacy protocols size a global receive buffer from this factor.
    # V2 plans PA rows per DP and negotiates DA window counts at startup.
    receive_capacity = (
        cam_receive_capacity() if extra_info.cam_v2_pd_role is None else None
    )
    if speculative_config is not None and speculative_config.method == "dspark":
        draft_hf = speculative_config.draft_model_config.hf_config
        if experimental_dspark and (
            speculative_config.draft_model_config.hf_text_config.n_routed_experts
            % afd_config.num_ffn_ranks
        ):
            raise ValueError("Async CAM requires draft experts divisible by FFN ranks")
        query_rows_per_request = speculative_config.num_speculative_tokens + (
            not getattr(draft_hf, "sample_from_anchor", True)
        )
        draft_rows = vllm_config.scheduler_config.max_num_seqs * query_rows_per_request
        if draft_rows > max_num_batched_tokens:
            raise RuntimeError(
                "AFD DSpark draft query capacity exceeds max_num_batched_tokens: "
                f"{draft_rows} > {max_num_batched_tokens}"
            )
    # Push chunks whole experts. Pull can split one expert across receive rounds.
    if (
        backend is CAMBackend.PUSH
        and receive_capacity is not None
        and receive_capacity < max_num_batched_tokens
    ):
        raise RuntimeError(
            "CAMAsyncAFDConnector requires BATCH_SIZE_FACTOR to allocate at least "
            f"max_num_batched_tokens={max_num_batched_tokens} "
            f"rows; got {receive_capacity}",
        )
    if afd_config.is_attention_server:
        # CAM's per-rank window uses integer division, while replicated TP
        # input layout rounds up; reject capacities whose profile batch overflows.
        if (
            vllm_config.scheduler_config.max_num_batched_tokens
            % extra_info.attn_ranks_per_dp
        ):
            raise RuntimeError(
                "AFD NPU ModelRunnerV2 Async CAM requires max_num_batched_tokens "
                f"divisible by {ATTN_RANKS_PER_DP_CONFIG_KEY}",
            )
        additional_config = vllm_config.additional_config
        if any(
            int(size) > 0
            for size in additional_config.get("finegrained_tp_config", {}).values()
        ):
            raise RuntimeError(
                "AFD NPU ModelRunnerV2 Async CAM does not support finegrained TP",
            )
    if afd_config.is_attention_server and extra_info.cam_v2_pd_role is not None:
        if (
            parallel_config.tensor_parallel_size
            * parallel_config.prefill_context_parallel_size
            != extra_info.attn_ranks_per_dp
        ):
            raise RuntimeError("CAM V2 attn_ranks_per_dp must equal TP * PCP")
    elif (
        afd_config.is_attention_server
        and parallel_config.tensor_parallel_size != extra_info.attn_ranks_per_dp
    ):
        raise RuntimeError(
            "CAMAsyncAFDConnector Attention tensor_parallel_size must equal "
            "attn_ranks_per_dp",
        )
    if vllm_config.model_config.hf_config.n_routed_experts % afd_config.num_ffn_ranks:
        raise ValueError("Async CAM requires routed experts divisible by FFN ranks")


__all__ = ["fail_if_unsupported_npu_afd_features"]

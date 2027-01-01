# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Keep V4.1 bounded replay local to each asynchronous Attention DP."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from vllm.config import CUDAGraphMode
from vllm.v1.utils import CpuGpuBuffer
from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.models.deepseek_v41.decoder_replay_state import (
    DecoderReplayInputs,
    DecoderReplayState,
    _DecoderReplayPlan,
)
from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
from vllm_ascend.worker.v2.model_states.default import AscendModelState

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

    from .ubatch import DeepseekV41UBatchRunner


class AFDDeepseekV41ReplayState(DecoderReplayState):
    # Set only on DBO stages, indexed by persistent request slot. Both stages
    # use the scheduler step's suffix, even if one contains only its prefix.
    parent_starts = None
    global_kept = None

    def stage_replay_starts(self, inputs: DecoderReplayInputs) -> NDArray[np.int32]:
        """Absolute suffix start per request slot, shared by both microbatches."""
        pcp = inputs.pcp_context
        batch = inputs.batch if pcp is None else pcp.global_batch
        n = batch.num_reqs
        reqs = batch.idx_mapping_np[:n]
        starts = np.zeros_like(self.keeps_rows, dtype=np.int32)
        if pcp is None:
            # Decide on the parent so a split request keeps the same tail in
            # both stages. No peer DP can veto a local skip and need its fallback.
            plan = super()._build_replay_plan(inputs)
            if plan.skip_all_local:
                starts[reqs] = batch.seq_lens_np[:n]
                return starts
            trimmed = plan.kept_lens < batch.num_scheduled_tokens[:n]
            starts[reqs] = np.where(trimmed, batch.seq_lens_np[:n] - plan.kept_lens, 0)
            if plan.decoder_replay_floor is not None:
                starts[reqs] = np.maximum(starts[reqs], plan.decoder_replay_floor)
            return starts
        trim = (
            batch.is_prefilling_np[:n]
            & ~self.keeps_rows[reqs]
            & (batch.num_scheduled_tokens[:n] > self.layers.window)
        )
        starts[reqs] = np.where(trim, batch.seq_lens_np[:n] - self.layers.window, 0)
        return starts

    # Native replay sees one stage at a time. Apply the scheduler step's
    # common suffix to both stages, including the front/back PCP requests.
    def _build_replay_plan(self, inputs: DecoderReplayInputs) -> _DecoderReplayPlan:
        if self.parent_starts is None or inputs.batch.is_dummy:
            return super()._build_replay_plan(inputs)

        def retained(batch):
            n = batch.num_reqs
            starts = self.parent_starts[batch.idx_mapping_np[:n]]
            lens = np.diff(batch.query_start_loc_np[: n + 1])
            return np.clip(batch.seq_lens_np[:n] - starts, 0, lens), starts

        local_kept, local_starts = retained(inputs.batch)
        pcp = inputs.pcp_context
        batch = inputs.batch if pcp is None else pcp.global_batch
        self.global_kept, _ = retained(batch)
        has_floor = bool(
            self.parent_starts[batch.idx_mapping_np[: batch.num_reqs]].any()
        )
        compact = has_floor and (
            pcp is not None
            or bool(
                (self.global_kept < batch.num_scheduled_tokens[: batch.num_reqs]).any()
            )
        )
        num_tokens = (
            min(int(self.global_kept.sum()), inputs.batch.num_tokens_after_padding)
            if compact
            else inputs.batch.num_tokens_after_padding
        )
        return _DecoderReplayPlan(
            kept_lens=local_kept,
            replay_inputs=inputs,
            num_tokens=num_tokens,
            requires_compaction=compact,
            uses_pcp_replay=pcp is not None and compact,
            skip_all_local=compact and num_tokens == 0,
            decoder_replay_floor=local_starts if has_floor else None,
        )

    # The native PCP metadata builder recomputes a window per stage.
    # Preserve request ownership using the parent batch's retained rows.
    def _build_replay_pcp_context(
        self, inputs: DecoderReplayInputs, global_kept_lens: np.ndarray
    ) -> AscendPCPAttentionContext:
        if self.parent_starts is not None:
            global_kept_lens = self.global_kept
        return super()._build_replay_pcp_context(inputs, global_kept_lens)

    @contextmanager
    def forward_context(self) -> Iterator[None]:
        from vllm.forward_context import get_forward_context
        from vllm.v1.worker import ubatching

        outer = get_forward_context()
        with super().forward_context():
            inner = get_forward_context()
            inner.additional_kwargs["afd_valid_rows"] = self.num_actual_tokens
            inner.additional_kwargs["afd_metadata"] = outer.additional_kwargs[
                "afd_metadata"
            ]
            inner.no_compile_layers = outer.no_compile_layers
            if not ubatching.dbo_enabled():
                yield
                return
            idx = ubatching.dbo_current_ubatch_id()
            inner.ubatch_idx = idx
            inner.additional_kwargs.update(
                ubatch_idx=idx,
                dbo_enabled=True,
                num_ubatches=outer.additional_kwargs["num_ubatches"],
                afd_v41_stage=outer.additional_kwargs["afd_v41_stage"],
            )
            # Native yield restores the stage's saved context on each handoff.
            stage = ubatching._CURRENT_CONTEXTS[idx]
            stage.forward_context = inner
            try:
                yield
            finally:
                stage.forward_context = outer

    # Upstream source: vllm-ascend 86f638ed289d480cac305f2a94b1fdbfbe74f3b5,
    # models/deepseek_v41/decoder_replay_state.py::DecoderReplayState.prepare.
    # Patch reason: native replay skips async DP or performs a DP all-reduce;
    # independent AFD DPs must plan their retained rows without other replicas.
    # Patch functionality: reuse native row selection/metadata/context/scatter,
    # replacing cross-DP admission with this DP's compaction decision.
    # Signature: matches upstream; no added parameters.
    def prepare(
        self,
        inputs: DecoderReplayInputs,
        mode: CUDAGraphMode,
        *,
        for_capture: bool = False,
    ) -> None:
        self.layers.rows = None
        self.layers.skip_decoder = False
        self.layers.context_factory = None
        self.layers.num_padded_rows = None
        self.replay_pcp_context = None
        self.dp_tokens = None
        self.metadata: dict[str, AscendDSAV41Metadata] = {}
        self._has_floor_metadata = False
        if self.slots is None:
            self._initialize(inputs)
        if for_capture or mode != CUDAGraphMode.NONE or get_mrv2_in_profile_run():
            return
        # ### PATCH START: independent AFD replay batch
        plan = self._build_replay_plan(inputs)
        if plan.skip_all_local:
            # The native skip path still writes full-batch KV. DBO stages
            # also hand off to their peer at each skipped Mega layer.
            self.num_actual_tokens = self.num_tokens = 0
            self.layers.skip_decoder = True
            return
        self.num_actual_tokens = (
            0 if inputs.batch.is_dummy else int(plan.kept_lens.sum())
        )
        self.num_tokens = plan.num_tokens
        if plan.requires_compaction:
            if plan.uses_pcp_replay and inputs.metadata_producer_stream is not None:
                torch.npu.current_stream().wait_stream(inputs.metadata_producer_stream)
            self._prepare_compact_replay(inputs, plan)
        elif plan.decoder_replay_floor is not None:
            self._prepare_floor_replay(inputs, plan)
        # ### PATCH END: independent AFD replay batch


class AFDDeepseekV41ModelState(EngramModelState):
    @staticmethod
    def get_afd_ubatch_runner_cls() -> type[DeepseekV41UBatchRunner]:
        from .ubatch import DeepseekV41UBatchRunner

        return DeepseekV41UBatchRunner

    # Upstream source: vllm-ascend 86f638ed289d480cac305f2a94b1fdbfbe74f3b5,
    # models/deepseek_v41/engram/model_state.py::EngramModelState.__init__.
    # Patch reason: EngramModelState hardcodes DecoderReplayState construction.
    # Patch functionality: select the local-DP replay class at construction,
    # retaining native Engram hooks and buffers without allocating two states.
    # Signature: matches upstream; no added parameters.
    def __init__(self, vllm_config, model, encoder_cache, device):
        # ### PATCH START: native parent setup and AFD replay factory
        AscendModelState.__init__(self, vllm_config, model, encoder_cache, device)
        # ### PATCH END: native parent setup and AFD replay factory
        self._replay_start_np: NDArray[np.int32] = np.zeros(
            self.max_num_reqs, dtype=np.int32
        )
        max_num_local_reqs = self.max_num_reqs
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            max_num_local_reqs *= 2
        self._replay_start = CpuGpuBuffer(
            max_num_local_reqs, dtype=torch.int32, device=device, pin_memory=False
        )
        self._global_replay_start = CpuGpuBuffer(
            self.max_num_reqs, dtype=torch.int32, device=device, pin_memory=False
        )
        self._replay_groups = None
        # ### PATCH START: independent AFD replay batch
        layers = model.decoder_replay_layers
        self.decoder_replay_state = (
            AFDDeepseekV41ReplayState(vllm_config, layers, device)
            if layers is not None
            else None
        )
        # ### PATCH END: independent AFD replay batch
        depth = model.token_lookback_depth
        self.lookback_token_ids = None
        self._cg_mode = None
        # ### PATCH START: PCP padding is independent of Engram
        self._valid_rows = None
        if depth > 0 or vllm_config.parallel_config.prefill_context_parallel_size > 1:
            model.register_forward_pre_hook(
                self._prepare_engram_before_forward, with_kwargs=True
            )
        # ### PATCH END: PCP padding is independent of Engram
        if depth > 0:
            self.lookback_token_ids = torch.full(
                (self.max_num_reqs, depth), -1, dtype=torch.int32, device=device
            )
            if model.supports_engram_graph_producer:
                self._engram_graph_inputs = {
                    "engram_query_start_loc": torch.zeros(
                        self.max_num_reqs + 1, dtype=torch.int32, device=device
                    ),
                    "engram_valid_token_count": torch.zeros(
                        1, dtype=torch.int32, device=device
                    ),
                }

    # PCP can pad local requests. Save the unpadded count for the gate.
    def prepare_engram_inputs(
        self, input_batch: AscendInputBatch, req_states
    ) -> dict[str, Any]:
        self._valid_rows = input_batch.num_tokens
        return super().prepare_engram_inputs(input_batch, req_states)

    # Keep the native pre-hook while honoring a DBO stage's own row count.
    def _prepare_engram_before_forward(self, model, args, kwargs) -> None:
        from vllm.forward_context import get_forward_context

        if self.pcp_manager is not None and self._valid_rows is not None:
            get_forward_context().additional_kwargs.setdefault(
                "afd_valid_rows", self._valid_rows
            )
            self._valid_rows = None
        super()._prepare_engram_before_forward(model, args, kwargs)

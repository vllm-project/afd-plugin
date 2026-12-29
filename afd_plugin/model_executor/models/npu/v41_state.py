# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Keep V4.1 bounded replay local to each asynchronous Attention DP."""

# Reuse the DP-local V4.1 replay from #697 (93e74b5d).
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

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

from afd_plugin.compat.npu.forward_context import inherit_afd_parent_rows

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata

    from .v41_ubatch import DeepseekV41UBatchRunner


class AFDDeepseekV41ReplayState(DecoderReplayState):
    # Set only on DBO stages, indexed by persistent request slot. Both stages
    # use the scheduler step's suffix, even if one contains only its prefix.
    parent_starts = None
    global_kept = None
    _input_rows = 0

    def stage_replay_starts(self, batch):
        """Absolute suffix start per request slot, shared by both microbatches."""
        n = batch.num_reqs
        reqs = batch.idx_mapping_np[:n]
        trim = (
            batch.is_prefilling_np[:n]
            & ~self.keeps_rows[reqs]
            & (batch.num_scheduled_tokens[:n] > self.layers.window)
        )
        starts = np.zeros_like(self.keeps_rows, dtype=np.int32)
        starts[reqs] = np.where(trim, batch.seq_lens_np[:n] - self.layers.window, 0)
        return starts

    def _build_replay_plan(self, inputs):
        if self.parent_starts is None or inputs.batch.is_dummy:
            return super()._build_replay_plan(inputs)

        def retained(batch):
            n = batch.num_reqs
            starts = self.parent_starts[batch.idx_mapping_np[:n]]
            lens = np.diff(batch.query_start_loc_np[: n + 1])
            return np.clip(batch.seq_lens_np[:n] - starts, 0, lens), starts

        local_kept, self._local_starts = retained(inputs.batch)
        pcp = inputs.pcp_context
        batch = inputs.batch if pcp is None else pcp.global_batch
        self.global_kept, _ = retained(batch)
        compact = bool(self.parent_starts[batch.idx_mapping_np[: batch.num_reqs]].any())
        return _DecoderReplayPlan(
            kept_lens=local_kept,
            replay_inputs=inputs,
            num_tokens=min(
                int(self.global_kept.sum()), inputs.batch.num_tokens_after_padding
            )
            if compact
            else inputs.batch.num_tokens_after_padding,
            requires_compaction=compact,
            uses_pcp_replay=pcp is not None and compact,
        )

    def _gather(self, inputs, *, warmup=False):
        if not warmup and self.parent_starts is not None:
            n = inputs.batch.num_reqs
            self._pcp_replay_start.np[:n] = self._local_starts
            self._pcp_replay_start.copy_to_gpu(n)
            inputs = replace(
                inputs,
                encoder_replay_start=torch.maximum(
                    inputs.encoder_replay_start[:n], self._pcp_replay_start.gpu[:n]
                ),
            )
        super()._gather(inputs, warmup=warmup)

    def _build_replay_pcp_context(self, inputs, global_kept_lens):
        if self.parent_starts is not None:
            global_kept_lens = self.global_kept
        return super()._build_replay_pcp_context(inputs, global_kept_lens)

    @contextmanager
    def forward_context(self):
        from vllm.forward_context import get_forward_context
        from vllm.v1.worker import ubatching

        outer = get_forward_context()
        with super().forward_context():
            inner = get_forward_context()
            # Compaction changes the valid dispatch extent, not the batch
            # that selected the gate and mHC reduction shape. DBO stages
            # share their unsplit parent; a single batch owns its input.
            inherit_afd_parent_rows(
                outer,
                inner,
                default_rows=self._input_rows,
            )
            # FULL graph replay skips prepare(), so num_actual_tokens can still
            # hold the previous eager step. The prepared outer context owns
            # this step's real extent; use the old field only for legacy eager
            # callers that do not publish it.
            inner.additional_kwargs["afd_valid_rows"] = outer.additional_kwargs.get(
                "afd_valid_rows", self.num_actual_tokens
            )
            inner.additional_kwargs["afd_metadata"] = outer.additional_kwargs[
                "afd_metadata"
            ]
            inner.no_compile_layers = outer.no_compile_layers
            if not ubatching.dbo_enabled():
                inner.ubatch_idx = getattr(outer, "ubatch_idx", 0)
                inner.additional_kwargs["ubatch_idx"] = inner.ubatch_idx
                inner.additional_kwargs["dbo_enabled"] = False
                yield
                return
            idx = ubatching.dbo_current_ubatch_id()
            inner.ubatch_idx = idx
            inner.additional_kwargs.update(
                ubatch_idx=idx, dbo_enabled=True, num_ubatches=2
            )
            # Native yield restores the stage's saved context on each handoff.
            stage = ubatching._CURRENT_CONTEXTS[idx]
            stage.forward_context = inner
            try:
                yield
            finally:
                stage.forward_context = outer

    # Upstream source: vllm-ascend 7dcdb690caf879a17ab07382880d5773f5202e20,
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
        self.empty_tail = False
        self.layers.rows = None
        self.layers.context_factory = None
        self.layers.num_padded_rows = None
        self.replay_pcp_context = None
        self.dp_tokens = None
        self.metadata: dict[str, AscendDSAV41Metadata] = {}
        if self.slots is None:
            self._initialize(inputs)
        # Parent extent is the unsplit padded batch, before PCP or Replay
        # compaction. afd_valid_rows remains independent below.
        parent_batch = (
            inputs.batch
            if inputs.pcp_context is None
            else inputs.pcp_context.global_batch
        )
        self._input_rows = parent_batch.num_tokens_after_padding
        if for_capture or mode != CUDAGraphMode.NONE or get_mrv2_in_profile_run():
            return
        # ### PATCH START: independent AFD replay batch
        plan = self._build_replay_plan(inputs)
        self.num_actual_tokens = (
            0 if inputs.batch.is_dummy else int(plan.kept_lens.sum())
        )
        self.num_tokens = plan.num_tokens
        if plan.requires_compaction:
            if self.num_tokens == 0:
                self.empty_tail = True
                return
            if (
                getattr(inputs, "metadata_producer_stream", None) is not None
                and plan.uses_pcp_replay
            ):
                torch.npu.current_stream().wait_stream(inputs.metadata_producer_stream)
            self._prepare_compact_replay(inputs, plan)
        # ### PATCH END: independent AFD replay batch


class AFDDeepseekV41ModelState(EngramModelState):
    @staticmethod
    def get_afd_ubatch_runner_cls() -> type[DeepseekV41UBatchRunner]:
        from .v41_ubatch import DeepseekV41UBatchRunner

        return DeepseekV41UBatchRunner

    # Upstream source: vllm-ascend 7dcdb690caf879a17ab07382880d5773f5202e20,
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
        layers = model.decoder_replay_layers
        # ### PATCH START: independent AFD replay batch
        self.decoder_replay_state = (
            AFDDeepseekV41ReplayState(vllm_config, layers, device)
            if layers is not None
            else None
        )
        # ### PATCH END: independent AFD replay batch
        depth = model.token_lookback_depth
        self.lookback_token_ids = None
        self._cg_mode = None
        self._valid_rows = None
        if depth > 0 or vllm_config.parallel_config.prefill_context_parallel_size > 1:
            model.register_forward_pre_hook(
                self._prepare_engram_before_forward, with_kwargs=True
            )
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

    def prepare_engram_inputs(self, input_batch, req_states):
        self._valid_rows = input_batch.num_tokens
        return super().prepare_engram_inputs(input_batch, req_states)

    def _prepare_engram_before_forward(self, model, args, kwargs):
        from vllm.forward_context import get_forward_context

        if self.pcp_manager is not None and self._valid_rows is not None:
            get_forward_context().additional_kwargs.setdefault(
                "afd_valid_rows", self._valid_rows
            )
            self._valid_rows = None
        super()._prepare_engram_before_forward(model, args, kwargs)

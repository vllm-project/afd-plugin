# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Native DSpark proposal with an Attention runner's AFD context."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import MethodType
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    AttentionState,
    BatchExecutionDescriptor,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cudagraph
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
from vllm.v1.worker.utils import AttentionGroup
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

from afd_plugin.v1.worker.attention_model_runner_v2 import _AFDCaptureEventTracker

if TYPE_CHECKING:
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )


@contextmanager
def _use_afd_draft_capture(
    runner: AFDNPUAttentionModelRunnerV2,
    manager: DFlashAclGraphManager,
) -> Iterator[None]:
    """Associate every native draft capture forward with its own AFD batch."""
    descs = manager._capture_descs.get(CUDAGraphMode.FULL, [])[
        : manager._max_full_descs_to_capture
    ]
    if not runner.speculative_config.enforce_eager and not descs:
        raise RuntimeError("AFD DSpark draft FULL has no native capture descriptors")
    tracker = _AFDCaptureEventTracker(descs)
    original_prepare = dflash_cudagraph._prepare_dflash_inputs_to_capture

    # Upstream: vLLM 62d4bc3c, dflash/cudagraph.py; Ascend 7dcdb690 delegates
    # draft capture here. Signature matches the native preparation function.
    # Native input/KV preparation remains in the saved function; only AFD
    # metadata is added. Remove when draft capture exposes a plugin callback.
    def prepare_inputs(
        num_reqs: int,
        num_tokens: int,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        skip_attn: bool,
        causal: bool | Mapping[int, bool],
    ) -> AttentionState:
        # ### PATCH START: stage descriptor-local draft metadata.
        state = original_prepare(
            num_reqs,
            num_tokens,
            input_buffers,
            block_tables,
            attn_groups,
            kv_cache_config,
            max_model_len,
            skip_attn,
            causal,
        )
        desc, is_warmup = tracker.consume(num_reqs, num_tokens)
        runner._afd_pending_metadata = runner.build_afd_metadata(None, desc.num_tokens)
        runner._afd_suppress_metadata_send = True
        runner._is_warmup = is_warmup
        runner._afd_is_graph_capturing = not is_warmup
        runner._afd_is_graph_replaying = False
        return state
        # ### PATCH END: stage descriptor-local draft metadata.

    previous_capturing = runner._afd_is_graph_capturing
    previous_replaying = runner._afd_is_graph_replaying
    dflash_cudagraph._prepare_dflash_inputs_to_capture = prepare_inputs
    try:
        yield
        tracker.assert_complete()
    finally:
        dflash_cudagraph._prepare_dflash_inputs_to_capture = original_prepare
        runner._afd_is_graph_capturing = previous_capturing
        runner._afd_is_graph_replaying = previous_replaying


@contextmanager
def _use_afd_draft_replay(
    runner: AFDNPUAttentionModelRunnerV2,
    manager: DFlashAclGraphManager,
    real_tokens: int,
) -> Iterator[None]:
    """Preserve native replay while staging the draft's real and padded rows."""
    state = manager.__dict__
    had_override = "run_fullgraph" in state
    previous_override = state.get("run_fullgraph")
    original_replay = manager.run_fullgraph

    # Upstream: Ascend 7dcdb690 DFlashAclGraphManager.run_fullgraph.
    # Signature matches upstream. Delegate graph replay and attention updates;
    # add only AFD's model-local metadata. Remove when the native manager has
    # an instance-local pre-replay callback.
    def run_fullgraph(
        self,
        desc: BatchExecutionDescriptor,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        # ### PATCH START: install draft-local replay metadata.
        previous = (
            runner._afd_pending_metadata,
            runner._afd_suppress_metadata_send,
            runner._is_warmup,
            runner._afd_is_graph_capturing,
            runner._afd_is_graph_replaying,
        )
        try:
            metadata = runner.build_afd_metadata(None, real_tokens)
            metadata.tokens_lens = [desc.num_tokens]
            runner._afd_pending_metadata = metadata
            runner._afd_suppress_metadata_send = True
            runner._is_warmup = False
            runner._afd_is_graph_capturing = False
            runner._afd_is_graph_replaying = True
            result = original_replay(desc)
            if runner._afd_draft_replays is not None:
                runner._afd_draft_replays.append(desc)
            return result
        finally:
            (
                runner._afd_pending_metadata,
                runner._afd_suppress_metadata_send,
                runner._is_warmup,
                runner._afd_is_graph_capturing,
                runner._afd_is_graph_replaying,
            ) = previous
        # ### PATCH END: install draft-local replay metadata.

    try:
        manager.run_fullgraph = MethodType(run_fullgraph, manager)
        yield
    finally:
        if had_override:
            manager.run_fullgraph = previous_override
        else:
            del manager.run_fullgraph


_COMPARE_BYTES = 32 * 1024 * 1024


@contextmanager
def _bounded_weight_comparison() -> Iterator[None]:
    # Upstream: vLLM 62d4bc3c, eagle/utils.py::_should_share. Its low-memory
    # fallback checks is_cuda. NPU equal can allocate several GiB of scratch
    # on a full vocabulary matrix when Engram already occupies most of HBM.
    # Remove once upstream bounds comparison workspace on NPU.
    original = eagle_utils._should_share

    def should_share(eagle, flag, draft, target):
        left = getattr(draft, "weight", None)
        right = getattr(target, "weight", None)
        if not (
            getattr(eagle, flag, False)
            and isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor)
            and left.ndim == 2
            and left.shape == right.shape
            and left.nbytes > _COMPARE_BYTES
        ):
            return original(eagle, flag, draft, target)
        rows = max(1, _COMPARE_BYTES // (left.size(1) * left.element_size()))
        return all(
            torch.equal(a, b)
            for a, b in zip(left.split(rows), right.split(rows), strict=True)
        )

    # ### PATCH START: synchronous draft loading only.
    eagle_utils._should_share = should_share
    try:
        yield
    finally:
        eagle_utils._should_share = original
    # ### PATCH END


class AFDDSparkSpeculator(AscendDSparkSpeculator):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        afd_context: Callable[[bool, bool], AbstractContextManager[None]],
        afd_runner: AFDNPUAttentionModelRunnerV2,
    ) -> None:
        super().__init__(vllm_config, device)
        self.afd_context = afd_context
        self.afd_runner = afd_runner

    def load_draft_model(self, target_model, target_attn_layer_names):
        model_type = self.vllm_config.model_config.hf_text_config.model_type
        with (
            _bounded_weight_comparison()
            if model_type in ("deepseek_v41", "deepseek_v41_text")
            else nullcontext()
        ):
            return super().load_draft_model(target_model, target_attn_layer_names)

    # Upstream: vLLM 62d4bc3c DFlashSpeculator.capture, inherited by Ascend
    # 7dcdb690 DSpark. Signature matches. Delegate native context/KV and Markov
    # capture, adding draft-local AFD metadata.
    # Remove when native capture exposes a metadata hook.
    def capture(self) -> None:
        # ### PATCH START: scope native draft capture.
        assert self.query_cudagraph_manager is not None
        manager = cast(DFlashAclGraphManager, self.query_cudagraph_manager)
        with (
            self.afd_context(True, False),
            _use_afd_draft_capture(self.afd_runner, manager),
        ):
            super().capture()
        # ### PATCH END: scope native draft capture.

    # Upstream: Ascend 7dcdb690, AscendDSparkSpeculator.propose.
    # Patch reason: native sample_tokens proposes after execute_model returns;
    # the target's AFD provider has already left scope. Draft query token counts
    # also differ from the target counts.
    # Patch functionality: install fresh AFD metadata and bypass cross-DP sync
    # for this proposal. All native KV, sampling and confidence work is delegated.
    # Signature matches upstream. Remove when native proposal accepts a plugin
    # context-manager hook.
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        # ### PATCH START: scope only the native draft proposal
        manager = self.query_cudagraph_manager
        # Native memory profiling runs before KV/graph-manager initialization.
        replay_scope = (
            _use_afd_draft_replay(
                self.afd_runner,
                cast(DFlashAclGraphManager, manager),
                input_batch.num_reqs * self.num_query_per_req,
            )
            if manager is not None
            else nullcontext()
        )
        with self.afd_context(dummy_run, is_profile), replay_scope:
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                None,
                dummy_run,
                skip_attn_for_dummy_run,
                mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
        # ### PATCH END: scope only the native draft proposal

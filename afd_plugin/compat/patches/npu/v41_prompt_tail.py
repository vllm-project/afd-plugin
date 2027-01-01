# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Scoped prompt-tail decode metadata patch for pinned vLLM-Ascend 7dcdb690.

Upstream: vllm_ascend/models/deepseek_v41/engram/model_state.py,
vllm_ascend/models/deepseek_v41/decoder_replay_state.py, and
vllm_ascend/worker/v2/model_states/default.py at
7dcdb690caf879a17ab07382880d5773f5202e20.

Patch reason: vLLM 62d4bc3c admits one-token prompt tails to decode graphs via
``prefill_runs_as_decode_np``, but pinned vLLM-Ascend 7dcdb690 still reads raw
``is_prefilling_np`` in Engram/replay/attention metadata construction.

Patch functionality: pass shallow execution copies with decode-shaped
``is_prefilling_np`` (and zero-padded graph request slots) into those upstream
seams without mutating the caller's ``input_batch`` or modifying upstream code.

Removal plan: delete once upstream vLLM-Ascend applies
``prefill_runs_as_decode_np`` across V4.1 Engram, decoder replay, and
``AscendModelState``.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from vllm.config import CUDAGraphMode

from afd_plugin.compat.npu.v41_prompt_tail import batch_with_effective_prefill

_LOCK = threading.Lock()
_DEPTH = 0
_ORIGINALS: dict[str, Any] = {}


def _wrap_pcp_inputs(inputs: Any) -> Any:
    pcp_context = getattr(inputs, "pcp_context", None)
    if pcp_context is None:
        return inputs
    global_batch = getattr(pcp_context, "global_batch", None)
    if global_batch is None:
        return inputs
    effective_global = batch_with_effective_prefill(global_batch)
    if effective_global is global_batch:
        return inputs
    return replace(
        inputs,
        pcp_context=replace(pcp_context, global_batch=effective_global),
    )


@contextmanager
def use_v41_prompt_tail_metadata() -> Iterator[None]:
    """Scope effective prompt-tail prefill masking onto pinned V4.1 states."""
    global _DEPTH
    from vllm_ascend.models.deepseek_v41 import (
        decoder_replay_state as replay_mod,
    )
    from vllm_ascend.models.deepseek_v41.engram import (
        model_state as engram_mod,
    )
    from vllm_ascend.worker.v2.model_states import default as default_mod

    engram_cls = engram_mod.EngramModelState
    ascend_cls = default_mod.AscendModelState
    replay_cls = replay_mod.DecoderReplayState

    with _LOCK:
        if _DEPTH == 0:
            orig_engram_prepare_attn = engram_cls.prepare_attn
            orig_ascend_prepare = ascend_cls._prepare_decoder_replay
            orig_build_replay_pcp = replay_cls._build_replay_pcp_context
            orig_prepare_compact = replay_cls._prepare_compact_replay
            _ORIGINALS.update(
                {
                    "engram_prepare_attn": orig_engram_prepare_attn,
                    "ascend_prepare": orig_ascend_prepare,
                    "build_replay_pcp": orig_build_replay_pcp,
                    "prepare_compact": orig_prepare_compact,
                }
            )

            def prepare_attn(
                self: Any,
                input_batch: Any,
                cudagraph_mode: CUDAGraphMode,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                metadata_num_reqs = (
                    int(input_batch.num_reqs_after_padding)
                    if cudagraph_mode == CUDAGraphMode.FULL
                    else int(input_batch.num_reqs)
                )
                effective_batch = batch_with_effective_prefill(
                    input_batch,
                    num_reqs_padded=metadata_num_reqs,
                )
                return orig_engram_prepare_attn(
                    self,
                    effective_batch,
                    cudagraph_mode,
                    *args,
                    **kwargs,
                )

            def _prepare_decoder_replay(
                self: Any,
                input_batch: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                return orig_ascend_prepare(
                    self,
                    batch_with_effective_prefill(input_batch),
                    *args,
                    **kwargs,
                )

            def _build_replay_pcp_context(
                self: Any,
                inputs: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                return orig_build_replay_pcp(
                    self,
                    _wrap_pcp_inputs(inputs),
                    *args,
                    **kwargs,
                )

            def _prepare_compact_replay(
                self: Any,
                inputs: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                return orig_prepare_compact(
                    self,
                    _wrap_pcp_inputs(inputs),
                    *args,
                    **kwargs,
                )

            engram_cls.prepare_attn = prepare_attn
            ascend_cls._prepare_decoder_replay = _prepare_decoder_replay
            replay_cls._build_replay_pcp_context = _build_replay_pcp_context
            replay_cls._prepare_compact_replay = _prepare_compact_replay
        _DEPTH += 1
    try:
        yield
    finally:
        with _LOCK:
            _DEPTH -= 1
            if _DEPTH == 0 and _ORIGINALS:
                engram_cls.prepare_attn = _ORIGINALS.pop("engram_prepare_attn")
                ascend_cls._prepare_decoder_replay = _ORIGINALS.pop(
                    "ascend_prepare"
                )
                replay_cls._build_replay_pcp_context = _ORIGINALS.pop(
                    "build_replay_pcp"
                )
                replay_cls._prepare_compact_replay = _ORIGINALS.pop(
                    "prepare_compact"
                )

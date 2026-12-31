# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Unit tests for AFD-plugin V4.1 prompt-tail compatibility layer."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from afd_plugin.compat.npu.v41_prompt_tail import (
    batch_with_effective_prefill,
    effective_prefill_mask,
)


def test_effective_prefill_mask_rules_and_shape_check():
    batch = SimpleNamespace(
        is_prefilling_np=np.array([True, True, False]),
        prefill_runs_as_decode_np=np.array([True, False, False]),
    )
    assert effective_prefill_mask(batch, 3).tolist() == [False, True, False]
    assert batch.is_prefilling_np.tolist() == [True, True, False]

    legacy = SimpleNamespace(is_prefilling_np=np.array([True, False]))
    assert effective_prefill_mask(legacy, 2).tolist() == [True, False]

    bad = SimpleNamespace(
        is_prefilling_np=np.array([True, True]),
        prefill_runs_as_decode_np=np.array([True]),
    )
    with pytest.raises(RuntimeError, match="same request rows"):
        effective_prefill_mask(bad, 2)


def test_batch_with_effective_prefill_preserves_original_and_zero_pads():
    @dataclass
    class Batch:
        num_reqs: int
        is_prefilling_np: np.ndarray
        prefill_runs_as_decode_np: np.ndarray | None
        has_prefill: bool
        decode_graph_eligible: bool

    raw_pf = np.array([False, True, True, True], dtype=np.bool_)
    runs_as_dec = np.array([False, True, True, False], dtype=np.bool_)
    batch = Batch(
        num_reqs=3,
        is_prefilling_np=raw_pf,
        prefill_runs_as_decode_np=runs_as_dec,
        has_prefill=True,
        decode_graph_eligible=True,
    )

    masked = batch_with_effective_prefill(batch, num_reqs_padded=4)
    assert masked is not batch
    assert masked.is_prefilling_np.tolist() == [False, False, False, False]
    assert masked.prefill_runs_as_decode_np is None
    assert masked.has_prefill is False
    # Native graph admission decision must never be overwritten.
    assert masked.decode_graph_eligible is True
    # Original request flags must stay untouched for scheduler/KV components.
    assert batch.is_prefilling_np.tolist() == [False, True, True, True]
    assert batch.prefill_runs_as_decode_np.tolist() == [False, True, True, False]
    assert batch.has_prefill is True

    # Also verify False decode_graph_eligible is preserved (never forced True).
    ineligible = Batch(
        num_reqs=3,
        is_prefilling_np=raw_pf,
        prefill_runs_as_decode_np=runs_as_dec,
        has_prefill=True,
        decode_graph_eligible=False,
    )
    masked_ineligible = batch_with_effective_prefill(ineligible, num_reqs_padded=4)
    assert masked_ineligible.decode_graph_eligible is False


def test_use_v41_prompt_tail_metadata_patches_and_restores():
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from vllm.config import CUDAGraphMode

    from afd_plugin.compat.patches.npu.v41_prompt_tail import (
        use_v41_prompt_tail_metadata,
    )
    from vllm_ascend.models.deepseek_v41.engram import (
        model_state as engram_mod,
    )

    orig = engram_mod.EngramModelState.prepare_attn
    seen: list[list[bool]] = []

    def fake_prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs):
        seen.append(input_batch.is_prefilling_np.tolist())
        return "ok"

    engram_mod.EngramModelState.prepare_attn = fake_prepare_attn
    try:
        batch = SimpleNamespace(
            num_reqs=2,
            num_reqs_after_padding=4,
            is_prefilling_np=np.array([False, True, True, True], dtype=np.bool_),
            prefill_runs_as_decode_np=np.array(
                [False, True, False, False], dtype=np.bool_
            ),
            has_prefill=True,
            decode_graph_eligible=True,
        )
        with use_v41_prompt_tail_metadata():
            with use_v41_prompt_tail_metadata():
                assert (
                    engram_mod.EngramModelState.prepare_attn(
                        object(), batch, CUDAGraphMode.FULL
                    )
                    == "ok"
                )
        assert seen == [[False, False, False, False]]
        assert batch.is_prefilling_np.tolist() == [False, True, True, True]
        assert engram_mod.EngramModelState.prepare_attn is fake_prepare_attn
    finally:
        engram_mod.EngramModelState.prepare_attn = orig

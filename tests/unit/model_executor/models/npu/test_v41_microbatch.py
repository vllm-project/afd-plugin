# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tensors only. Exercise the real Ascend model and metadata interfaces."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def stage():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import v41_microbatch

    return v41_microbatch


def test_sparse_handoff_isolated_across_interleaved_stages(stage, monkeypatch):
    import torch

    from afd_plugin.model_executor.models.npu.deepseek_v41 import (
        AFDDeepseekV41Attention,
    )

    original = stage.DeepseekV41SharedAttentionState(
        *(torch.zeros(4) for _ in range(4))
    )
    states = stage.V41AttentionStates(original)
    attn = AFDDeepseekV41Attention.__new__(AFDDeepseekV41Attention)
    torch.nn.Module.__init__(attn)
    attn.shared_state = original
    assert attn.shared_state is original
    attn._stage_states = states
    index: int
    monkeypatch.setattr(stage, "dbo_current_ubatch_id", lambda: index)
    fields = ("candidates", "topk_indices", "candidate_lengths", "topk_lengths")
    for index in (0, 1):
        states.reset()
        for name in fields:
            getattr(attn.shared_state, name).fill_(index + 2)
    for index in (0, 1):
        for name in fields:
            assert getattr(attn.shared_state, name).tolist() == [index + 2] * 4


def test_only_the_parent_produces_lookup_views(stage, monkeypatch):
    import torch

    state = stage.AFDEngramModelState.__new__(stage.AFDEngramModelState)
    slices = [
        SimpleNamespace(token_slice=slice(0, 2)),
        SimpleNamespace(token_slice=slice(2, 5)),
    ]
    rows = {layer: torch.arange(10).reshape(5, 2) + layer for layer in (1, 14)}
    mask = torch.arange(5)
    state._engram_inputs = {"padded_tokens": 5}
    state.model = SimpleNamespace(
        prepare_engram_inputs=lambda **kw: dict(engram_lookups=rows, engram_mask=mask)
    )
    monkeypatch.setattr(
        stage, "get_forward_context", lambda: SimpleNamespace(ubatch_slices=slices)
    )
    slices[1].token_slice = slice(3, 5)
    with pytest.raises(ValueError, match="contiguous"):
        state.prepare_ubatch_views(slices)
    slices[1].token_slice = slice(2, 5)
    views = state.prepare_ubatch_views(slices)
    for view, span in zip(views, slices, strict=True):
        state._prepare_engram_before_forward(None, (), view)
        for layer, table in rows.items():
            lookup = view["engram_lookups"][layer]
            assert lookup.data_ptr() == table[span.token_slice].data_ptr()
            assert torch.equal(lookup, table[span.token_slice])
        assert torch.equal(view["engram_mask"], mask[span.token_slice])
    with pytest.raises(RuntimeError, match="parent"):
        state.prepare_ubatch_views(slices)


def test_native_swa_builder_consumes_each_stages_rope(stage, monkeypatch):
    import torch

    def rope(positions, use_cache):
        assert not use_cache
        return positions + 1, positions + 2

    monkeypatch.setattr(stage, "get_cos_and_sin_dsa", rope)
    cls = stage.AscendDSAV41MetadataBuilder
    builder = cls.__new__(cls)
    requests = []
    for offset in (2, 10):
        req = SimpleNamespace(
            cache_kind="swa", positions=torch.arange(offset, offset + 2)
        )
        extra = stage.V41StageMetadata(req.positions)
        builder._prepare_rope(None, req, **extra.get_extra_attn_kwargs(builder, 1))
        requests.append(req)
    assert requests[0].cos.tolist() == [3, 4]
    assert requests[1].sin.tolist() == [12, 13]


@pytest.mark.parametrize(
    "spans",
    [
        [(0, 0), (0, 5)],
        [(0, 2), (1, 5)],
        [(0, 2), (3, 5)],
        [(0, 2), (2, 4)],
        [(0, 2), (2, 6)],
        [(0, 5)],
    ],
)
def test_invalid_engram_partition_stops_before_lookup(stage, spans):
    slices = [SimpleNamespace(token_slice=slice(*span)) for span in spans]
    with pytest.raises(ValueError):
        stage.validate_engram_slices(slices, 5)


def test_shared_lookup_keeps_per_layer_events_and_slices_only_rows(stage):
    import torch

    slices = [
        SimpleNamespace(token_slice=slice(0, 3)),
        SimpleNamespace(token_slice=slice(3, 5)),
    ]
    mask_ready = object()
    ready = {1: object(), 14: object()}
    parent = dict(
        engram_lookups={layer: torch.arange(14).reshape(7, 2) for layer in ready},
        engram_mask=torch.arange(7),
        engram_pending=ready,
        engram_mask_ready_event=mask_ready,
    )
    stage.validate_engram_slices(slices, 5)
    views = stage.engram_stage_views(parent, slices)
    for child, part in zip(views, slices, strict=True):
        assert child["engram_mask_ready_event"] is mask_ready
        assert child["engram_pending"] is ready
        assert child["engram_mask"].tolist() == list(range(5))[part.token_slice]
        for layer, rows in parent["engram_lookups"].items():
            assert (
                child["engram_lookups"][layer].data_ptr()
                == rows[part.token_slice].data_ptr()
            )
    parent["engram_lookups"][14] = torch.zeros(4, 2)
    with pytest.raises(RuntimeError, match="extent"):
        stage.engram_stage_views(parent, slices)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU unit tests for V4.1 FULL graph compat patches."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from afd_plugin.compat.patches.npu.v41_full_graph import (
    _mask_padded_a5_ori_topk_length,
    use_v41_a5_padding_mask,
    use_v41_full_graph_support,
)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def _install_fake_vllm_ascend(monkeypatch):
    attn_mod = types.ModuleType("vllm.v1.attention.backend")

    class _FakeSupport:
        UNIFORM_BATCH = "UNIFORM_BATCH"
        ALWAYS = "ALWAYS"

    attn_mod.AttentionCGSupport = _FakeSupport

    dsa_mod = types.ModuleType("vllm_ascend.attention.dsa_v41")

    class _BaseBuilder:
        @classmethod
        def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
            del cls, vllm_config, kv_cache_spec
            return _FakeSupport.UNIFORM_BATCH

    class _SWABuilder(_BaseBuilder):
        def _prepare_query_inputs(self, common, req, **kwargs):
            del common, req, kwargs
            return 42

    dsa_mod.AscendDSAV41MetadataBuilder = _BaseBuilder
    dsa_mod.AscendDSAV41SWAMetadataBuilder = _SWABuilder

    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", attn_mod)
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.dsa_v41", dsa_mod)
    return _BaseBuilder, _SWABuilder, _FakeSupport


def test_mask_padded_a5_ori_topk_length_zeros_padding_and_negative_rows(torch):
    # 1 real req (tokens 0..2, seq_len=3) + 1 dummy pad req (tokens 3..5, seq_len=0)
    # Token 1 has negative sparse index and must also be masked to 0.
    lengths = torch.tensor([[1], [2], [3], [1], [1], [1]], dtype=torch.int32)
    orig_ptr = lengths.data_ptr()
    indices = torch.full((6, 1, 4), -1, dtype=torch.int32)
    indices[0, 0, 0] = 0
    indices[2, 0, 0] = 0
    indices[3, 0, 0] = 0  # dummy req has seq_len=0 so still must be masked
    common = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
    )
    req = SimpleNamespace(
        ori_topk_length=lengths,
        ori_sparse_indices=indices,
        seq_lens=torch.tensor([3, 0], dtype=torch.int32),
        num_reqs=2,
    )
    builder = SimpleNamespace(_a5_causal_swa_lengths=torch.empty((8, 1), dtype=torch.int32))

    _mask_padded_a5_ori_topk_length(builder, common, req)

    assert lengths.data_ptr() == orig_ptr
    assert lengths.squeeze(-1).tolist() == [1, 0, 3, 0, 0, 0]


def test_mask_padded_a5_ori_topk_length_handles_tokens_past_last_query_end(torch):
    lengths = torch.tensor([[1], [2], [1], [1]], dtype=torch.int32)
    indices = torch.zeros((4, 1, 2), dtype=torch.int32)
    common = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    req = SimpleNamespace(
        ori_topk_length=lengths,
        ori_sparse_indices=indices,
        seq_lens=torch.tensor([2], dtype=torch.int32),
        num_reqs=1,
    )
    builder = SimpleNamespace(_a5_causal_swa_lengths=torch.empty((4, 1), dtype=torch.int32))

    _mask_padded_a5_ori_topk_length(builder, common, req)

    assert lengths.squeeze(-1).tolist() == [1, 2, 0, 0]


def test_use_v41_full_graph_support_restores_original(monkeypatch):
    base_cls, _, support = _install_fake_vllm_ascend(monkeypatch)
    assert base_cls.get_cudagraph_support(None, None) == support.UNIFORM_BATCH
    with use_v41_full_graph_support():
        assert base_cls.get_cudagraph_support(None, None) == support.ALWAYS
        with use_v41_full_graph_support():
            assert base_cls.get_cudagraph_support(None, None) == support.ALWAYS
        assert base_cls.get_cudagraph_support(None, None) == support.ALWAYS
    assert base_cls.get_cudagraph_support(None, None) == support.UNIFORM_BATCH


def test_use_v41_a5_padding_mask_restores_and_masks(monkeypatch, torch):
    _, swa_cls, _ = _install_fake_vllm_ascend(monkeypatch)
    orig_fn = swa_cls._prepare_query_inputs
    with use_v41_a5_padding_mask():
        assert swa_cls._prepare_query_inputs is not orig_fn
        lengths = torch.tensor([[1], [1]], dtype=torch.int32)
        indices = torch.tensor([[[0, -1]], [[-1, -1]]], dtype=torch.int32)
        common = SimpleNamespace(query_start_loc=torch.tensor([0, 2], dtype=torch.int32))
        req = SimpleNamespace(
            ori_topk_length=lengths,
            ori_sparse_indices=indices,
            seq_lens=torch.tensor([2], dtype=torch.int32),
            num_reqs=1,
        )
        builder = swa_cls()
        builder._a5_causal_swa_lengths = lengths
        assert builder._prepare_query_inputs(common, req) == 42
        assert lengths.squeeze(-1).tolist() == [1, 0]
    assert swa_cls._prepare_query_inputs is orig_fn


def test_mask_padded_a5_ori_topk_length_dedupes_per_microbatch(torch):
    from unittest.mock import patch

    def _make_inputs():
        lengths = torch.tensor([[1], [2], [1], [1]], dtype=torch.int32)
        indices = torch.tensor(
            [[[0, -1]], [[0, -1]], [[-1, -1]], [[0, -1]]], dtype=torch.int32
        )
        common = SimpleNamespace(
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32)
        )
        req = SimpleNamespace(
            ori_topk_length=lengths,
            ori_sparse_indices=indices,
            seq_lens=torch.tensor([2, 0], dtype=torch.int32),
            num_reqs=2,
        )
        return common, req, lengths

    # 1. Multiple builders sharing common_v41_batch_metadata and the same buffer
    # mask exactly once per microbatch.
    batch_cache_0: dict = {}
    common0, req0, lengths0 = _make_inputs()
    builders0 = [
        SimpleNamespace(
            _a5_causal_swa_lengths=lengths0,
            common_v41_batch_metadata=batch_cache_0,
        )
        for _ in range(4)
    ]
    with patch.object(torch, "where", wraps=torch.where) as mock_where:
        for b in builders0:
            _mask_padded_a5_ori_topk_length(b, common0, req0)
        assert mock_where.call_count == 1
        assert lengths0.squeeze(-1).tolist() == [1, 2, 0, 0]

        # 2. A fresh microbatch dict executes masking once for the new microbatch.
        batch_cache_1: dict = {}
        common1, req1, lengths1 = _make_inputs()
        b1 = SimpleNamespace(
            _a5_causal_swa_lengths=lengths1,
            common_v41_batch_metadata=batch_cache_1,
        )
        _mask_padded_a5_ori_topk_length(b1, common1, req1)
        assert mock_where.call_count == 2
        assert lengths1.squeeze(-1).tolist() == [1, 2, 0, 0]

        # 3. A distinct ori_topk_length buffer in the same batch dict is masked once.
        common2, req2, lengths2 = _make_inputs()
        b2 = SimpleNamespace(
            _a5_causal_swa_lengths=lengths2,
            common_v41_batch_metadata=batch_cache_0,
        )
        _mask_padded_a5_ori_topk_length(b2, common2, req2)
        assert mock_where.call_count == 3
        assert lengths2.squeeze(-1).tolist() == [1, 2, 0, 0]

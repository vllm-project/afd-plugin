# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Per-micro-batch HiSparse state for GLM-5.x DBO."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

pytest.importorskip("vllm")

from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (  # noqa: E402
    HiSparseConnector,
    HiSparseConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (  # noqa: E402
    HiSparseConnectorWorker,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (  # noqa: E402
    SparseMLACommonMetadata,
)
from vllm.v1.hisparse.runtime import (  # noqa: E402
    HiSparseCacheHandle,
    HiSparseRuntime,
)

from afd_plugin.compat.patches import gpu_hisparse_dbo as patch  # noqa: E402

# Micro-batch 1 starts at request 2, token 3 of the parent batch.
UBATCH_STARTS = ((0, 0), (2, 3))


@pytest.fixture
def run_as(monkeypatch):
    """Run the test body as a micro-batch thread, or as the step thread."""
    patch.install_hisparse_ubatch_state()

    def run_as(ubatch_id: int | None) -> None:
        monkeypatch.setattr(patch, "dbo_enabled", lambda: ubatch_id is not None)
        if ubatch_id is None:
            return
        request_start, token_start = UBATCH_STARTS[ubatch_id]
        stage = SimpleNamespace(
            requests_start_loc=[request_start], tokens_start_loc=[token_start]
        )
        monkeypatch.setattr(patch, "dbo_current_ubatch_id", lambda: ubatch_id)
        monkeypatch.setattr(
            patch, "get_afd_metadata_from_forward_context", lambda: stage
        )

    run_as(None)
    return run_as


def _metadata(num_tokens: int, num_reqs: int, max_query_len: int = 1):
    metadata = SparseMLACommonMetadata.__new__(SparseMLACommonMetadata)
    metadata.num_actual_tokens = num_tokens
    metadata.num_decode_tokens = num_tokens
    metadata.num_reqs = num_reqs
    metadata.max_query_len = max_query_len
    metadata.req_id_per_token = torch.arange(num_tokens, dtype=torch.int32)
    return metadata


def _handle(eager_host_mirror: bool = False) -> HiSparseCacheHandle:
    runtime = SimpleNamespace(
        is_group_leader=True,
        eager_host_mirror=eager_host_mirror,
        begin_forward=MagicMock(),
        max_num_reqs=4,
        max_swap_rows=4,
    )
    handle = HiSparseCacheHandle(runtime)
    handle.view = SimpleNamespace(cache=None)
    handle.slot_mapping = torch.arange(10, 14)
    return handle


def test_micro_batches_keep_their_own_forward_state(run_as):
    """DBO interleaves micro-batches layer by layer over one cache handle."""
    handle = _handle()
    submit_layer_mirror = MagicMock()
    handle.submit_layer_mirror = submit_layer_mirror

    for ubatch_id, num_tokens in ((0, 3), (1, 1)):
        run_as(ubatch_id)
        handle.prepare_group_for_batch(_metadata(num_tokens, num_tokens))

    # Each micro-batch writes its own rows of the parent batch's slot mapping.
    run_as(0)
    assert handle.write_target(4, 4)[1].tolist() == [10, 11, 12]
    run_as(1)
    assert handle.write_target(4, 4)[1].tolist() == [13]
    # Row mirrors cover the whole step, so only the step thread submits them.
    assert handle.submit_layer_mirror is None
    run_as(None)
    assert handle.submit_layer_mirror is submit_layer_mirror
    assert handle.num_actual_tokens == 0
    assert handle.slot_mapping.tolist() == [10, 11, 12, 13]
    # A reset from the step thread leaves no micro-batch state behind.
    handle.num_actual_tokens = 0
    run_as(0)
    assert handle.num_actual_tokens == 0


def test_micro_batch_reads_rank_tables_from_its_first_row(run_as):
    runtime = HiSparseRuntime.__new__(HiSparseRuntime)
    runtime.index_group = SimpleNamespace(
        shared_topk=SimpleNamespace(physical_topk_indices=torch.empty(4, 1))
    )
    runtime._swap_step = 0
    runtime.request_state_indices = torch.tensor([2, 0, 3, 1])
    # Unbound storage stays unbound: the native rebind path deletes it.
    assert not hasattr(runtime, "hot_block_table")
    runtime.hot_block_table = torch.arange(4).view(4, 1)

    handle = _handle()
    handle.host_block_table = torch.arange(4).view(4, 1)
    run_as(1)
    assert handle.host_block_table.tolist() == [[2], [3]]
    assert runtime.request_state_indices.tolist() == [3, 1]
    assert runtime.hot_block_table.tolist() == [[2], [3]]
    # Swap rows are the micro-batch's token rows of the parent batch.
    assert runtime._step_rows(1) == slice(3, 4)
    # A new forward does not inherit a swap the previous one left staged.
    runtime._swap_staged = True
    runtime.begin_forward()
    assert not runtime._swap_staged
    with pytest.raises(ValueError, match="swap rows exceed"):
        runtime._step_rows(2)

    run_as(None)
    assert runtime.request_state_indices.tolist() == [2, 0, 3, 1]
    assert runtime._step_rows(4) == slice(0, 4)


def test_ready_events_survive_forward_resets_and_stay_local(run_as):
    runtime = HiSparseRuntime.__new__(HiSparseRuntime)
    event = object()
    run_as(0)
    runtime._layer_ready_event = event
    runtime._swap_staged = True
    run_as(1)
    assert runtime._layer_ready_event is None
    run_as(None)
    runtime.begin_forward()
    run_as(0)
    runtime.begin_forward()
    assert not runtime._swap_staged
    assert runtime._layer_ready_event is event


def _connector(handle):
    worker = object.__new__(HiSparseConnectorWorker)
    worker.start_step = MagicMock()
    worker._block_row_offsets = torch.arange(4, dtype=torch.int32)
    worker._group_leaders = (("layer", handle),)
    connector = object.__new__(HiSparseConnector)
    connector.connector_worker = worker
    connector._get_connector_metadata = MagicMock(
        return_value=HiSparseConnectorMetadata(None, (), (), {}, True, {})
    )
    return connector


@pytest.mark.parametrize("query_len", [1, 4])
def test_connector_prepares_whole_step_for_host_mirroring(run_as, query_len):
    handle = _handle(eager_host_mirror=True)
    connector = _connector(handle)
    connector.start_load_kv(
        SimpleNamespace(attn_metadata=None),
        num_tokens=2 * query_len,
        request_ids=["a", "b"],
    )
    assert handle.decode_batch == (query_len == 1)
    assert handle.host_mirror_required
    assert handle.num_actual_tokens == 2 * query_len
    assert handle.req_id_per_token.dtype == torch.int32
    assert handle.req_id_per_token.tolist() == [0] * query_len + [1] * query_len


def test_connector_preserves_native_metadata_and_empty_steps(run_as):
    handle = _handle()
    connector = _connector(handle)
    connector.start_load_kv(None)
    assert handle.num_actual_tokens == 0
    metadata = _metadata(3, 2, 2)
    connector.start_load_kv(
        None, num_tokens=3, request_ids=["a", "b"], attn_metadata={"layer": metadata}
    )
    assert handle.req_id_per_token is metadata.req_id_per_token
    with pytest.raises(ValueError, match="uniform decode"):
        connector.start_load_kv(
            SimpleNamespace(attn_metadata=None), num_tokens=3, request_ids=["a", "b"]
        )


def test_connector_leaves_eager_prefill_to_native_layers(run_as):
    handle = _handle()
    connector = _connector(handle)
    metadata = _metadata(2048, 1, 2048)
    metadata.num_decode_tokens = 0
    context = SimpleNamespace(attn_metadata={"layer": metadata})
    connector.start_load_kv(context, num_tokens=2048, request_ids=["a"])
    assert handle.num_actual_tokens == 0
    assert not handle.host_mirror_required

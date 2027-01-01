# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU token-count contracts for the shared AFD DP metadata payload."""

from __future__ import annotations

from datetime import timedelta
from threading import Event, Thread

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.connectors.base import AFDControlPlaneClosedError  # noqa: E402
from afd_plugin.connectors.metadata import (  # noqa: E402
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferMetadata,
    CancellableGlooControl,
    RoutedRows,
    decode_control_payload,
    encode_control_payload,
    grouped_counts,
    grouped_starts,
    grouped_topk_ids,
    recv_control_payload,
)

UNREGISTERED_GROUP_MESSAGE = (
    "Group p2p is not registered, please create group with "
    "torch.distributed.new_group API"
)


@pytest.fixture
def receive_control_payload(monkeypatch):
    payload = AFDControlPayload(
        dp_metadata_list={0: AFDDPMetadata([3])},
        is_graph_capturing=False,
        is_warmup=False,
    )
    encoded = encode_control_payload(payload)

    def receive(tensor, **kwargs):
        if tensor.dtype == torch.long:
            tensor.fill_(len(encoded))
        else:
            tensor.copy_(torch.tensor(list(encoded), dtype=torch.uint8))
        return 0

    monkeypatch.setattr(torch.distributed, "recv", receive)

    def run(check_closed=None):
        return recv_control_payload(
            src=0, group=None, device=torch.device("cpu"), check_closed=check_closed
        )

    return run, payload


@pytest.mark.parametrize(
    "sp_size, context_options, expected",
    [
        pytest.param(2, {}, [2, 2, 3, 3], id="legacy-one-argument"),
        pytest.param(
            2, {"pcp_size": 1, "use_ep": True}, [2, 2, 3, 3], id="gpu-pcp1-ep"
        ),
        pytest.param(
            2, {"pcp_size": 2, "use_ep": False}, [3, 3, 5, 5], id="pcp-without-ep"
        ),
        pytest.param(
            2,
            {"pcp_size": 2, "use_ep": True},
            [2, 2, 2, 2, 3, 3, 3, 3],
            id="pcp-with-ep",
        ),
    ],
)
def test_sp_local_sizes_preserves_native_token_layout(
    sp_size, context_options, expected
):
    metadata = AFDDPMetadata(torch.tensor([3, 5]))

    with metadata.sp_local_sizes(sp_size, **context_options) as local_sizes:
        assert local_sizes == expected
        assert metadata.get_chunk_sizes_across_dp_rank() == expected

    assert metadata.get_chunk_sizes_across_dp_rank() is None
    assert metadata.num_tokens_across_dp_cpu.tolist() == [3, 5]


def test_sp_local_sizes_clears_chunk_sizes_after_forward_failure():
    metadata = AFDDPMetadata(torch.tensor([3, 5]))

    with (
        pytest.raises(RuntimeError, match="forward failed"),
        metadata.sp_local_sizes(2, pcp_size=1, use_ep=True),
    ):
        raise RuntimeError("forward failed")

    assert metadata.get_chunk_sizes_across_dp_rank() is None


def test_control_payload_receive_keeps_default_codec_contract(receive_control_payload):
    receive, expected = receive_control_payload

    actual = receive()

    assert actual.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist() == [3]
    assert actual.is_warmup == expected.is_warmup


def test_control_payload_close_prevents_allocation_from_cancelled_size(monkeypatch):
    def receive_cancelled_size(tensor, **kwargs):
        tensor.fill_(-1)
        return 0

    def check_closed():
        raise AFDControlPlaneClosedError("closed after scalar wait")

    monkeypatch.setattr(torch.distributed, "recv", receive_cancelled_size)

    with pytest.raises(AFDControlPlaneClosedError, match="scalar wait"):
        recv_control_payload(
            src=0, group=None, device=torch.device("cpu"), check_closed=check_closed
        )


def test_control_payload_checks_close_after_payload_copy(
    monkeypatch, receive_control_payload
):
    receive, _ = receive_control_payload
    copied = False
    copy_to_cpu = torch.Tensor.cpu

    def close_after_copy(tensor):
        nonlocal copied
        result = copy_to_cpu(tensor)
        copied = True
        return result

    def check_closed():
        if copied:
            raise AFDControlPlaneClosedError("closed after payload copy")

    monkeypatch.setattr(torch.Tensor, "cpu", close_after_copy)

    with pytest.raises(AFDControlPlaneClosedError, match="payload copy"):
        receive(check_closed)


@pytest.mark.parametrize(
    "error,locally_closed,cancelled",
    [
        (ValueError(UNREGISTERED_GROUP_MESSAGE), False, False),
        (ValueError(UNREGISTERED_GROUP_MESSAGE), True, True),
        (ValueError("bad transport"), True, False),
        (RuntimeError("NCCL"), True, False),
    ],
)
def test_control_payload_only_translates_local_group_cancellation(
    monkeypatch, error, locally_closed, cancelled
):
    def receive_failed(tensor, **kwargs):
        raise error

    def check_closed():
        if locally_closed:
            raise AFDControlPlaneClosedError("local close")

    monkeypatch.setattr(torch.distributed, "recv", receive_failed)
    expected = AFDControlPlaneClosedError if cancelled else type(error)

    with pytest.raises(expected) as caught:
        recv_control_payload(
            src=0, group=None, device=torch.device("cpu"), check_closed=check_closed
        )

    if cancelled:
        assert caught.value.__cause__ is error
    else:
        assert caught.value is error


def test_connector_metadata_validates_sequence_lengths():
    with pytest.raises(ValueError, match="sequence lengths"):
        AFDTransferMetadata(
            layer_idx=0,
            stage_idx=0,
            seq_lens=[-1],
        )


def test_connector_metadata_allows_empty_receive():
    metadata = AFDTransferMetadata.create_ffn_metadata(
        layer_idx=0,
        stage_idx=0,
        seq_lens=[0],
    )

    assert metadata.total_tokens == 0
    assert metadata.validate_tensor_shape((0, 16))


def _tolist(value):
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return list(value)


def test_p2p_dp_metadata_serialization_uses_json_payload():
    metadata = AFDDPMetadata(num_tokens_across_dp_cpu=[3, 5])

    payload = encode_control_payload(
        AFDControlPayload(
            dp_metadata_list={7: metadata},
            is_graph_capturing=True,
            is_warmup=False,
            is_graph_replaying=True,
            is_profile=True,
            quant_mode=4,
        ),
    )
    decoded_payload = decode_control_payload(payload)
    decoded = decoded_payload.dp_metadata_list

    assert payload.startswith(b"{")
    assert isinstance(decoded[7], AFDDPMetadata)
    assert _tolist(decoded[7].num_tokens_across_dp_cpu) == [3, 5]
    assert int(decoded[7].max_tokens_across_dp_cpu) == 5
    with decoded[7].sp_local_sizes(sequence_parallel_size=1):
        assert decoded[7].get_chunk_sizes_across_dp_rank() == [3, 5]
    assert _tolist(decoded[7].cu_tokens_across_sp(1)) == [3, 8]
    assert decoded_payload.quant_mode == 4
    assert decoded_payload.is_graph_capturing is True
    assert decoded_payload.is_warmup is False
    assert decoded_payload.is_graph_replaying is True
    assert decoded_payload.is_profile is True


def test_a_control_payload_without_a_quant_mode_reads_as_bf16():
    # An older peer declares no mode, and its only mode is BF16. Decoding it as
    # 0 is what lets a mode-4 FFN role notice that the pair is mixed.
    legacy = (
        b'{"dp_metadata_list":{"0":{"num_tokens_across_dp_cpu":[3],'
        b'"max_tokens_across_dp_cpu":3}},"is_graph_capturing":false,"is_warmup":false}'
    )

    assert decode_control_payload(legacy).quant_mode == 0


@pytest.mark.parametrize("into_buffer", [False, True])
def test_grouped_topk_ids_maps_rows_to_their_slot_and_tail_rows_to_inactive(
    into_buffer,
):
    # Slot 1 receives no rows; the two rows past the last group are tail rows
    # of the receive buffer.
    group_ends = torch.tensor([2, 2, 5], dtype=torch.int32)
    out = torch.full((7, 1), 99, dtype=torch.int32) if into_buffer else None

    ids = grouped_topk_ids(group_ends, 7, out)

    assert ids.shape == (7, 1)
    assert ids.dtype == torch.int32
    assert ids.view(-1).tolist() == [0, 0, 2, 2, 2, -1, -1]
    if out is not None:
        assert ids.data_ptr() == out.data_ptr()


# Groups aligned to 4 rows: slot 0 holds rows [0, 2), slot 1 is empty (it
# starts and ends at 4), slot 2 holds rows [4, 6); rows 2-3 are the alignment
# gap and rows 6-9 receive-buffer tail.
ALIGNED_ENDS = (2, 4, 6)
ALIGNED_IDS = [0, 0, -1, -1, 2, 2, -1, -1, -1, -1]


@pytest.mark.parametrize("into_buffer", [False, True])
@pytest.mark.parametrize("ends", [ALIGNED_ENDS, (2, 2, 6)], ids=["dense", "flat"])
def test_aligned_grouped_ids_skip_alignment_gaps(ends, into_buffer):
    """Gap rows between aligned groups are inactive, whether an empty slot's
    end is its aligned start or the previous end, also when written into the
    caller's buffer.

    Why: otherwise an expert runs on garbage rows.
    """
    group_ends = torch.tensor(ends, dtype=torch.int32)
    out = torch.full((10, 1), 99, dtype=torch.int32) if into_buffer else None

    ids = grouped_topk_ids(group_ends, 10, out, alignment=4)

    assert ids.view(-1).tolist() == ALIGNED_IDS
    if out is not None:
        assert ids.data_ptr() == out.data_ptr()
    assert grouped_starts(group_ends, 4).tolist() == [0, 4, 4]
    assert grouped_counts(group_ends, 4).tolist() == [2, 0, 2]


def test_routed_rows_derive_slot_ids_and_counts_from_aligned_groups():
    """Grouped rows that carry only their ends give kernels without an
    in-place grouped path the same slot ids and counts as explicit ids.

    Why: the FFN falls back to vLLM's apply for those kernels on the same
    receive layout.
    """
    rows = RoutedRows(
        x=torch.zeros(10, 4),
        x_scale=None,
        topk_ids=None,
        topk_weights=torch.ones(10, 1),
        expert_ends=torch.tensor(ALIGNED_ENDS, dtype=torch.int32),
        expert_input_alignment=4,
    )

    assert rows.top_k == 1
    assert rows.route_ids().view(-1).tolist() == ALIGNED_IDS
    assert rows.slot_counts().tolist() == [2, 0, 2]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"topk_ids": None}, "needs topk_ids or expert_ends"),
        (
            {
                "topk_ids": torch.zeros(4, 2, dtype=torch.int32),
                "expert_ends": torch.tensor([4], dtype=torch.int32),
            },
            "one route each",
        ),
        (
            {
                "topk_ids": None,
                "expert_ends": torch.tensor([4], dtype=torch.int32),
                "expert_input_alignment": 0,
            },
            "must be positive",
        ),
    ],
    ids=["no-routes", "grouped-top-k", "alignment"],
)
def test_routed_rows_reject_contradictory_layouts(kwargs, message):
    fields = {
        "x": torch.zeros(4, 4),
        "x_scale": None,
        "topk_weights": torch.ones(4, 1),
    }

    with pytest.raises(ValueError, match=message):
        RoutedRows(**fields, **kwargs)


@pytest.mark.skipif(
    not torch.distributed.is_available(), reason="requires a distributed Store"
)
def test_control_receive_preserves_store_failure(monkeypatch):
    store = torch.distributed.HashStore()
    channel = CancellableGlooControl(store, 0)

    def fail(*args, **kwargs):
        raise torch.distributed.DistStoreError("store disconnected")

    monkeypatch.setattr(type(store), "queue_pop", fail)
    with pytest.raises(torch.distributed.DistStoreError, match="store disconnected"):
        channel.receive(1, None)


def _idle_gloo_peer(rank: int, port: int) -> None:
    dist = torch.distributed
    timeout = timedelta(seconds=30)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timeout)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timeout
    )
    group = dist.group.WORLD
    # Shorten only the control Store deadline, leaving Gloo and the peer
    # alive through a full idle drain interval and the next exchange.
    control_store = dist.PrefixStore("p2p", store.clone())
    control_store.set_timeout(timedelta(milliseconds=100))
    channel = CancellableGlooControl(control_store, rank)
    payload = AFDControlPayload(
        dp_metadata_list={}, is_graph_capturing=False, is_warmup=True
    )
    try:
        if rank:
            channel.send(payload, [0], group)
            dist.barrier()
            channel.send(payload, [0], group)
            # Keep the peer and its Gloo connection alive until cancellation.
            dist.barrier()
        else:
            assert channel.receive(1, group).is_warmup
            entered = Event()
            exchanged = Event()
            closed = Event()

            def receive():
                entered.set()
                try:
                    if channel.receive(1, group).is_warmup:
                        exchanged.set()
                    channel.receive(1, group)
                except AFDControlPlaneClosedError:
                    closed.set()

            thread = Thread(target=receive, daemon=True)
            thread.start()
            assert entered.wait(5)
            channel.drain()
            dist.barrier()
            assert exchanged.wait(5)
            channel.drain()
            channel.wake()
            thread.join(timeout=5)
            assert not thread.is_alive() and closed.is_set()
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires a Gloo-enabled PyTorch build",
)
def test_idle_gloo_receive_can_resume_and_stop_with_peer_connected():
    # Reserve the rendezvous port without a race between bind and spawn.
    store = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True)
    torch.multiprocessing.spawn(_idle_gloo_peer, args=(store.port,), nprocs=2)

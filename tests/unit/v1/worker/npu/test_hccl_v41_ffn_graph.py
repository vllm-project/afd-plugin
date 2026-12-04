# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# ruff: noqa: E402
"""Real FFN compute boundary with CPU MoE/wire seams, not native NPU evidence."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("torch_npu")
pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)

from afd_plugin.connectors.npu import hccl_diagnostics as diagnostics_module
from afd_plugin.connectors.npu import hccl_graph_pipeline as pipeline_module
from afd_plugin.connectors.npu.hccl_overlap import (
    HcclOverlapSettings,
    select_hccl_overlap,
)
from afd_plugin.v1.worker.npu.hccl_v41_ffn_graph import HcclV41FFNGraph
from tests.unit.fakes.hccl import staged_ffn_expected_output
from tests.unit.fakes.hccl_diagnostics import make_diagnostics_case
from tests.unit.fakes.hccl_graph_pipeline import attach_pipeline
from tests.unit.fakes.hccl_graph_stage import make_graph_stage_plan
from tests.unit.fakes.hccl_v41_ffn_graph import (
    make_ffn_graph_case,
    queue_ffn_graph_inputs,
)


@pytest.mark.parametrize("phase", ["graph_warmup", "graph_capture"])
@pytest.mark.parametrize("cross_layer", [None, False, True])
def test_graph_diagnostics_bind_before_body(  # long-test: outputs and joins.
    monkeypatch, phase, cross_layer
):
    selection = select_hccl_overlap(
        HcclOverlapSettings(
            stage_diagnostics=True,
            ffn_compute_sync_diagnostics=True,
            graph_u2_ffn_cross_layer=cross_layer is not False,
        ),
        role="ffn",
        phase=phase,
        num_stages=2,
    )
    diagnostic = make_diagnostics_case(diagnostics_module, selection)
    case = make_ffn_graph_case(
        diagnostics=diagnostic.diagnostics,
        pipeline_factory=(
            lambda bank: (
                attach_pipeline(
                    monkeypatch, pipeline_module, bank, selection=selection
                ).pipeline
            )
        )
        if cross_layer is not None
        else None,
    )
    assert diagnostic.events == ["configuration"]
    assert case.events == []
    assert diagnostic.records[0]["actual.compute_stream"] == (
        "parent" if cross_layer is None else "compute"
    )
    assert diagnostic.records[0]["actual.ffn_compute_sync"] is False
    payloads = queue_ffn_graph_inputs(case)
    case.driver.run()
    assert "device_sync" not in diagnostic.events
    for name in (
        "recv_begin",
        "recv_returned",
        "compute_begin",
        "compute_returned",
        "send_begin",
        "send_returned",
    ):
        assert diagnostic.events.count(name) == len(payloads)
    assert diagnostic.events.count("layer_send_wait_begin") == (
        2 if cross_layer is False else 0
    )
    assert diagnostic.events.count("final_send_wait_begin") == (
        0 if cross_layer is None else 1
    )
    for stage, exchange in enumerate(case.bank.exchanges):
        output = exchange.endpoint.messages[-1][2]
        expected = staged_ffn_expected_output(
            payloads[case.bank.layer_indices[-1], stage], case.bank.layer_indices[-1]
        )
        expected[case.bank.valid_counts[stage].item() :] = 0
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ["role", "phase", "stages", "rank"])
def test_graph_diagnostics_owner_must_match_before_configuration_or_payload(invalid):
    selection = select_hccl_overlap(
        HcclOverlapSettings(stage_diagnostics=True),
        role="attention" if invalid == "role" else "ffn",
        phase="eager" if invalid == "phase" else "graph_capture",
        num_stages=1 if invalid == "stages" else 2,
    )
    diagnostic = make_diagnostics_case(
        diagnostics_module, selection, role_rank=1 if invalid == "rank" else 0
    )
    with pytest.raises(ValueError, match="diagnostics must match"):
        make_ffn_graph_case(diagnostics=diagnostic.diagnostics)
    assert diagnostic.records == []


@pytest.mark.parametrize(
    "rows,valid", [((3,), (2,)), ((3, 2), (2, 0)), ((0, 2), (0, 1))]
)
@pytest.mark.parametrize("native_tp_size,role_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("hybrid", [None, False, True])
def test_layer_major_graph_body_sends_native_complete_moe_once_with_padding_zeroed(
    rows,
    valid,
    native_tp_size,
    role_rank,
    hybrid,
    monkeypatch,
):
    case = make_ffn_graph_case(
        rows=rows,
        valid=valid,
        native_tp_size=native_tp_size,
        role_rank=role_rank,
        pipeline_factory=(
            lambda bank: (
                attach_pipeline(
                    monkeypatch, pipeline_module, bank, hybrid=hybrid
                ).pipeline
            )
        )
        if hybrid is not None
        else None,
    )
    payloads = queue_ffn_graph_inputs(case)
    assert case.driver.run() is None

    assert case.events == [
        (kind, stage, shape)
        for layer in case.bank.layer_indices
        for stage, count in enumerate(rows)
        if count
        for kind, shape in (
            ("receive", (count, 4)),
            ("receive", (count, 4)),
            ("receive", (count,)),
            ("send", (count, 4)),
        )
    ]
    for stage, count in enumerate(rows):
        if not count:
            continue
        outputs = [
            message[2]
            for message in case.bank.exchanges[stage].endpoint.messages
            if message[0] == "send"
        ]
        for layer, output in zip(case.bank.layer_indices, outputs, strict=True):
            expected = staged_ffn_expected_output(payloads[layer, stage], layer)
            expected[valid[stage] :] = 0
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_new_parent_counts_and_payloads_refresh_without_rebuilding_graph_storage():
    case = make_ffn_graph_case(rows=(3,), valid=(2,))
    storage = case.bank.buffers(0)
    for valid, offset in ((2, 0), (0, 10), (3, 20)):
        case.bank.update_counts(make_graph_stage_plan(case.bank, valid=(valid,)))
        payloads = queue_ffn_graph_inputs(case, offset=offset)
        case.driver.run()
        output = case.bank.exchanges[0].endpoint.messages[-1][2]
        expected = staged_ffn_expected_output(payloads[1, 0], 1)
        expected[valid:] = 0
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert case.bank.buffers(0) is storage


@pytest.mark.parametrize("recv,cross", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("rows,valid", [((3, 2), (2, 0)), ((0, 2), (0, 1))])
@pytest.mark.parametrize("exchange_order", ["stage_serial", "bulk_v1"])
def test_ffn_policy_preserves_wire_and_native_outputs(  # long-test: output/wire.
    monkeypatch, recv, cross, rows, valid, exchange_order
):
    selection = select_hccl_overlap(
        HcclOverlapSettings(
            graph_u2_ffn_recv_stream=recv, graph_u2_ffn_cross_layer=cross
        ),
        role="ffn",
        phase="graph_capture",
        num_stages=2,
    )
    case = make_ffn_graph_case(
        rows=rows,
        valid=valid,
        exchange_order=exchange_order,
        pipeline_factory=lambda bank: (
            attach_pipeline(
                monkeypatch, pipeline_module, bank, selection=selection
            ).pipeline
        ),
    )
    payloads = queue_ffn_graph_inputs(case)
    assert case.driver.run() is None
    serial = [
        (kind, stage, shape)
        for layer in case.bank.layer_indices
        for stage, count in enumerate(rows)
        if count
        for kind, shape in (
            ("receive", (count, 4)),
            ("receive", (count, 4)),
            ("receive", (count,)),
            ("send", (count, 4)),
        )
    ]
    bulk = [
        (kind, stage, shape)
        for layer in case.bank.layer_indices
        for kind in ("receive", "send")
        for stage, count in enumerate(rows)
        if count
        for shape in (
            ((count, 4), (count, 4), (count,)) if kind == "receive" else ((count, 4),)
        )
    ]
    assert case.events == (bulk if exchange_order == "bulk_v1" else serial)
    for stage, count in enumerate(rows):
        if count:
            outputs = [
                message[2]
                for message in case.bank.exchanges[stage].endpoint.messages
                if message[0] == "send"
            ]
            for layer, output in zip(case.bank.layer_indices, outputs, strict=True):
                expected = staged_ffn_expected_output(payloads[layer, stage], layer)
                expected[valid[stage] :] = 0
                torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_bulk_ffn_requires_a_pipeline_before_any_wire():
    with pytest.raises(ValueError, match="actual compute pipeline"):
        make_ffn_graph_case(exchange_order="bulk_v1")


def test_bulk_failure_retains_prior_outputs_until_external_supervision(monkeypatch):
    case = make_ffn_graph_case(
        exchange_order="bulk_v1",
        pipeline_factory=lambda bank: (
            attach_pipeline(monkeypatch, pipeline_module, bank).pipeline
        ),
    )
    payloads = queue_ffn_graph_inputs(case)
    moe = case.model.model.layers[0].mlp
    moe.fail_stage = 1
    with pytest.raises(RuntimeError, match="controlled graph MoE failure"):
        case.driver.run()
    torch.testing.assert_close(
        case.bank.buffers(0).output,
        staged_ffn_expected_output(payloads[0, 0], 0),
        rtol=0,
        atol=0,
    )
    assert not any(event[0] == "send" for event in case.events)
    with pytest.raises(RuntimeError, match="failed"):
        case.driver.run()


@pytest.mark.parametrize("rows,valid", [((3, 2), (2, 0)), ((3, 3), (3, 2))])
@pytest.mark.parametrize("order", ["bulk_v1", "cross_layer_v1"])
def test_bulk_preserves_both_stage_outputs_when_native_calls_reuse_one_workspace(
    monkeypatch, rows, valid, order
):
    case = make_ffn_graph_case(
        rows=rows,
        valid=valid,
        reuse_workspace=True,
        layer_count=3,
        exchange_order=order,
        pipeline_factory=lambda bank: (
            attach_pipeline(monkeypatch, pipeline_module, bank).pipeline
        ),
    )
    payloads = queue_ffn_graph_inputs(case)
    case.driver.run()
    for stage, exchange in enumerate(case.bank.exchanges):
        outputs = [
            message[2] for message in exchange.endpoint.messages if message[0] == "send"
        ]
        for layer, output in zip(case.bank.layer_indices, outputs, strict=True):
            expected = staged_ffn_expected_output(payloads[layer, stage], layer)
            expected[valid[stage] :] = 0
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("defect", ["shape", "dtype", "layout", "device"])
@pytest.mark.parametrize("order", ["bulk_v1", "cross_layer_v1"])
def test_bulk_rejects_native_output_instead_of_broadcasting_or_casting(
    monkeypatch, defect, order
):
    case = make_ffn_graph_case(
        output_defect=defect,
        exchange_order=order,
        pipeline_factory=lambda bank: (
            attach_pipeline(monkeypatch, pipeline_module, bank).pipeline
        ),
    )
    queue_ffn_graph_inputs(case)
    with pytest.raises(ValueError, match="static BF16 shape/device/layout"):
        case.driver.run()
    assert not any(event[0] == "send" for event in case.events)
    torch.testing.assert_close(
        case.bank.buffers(0).output, torch.zeros((3, 4), dtype=torch.bfloat16)
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("data_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("use_sequence_parallel_moe", True),
        ("tensor_parallel_size", 2),
        ("rank", 1),
    ],
)
def test_ffn_graph_rejects_invalid_native_topology_before_any_wire(field, value):
    case = make_ffn_graph_case()
    setattr(case.parallel, field, value)
    with pytest.raises(ValueError, match="paired native TP"):
        HcclV41FFNGraph(case.model, case.contexts, case.bank, case.parallel)
    assert case.events == []


@pytest.mark.parametrize("change", ["mode", "stage", "ids", "count", "layers"])
def test_ffn_graph_rejects_context_or_layer_ownership_before_any_wire(change):
    case = make_ffn_graph_case()
    contexts = case.contexts
    if change == "mode":
        contexts[0].cudagraph_runtime_mode = CUDAGraphMode.NONE
    elif change == "stage":
        contexts[0].ubatch_idx = 1
    elif change == "ids":
        contexts[0].input_ids = contexts[0].input_ids.clone()
    elif change == "count":
        contexts = contexts[:1]
    else:
        case.model.model.end_layer = 1
    with pytest.raises(ValueError, match="static layer/stage layout|FULL contexts"):
        HcclV41FFNGraph(case.model, contexts, case.bank, case.parallel)
    assert case.events == []


@pytest.mark.parametrize("pipelined", [False, True])
def test_native_moe_error_restores_callers_context_and_sends_no_output(
    monkeypatch, pipelined
):
    case = make_ffn_graph_case(
        pipeline_factory=(
            lambda bank: attach_pipeline(monkeypatch, pipeline_module, bank).pipeline
        )
        if pipelined
        else None,
    )
    queue_ffn_graph_inputs(case)
    case.model.model.layers[0].mlp.fail = True
    outer = ForwardContext({}, {}, {})
    with override_forward_context(outer):
        with pytest.raises(RuntimeError, match="controlled graph MoE failure"):
            case.driver.run()
        assert get_forward_context() is outer
    assert case.events == [
        ("receive", 0, (3, 4)),
        ("receive", 0, (3, 4)),
        ("receive", 0, (3,)),
    ]


def test_foreign_pipeline_bank_is_rejected_before_any_ffn_wire(monkeypatch):
    case = make_ffn_graph_case()
    other = make_ffn_graph_case()
    pipeline = attach_pipeline(monkeypatch, pipeline_module, other.bank).pipeline
    with pytest.raises(ValueError, match="retained stage bank"):
        HcclV41FFNGraph(
            case.model, case.contexts, case.bank, case.parallel, pipeline=pipeline
        )
    assert case.events == other.events == []


@pytest.mark.parametrize(
    "rows,valid", [((3, 2), (2, 0)), ((0, 2), (0, 0)), ((3, 0), (1, 0))]
)
@pytest.mark.parametrize(
    "tp,rank,ep_size",
    [(1, 0, None), (2, 0, None), (2, 1, None), (1, 0, 4), (1, 3, 4)],
)
def test_cross_layer_native_moe_compute_order_and_each_peer_output_are_preserved(
    monkeypatch, rows, valid, tp, rank, ep_size
):
    case = make_ffn_graph_case(
        rows=rows,
        valid=valid,
        layer_count=3,
        reuse_workspace=True,
        native_tp_size=tp,
        role_rank=rank,
        expert_parallel_size=ep_size,
        exchange_order="cross_layer_v1",
        pipeline_factory=lambda bank: (
            attach_pipeline(monkeypatch, pipeline_module, bank).pipeline
        ),
    )
    payloads = queue_ffn_graph_inputs(case)
    case.driver.run()
    assert case.compute_events == [
        (layer, stage)
        for layer in (0, 1, 2)
        for stage, count in enumerate(rows)
        if count
    ]
    for stage, exchange in enumerate(case.bank.exchanges):
        if exchange is None:
            continue
        sent = [
            message[2] for message in exchange.endpoint.messages if message[0] == "send"
        ]
        for layer, actual in enumerate(sent):
            expected = staged_ffn_expected_output(payloads[layer, stage], layer)
            expected[valid[stage] :] = 0
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cross_layer_partial_failure_keeps_both_stage_banks_and_rejects_reentry(
    monkeypatch,
):
    case = make_ffn_graph_case(
        layer_count=3,
        reuse_workspace=True,
        exchange_order="cross_layer_v1",
        pipeline_factory=lambda bank: (
            attach_pipeline(monkeypatch, pipeline_module, bank).pipeline
        ),
    )
    payloads = queue_ffn_graph_inputs(case)
    case.model.model.layers[1].mlp.fail_stage = 0
    with pytest.raises(RuntimeError, match="controlled graph MoE failure"):
        case.driver.run()
    for stage in (0, 1):
        expected = staged_ffn_expected_output(payloads[0, stage], 0)
        if stage == 0:
            expected[2:] = 0
        torch.testing.assert_close(
            case.bank.buffers(stage).output, expected, rtol=0, atol=0
        )
    assert [event[1] for event in case.events if event[0] == "send"] == [0]
    with pytest.raises(RuntimeError, match="failed"):
        case.driver.run()

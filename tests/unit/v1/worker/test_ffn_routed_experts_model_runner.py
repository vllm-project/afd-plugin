# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for ``GPUFFNRoutedExpertsModelRunner`` with a fake connector."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.forward_context import get_forward_context  # noqa: E402

from afd_plugin.v1.worker import (  # noqa: E402
    ffn_model_runner,
    ffn_routed_experts_model_runner,
)
from afd_plugin.v1.worker.ffn_model_runner import GPUFFNModelRunner  # noqa: E402
from afd_plugin.v1.worker.ffn_routed_experts_model_runner import (  # noqa: E402
    GPUFFNRoutedExpertsModelRunner,
)
from tests.unit.fakes.connector import (  # noqa: E402
    FakeRoutedConnector,
)

MOE_LAYERS = (1, 3)


class _LayerNamedExperts:
    """Experts whose per-layer callable is the layer's name, ``w<layer>``."""

    moe_layer_indices = MOE_LAYERS
    spec: str | tuple[tuple[str, ...] | str, ...] = "spec"

    def __init__(self) -> None:
        self.reserved: tuple[int, int] | None = None

    def layer(self, layer_idx):
        return f"w{layer_idx}"

    def reserve(self, max_rows, top_k):
        self.reserved = (max_rows, top_k)


def _runner(connector=None):
    runner = object.__new__(GPUFFNRoutedExpertsModelRunner)
    runner.connector = connector or FakeRoutedConnector()
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1, use_sequence_parallel_moe=False
        ),
        compilation_config=SimpleNamespace(
            fast_moe_cold_start=False, static_forward_context={}
        ),
    )
    runner.moe_layer_indices = MOE_LAYERS
    runner.experts = _LayerNamedExperts()
    runner._experts_rows = None
    runner.use_cuda_graph = False
    runner._cuda_graphs = {}
    runner.prof = None
    return runner


def _dp(*tokens):
    return SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor(tokens))


def _recv_and_run(stage, layer):
    return [("recv", stage), ("run", f"rows{stage}", f"w{layer}")]


def _send(stage):
    return [("send", f"out(rows{stage})", stage)]


def test_forward_follows_attention_dbo_order_then_joins_lanes():
    """For layers (1, 3) and stages (0, 1) the FFN issues Attention's DBO
    micro-batch order: both stages dispatch layer 1, then each stage sends
    its layer-1 result just before dispatching layer 3, and the last results
    go back at the end. Each recv runs that layer's experts; the lanes rejoin
    once at the end.

    Why: Attention's micro-batch threads issue D0 D1 C0 D0' C1 D1' and
    dispatch/combine can block the host, so sending stage 0 right after its
    experts (D0 C0 D1) hung every rank in the graph+DBO warmup. A CUDA-graph
    capture also fails if forked lane streams are not joined.
    """
    runner = _runner()

    output = runner._ffn_forward(dp_metadata_list={1: _dp(3), 0: _dp(5)})

    first, last = MOE_LAYERS
    expected = [
        *_recv_and_run(0, first),
        *_recv_and_run(1, first),
        *_send(0),
        *_recv_and_run(0, last),
        *_send(1),
        *_recv_and_run(1, last),
        *_send(0),
        *_send(1),
        ("sync",),
    ]
    assert runner.connector.events == expected
    assert output == "out(rows1)"
    assert len(runner.connector.control_updates) == 1


def test_forward_with_one_stage_sends_each_layer_before_the_next_recv():
    """With one stage the order is recv, run, send per MoE layer.

    Why: without DBO, Attention combines a layer before it dispatches the next.
    """
    runner = _runner()

    runner._ffn_forward(dp_metadata_list={0: _dp(5)})

    first, last = MOE_LAYERS
    assert runner.connector.events == [
        *_recv_and_run(0, first),
        *_send(0),
        *_recv_and_run(0, last),
        *_send(0),
        ("sync",),
    ]


class _ContextReadingConnector(FakeRoutedConnector):
    """Records the forward context each expert pass sees."""

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[tuple[object, object]] = []

    def run_experts(self, payload, layer_experts):
        context = get_forward_context()
        self.contexts.append((context.attn_metadata, context.dp_metadata))
        return super().run_experts(payload, layer_experts)


@pytest.mark.parametrize(
    "handoff_capture", [False, True], ids=["dbo-order", "handoff-capture"]
)
def test_experts_run_inside_an_empty_forward_context(monkeypatch, handoff_capture):
    """Every expert pass, in either layer order, sees an empty forward context.

    Why: vLLM's Humming kernels read the forward context in ``apply`` and
    assert when none is set; routing already ran on Attention, so it carries
    no attention or DP metadata.
    """
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: handoff_capture
    )
    connector = _ContextReadingConnector()
    connector.combine_sm_handoff = handoff_capture
    runner = _runner(connector)

    runner._ffn_forward(dp_metadata_list={0: _dp(5), 1: _dp(3)})

    assert connector.contexts == [(None, None)] * (len(MOE_LAYERS) * 2)


@pytest.mark.parametrize(
    ("handoff", "capturing", "handoff_order"),
    [(True, True, True), (True, False, False), (False, True, False)],
    ids=["handoff-captured", "handoff-eager", "captured-without-handoff"],
)
def test_forward_sends_each_stage_after_its_experts_only_in_a_handoff_capture(
    monkeypatch, handoff, capturing, handoff_order
):
    """With ``combine_sm_handoff`` a captured step sends each stage's result
    right after its experts (D0 E0 C0 D1 E1 C1 per layer); eager steps and
    captures without the option keep Attention's DBO order.

    Why: the other stage's expert pass can only wait on the GPU for a combine
    issued before it, while eager dispatch and combine can block the host, so
    the handoff order is safe only inside a graph.
    """
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    connector = FakeRoutedConnector()
    connector.combine_sm_handoff = handoff
    runner = _runner(connector)

    runner._ffn_forward(dp_metadata_list={0: _dp(5), 1: _dp(3)})

    first, last = MOE_LAYERS
    if handoff_order:
        expected = [
            *[
                event
                for layer in (first, last)
                for stage in (0, 1)
                for event in (*_recv_and_run(stage, layer), *_send(stage))
            ],
            ("sync",),
        ]
    else:
        expected = [
            *_recv_and_run(0, first),
            *_recv_and_run(1, first),
            *_send(0),
            *_recv_and_run(0, last),
            *_send(1),
            *_recv_and_run(1, last),
            *_send(0),
            *_send(1),
            ("sync",),
        ]
    assert connector.events == expected


def test_forward_skips_control_update_inside_capture():
    runner = _runner()

    runner._ffn_forward(dp_metadata_list={0: _dp(1)}, update_connector_state=False)

    assert runner.connector.control_updates == []
    assert runner.connector.events[-1] == ("sync",)


def test_eager_fallback_keeps_attention_replay_flag():
    """A step Attention replays but the FFN has no graph for runs eagerly
    with ``is_graph_replaying`` still set in the control payload.

    Why: the connector then plans the step like Attention (no host sync).
    """
    runner = _runner()
    runner.use_cuda_graph = True

    runner.execute_model(
        dp_metadata_list={0: _dp(4)},
        is_graph_replaying=True,
    )

    (payload,) = runner.connector.control_updates
    assert payload.is_graph_replaying is True
    assert payload.is_graph_capturing is False


def test_constructor_rejects_connectors_without_routed_rows(monkeypatch):
    def base_init(self, vllm_config, device, *, afd_cudagraph_policy):
        self.connector = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(GPUFFNModelRunner, "__init__", base_init)

    with pytest.raises(TypeError, match="is not an AFDRoutedExpertsConnector"):
        GPUFFNRoutedExpertsModelRunner(
            SimpleNamespace(), torch.device("cpu"), afd_cudagraph_policy=None
        )


def test_ffn_load_binds_experts_in_runtime_pool_before_handshake(
    monkeypatch,
):  # long-test: transport handshake covers both allocation pools
    runner = _runner()
    runner.load_config = SimpleNamespace()
    runner.model_config = SimpleNamespace()
    pools = []

    @contextmanager
    def allocation(label):
        pools.append(label)
        try:
            yield
        finally:
            pools.pop()

    def load_model(config):
        model = torch.nn.Identity()
        model.spec = (config.load_format, *pools)
        return model

    def make_experts(model):
        experts = _LayerNamedExperts()
        experts.spec = (model.spec, *pools)
        return experts

    monkeypatch.setattr(
        ffn_model_runner,
        "DeviceMemoryProfiler",
        lambda: nullcontext(SimpleNamespace(consumed_memory=0)),
    )
    monkeypatch.setattr(
        ffn_model_runner,
        "get_model_loader",
        lambda config: SimpleNamespace(load_model=lambda **kwargs: load_model(config)),
    )
    monkeypatch.setattr(
        ffn_routed_experts_model_runner, "FFNRoutedExperts", make_experts
    )

    runner.load_model(
        load_dummy_weights=True,
        weights_allocation_context=allocation("weights"),
        runtime_allocation_context=allocation("runtime"),
    )

    assert not runner.connector.is_initialized
    runner.initialize_afd_connector()
    assert runner.connector.init_kwargs == {
        "moe_layer_indices": MOE_LAYERS,
        "experts_spec": (("dummy", "weights"), "runtime"),
    }


def test_connector_checks_the_experts_spec_then_bounds_the_workspaces():
    """The connector receives the experts' spec for its cross-rank handshake,
    and the experts reserve workspaces for the connector's receive bound.

    Why: an FFN rank whose kernels cannot take the wire format must fail at
    startup, and a graph replay must never allocate a kernel workspace.
    """
    runner = _runner()

    runner.initialize_afd_connector()

    assert runner.connector.init_kwargs == {
        "moe_layer_indices": MOE_LAYERS,
        "experts_spec": "spec",
    }
    assert runner.experts.reserved == FakeRoutedConnector.max_received_rows

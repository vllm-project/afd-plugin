# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers.fused_moe.runner import (  # noqa: E402
    moe_runner as native_moe_runner,
)

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v4 as adapter  # noqa: E402
from tests.unit.fakes.connector import (  # noqa: E402
    ProxyConnector,
    install_proxy_context,
)
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

HIDDEN_SIZE = 8
HASH_LAYER, GATED_LAYER = 0, 1
ROUTED_SCALING_FACTOR = 1.5


class _FakeAttention(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()


class _RecordingSharedExperts(nn.Module):
    """vLLM's shared-expert MLP, recording its inputs and contributing nothing."""

    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__()
        self.inputs: list = []

    def forward(self, hidden_states):
        self.inputs.append(hidden_states)
        return torch.zeros_like(hidden_states)


class _CombineConnector(ProxyConnector):
    """Combine fills the buffer it is given, as DeepEP M2N does."""

    def recv_ffn_output(self, *, ref_tensor, ubatch_idx, context=None):
        self.events.append(("recv", ref_tensor, ubatch_idx))
        return ref_tensor.fill_(1.0)


def _attention_layer(
    monkeypatch, layer_idx: int, *, connector: str = "P2pNcclAFDConnector"
):
    """An Attention-role decoder layer around vLLM's real ``DeepseekV4MoE``."""
    hf_config = SimpleNamespace(
        hidden_size=HIDDEN_SIZE,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        n_shared_experts=1,
        vocab_size=32,
        hidden_act="silu",
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        scoring_func="sqrtsoftplus",
        topk_method="noaux_tc",
        swiglu_limit=10.0,
        norm_topk_prob=True,
        mlp_layer_types=["hash_moe", "moe"],
        rms_norm_eps=1e-6,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        hc_eps=1e-6,
    )
    config = attention_moe_vllm_config(
        connector=connector,
        compute_gate_on_attention=connector == DEEPEP_M2N_CONNECTOR,
        hf_config=hf_config,
    )
    native = adapter.native
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    # The native block builds its gate and shared experts before AFD drops them.
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(
        native, "get_ep_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(native, "_select_dsv4_attn_cls", lambda _config: _FakeAttention)
    monkeypatch.setattr(adapter, "afd_v4_attention_cls", lambda attn_cls: attn_cls)
    with set_current_vllm_config(config):
        return adapter.AFDDeepseekV4DecoderLayer(
            config, prefix=f"model.layers.{layer_idx}"
        )


@pytest.mark.parametrize("layer_idx", [HASH_LAYER, GATED_LAYER])
def test_v4_attention_moe_block_is_native_with_remote_experts(monkeypatch, layer_idx):
    """Why: Attention runs vLLM's own MoE block and holds none of its weights."""
    native_factory = adapter.native.FusedMoEFactory

    layer = _attention_layer(monkeypatch, layer_idx)

    assert type(layer.ffn) is adapter.native.DeepseekV4MoE
    assert isinstance(layer.ffn.experts, remote.AFDRemoteMoERunner)
    assert layer.ffn.experts.layer_idx == layer_idx
    assert list(layer.ffn.parameters()) == []
    assert list(layer.ffn.buffers()) == []
    assert adapter.native.FusedMoEFactory is native_factory


def test_v4_attention_restores_factory_after_failed_construction(monkeypatch):
    native_factory = adapter.native.FusedMoEFactory

    def fail(*args, **kwargs):
        raise RuntimeError("no experts")

    monkeypatch.setattr(adapter, "build_expert", fail)
    with pytest.raises(RuntimeError, match="no experts"):
        _attention_layer(monkeypatch, HASH_LAYER)

    assert adapter.native.FusedMoEFactory is native_factory


def test_v4_attention_refuses_a_replaced_experts_factory(monkeypatch):
    """Why: a nested swap, or someone else's, would stack with this one."""
    monkeypatch.setattr(adapter.native, "FusedMoEFactory", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="already replaced"):
        _attention_layer(monkeypatch, HASH_LAYER)


@pytest.mark.parametrize("layer_idx", [HASH_LAYER, GATED_LAYER])
def test_v4_attention_moe_block_sends_token_ids(monkeypatch, layer_idx):
    events: list[tuple] = []
    install_proxy_context(monkeypatch, events)
    layer = _attention_layer(monkeypatch, layer_idx)
    hidden_states = torch.full((2, HIDDEN_SIZE), 8.0)
    input_ids = torch.tensor([11, 13], dtype=torch.int32)

    # vLLM's decoder layer calls its MoE as ffn(x, input_ids, mega_gate_metadata).
    output = layer.ffn(hidden_states, input_ids, None)

    assert adapter.AFDDeepseekV4ForCausalLM.afd_requires_input_ids
    assert [event[0] for event in events] == ["send", "yield", "recv"]
    assert events[0][2].metadata.layer_idx == layer_idx
    assert set(events[0][3]) == {"input_ids"}
    assert events[0][3]["input_ids"] is input_ids
    # The DBO yield switches the microbatch; the receive keeps the sent stage.
    assert events[2][2] == events[0][2].metadata.stage_idx
    assert torch.equal(output, hidden_states * 0.25)


@pytest.mark.parametrize("layer_idx", [HASH_LAYER, GATED_LAYER])
def test_v4_attention_moe_block_requires_input_ids_before_sending(
    monkeypatch, layer_idx
):
    """Why: the FFN role waits for the token IDs of every V4 layer."""
    events: list[tuple] = []
    install_proxy_context(monkeypatch, events)
    layer = _attention_layer(monkeypatch, layer_idx)

    with pytest.raises(ValueError, match="requires input_ids"):
        layer.ffn(torch.ones((2, HIDDEN_SIZE)), None, None)

    assert events == []


@pytest.mark.parametrize("layer_idx", [HASH_LAYER, GATED_LAYER])
def test_v4_m2n_attention_block_keeps_gate_and_shared_experts(monkeypatch, layer_idx):
    """Under DeepEP M2N, Attention's native block keeps its gate (with the hash
    table on hash layers) and its shared experts, holds no routed experts, and
    its router scales the top-k weights.

    Why: the FFN runs only the routed experts on the routes it receives. As in
    native V4, the routed scale goes into the top-k weights, not the combined
    output.
    """
    native_factory = adapter.native.FusedMoEFactory

    moe = _attention_layer(monkeypatch, layer_idx, connector=DEEPEP_M2N_CONNECTOR).ffn

    assert type(moe) is adapter.native.DeepseekV4MoE
    assert isinstance(moe.experts, remote.AFDRoutedExpertsMoERunner)
    assert moe.experts.gate is moe.gate
    assert (moe.gate.tid2eid is not None) == (layer_idx == HASH_LAYER)
    assert isinstance(moe.shared_experts, adapter.native.DeepseekV4MLP)
    # The routed experts hold no weights; they only share the gate's bias.
    assert all(
        parameter is moe.gate.e_score_correction_bias
        for parameter in moe.experts.routed_experts.parameters()
    )
    assert moe.experts.router.routed_scaling_factor == ROUTED_SCALING_FACTOR
    assert moe.experts.routed_scaling_factor == 1.0
    assert adapter.native.FusedMoEFactory is native_factory


@pytest.mark.parametrize("layer_idx", [HASH_LAYER, GATED_LAYER])
def test_v4_m2n_attention_block_routes_by_token_ids_and_sends_routes(
    monkeypatch, layer_idx
):
    """Under DeepEP M2N the block routes with the token ids, sends only the
    top-k routes with the hidden states, and runs its shared experts.

    Why: hash layers route by token id on Attention, and the FFN receives no
    token ids; it runs only the routed experts.
    """
    events: list[tuple] = []
    install_proxy_context(monkeypatch, events).connector = _CombineConnector(events)
    monkeypatch.setattr(adapter.native, "DeepseekV4MLP", _RecordingSharedExperts)
    moe = _attention_layer(monkeypatch, layer_idx, connector=DEEPEP_M2N_CONNECTOR).ffn
    runner = moe.experts
    # vLLM's MoE custom op, gate GEMM and top-k kernel run only on CUDA: call
    # the runner's _forward_impl directly, without DP metadata, skip the gate
    # GEMM and route by fixed routes.
    monkeypatch.setattr(
        native_moe_runner,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=None),
    )
    monkeypatch.setattr(moe.gate, "forward", lambda states: (states, None))
    monkeypatch.setattr(
        runner,
        "_forward_entry",
        lambda states, logits, shared_input, input_ids, *_: runner._forward_impl(
            states, logits, shared_input, input_ids
        ),
    )
    topk_weights = torch.full((2, 2), 0.5)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    routed_ids: list = []

    def select_experts(hidden_states, router_logits, input_ids=None, **_kwargs):
        routed_ids.append(input_ids)
        return topk_weights, topk_ids

    monkeypatch.setattr(runner.router, "select_experts", select_experts)
    hidden_states = torch.full((2, HIDDEN_SIZE), 8.0)
    input_ids = torch.tensor([11, 13], dtype=torch.int32)

    moe(hidden_states, input_ids, None)

    (routed_input_ids,) = routed_ids
    assert routed_input_ids is input_ids
    assert [event[0] for event in events] == ["send", "yield", "recv"]
    _, sent_states, context, send_kwargs = events[0]
    assert torch.equal(sent_states, hidden_states)
    assert context.metadata.layer_idx == layer_idx
    assert send_kwargs.keys() == {"topk_ids", "topk_weights"}
    assert send_kwargs["topk_ids"] is topk_ids
    assert send_kwargs["topk_weights"] is topk_weights
    (shared_input,) = moe.shared_experts.inputs
    assert torch.equal(shared_input, hidden_states)


def test_v4_ffn_model_hands_each_layer_routed_experts_to_the_runner():
    """Why: under DeepEP M2N the FFN runs only these experts, from the native
    block vLLM loaded."""
    routed = [object(), object()]
    model = object.__new__(adapter.AFDDeepseekV4Model)
    nn.Module.__init__(model)
    model.layers = [
        SimpleNamespace(ffn=SimpleNamespace(experts=SimpleNamespace(routed_experts=r)))
        for r in routed
    ]
    causal_lm = SimpleNamespace(model=model)

    assert [
        adapter.AFDDeepseekV4ForCausalLM.get_routed_experts(causal_lm, layer_idx)
        for layer_idx in range(len(routed))
    ] == routed


def test_v4_ffn_compute_rejects_attention_role_before_input_ids(monkeypatch):
    layer = _attention_layer(monkeypatch, HASH_LAYER)

    with pytest.raises(RuntimeError, match="FFN compute is FFN-role only"):
        layer.compute_ffn_output(torch.ones((2, HIDDEN_SIZE)), input_ids=None)


def test_v4_ffn_compute_requires_input_ids(monkeypatch):
    class FakeMoE(nn.Module):
        pass

    monkeypatch.setattr(adapter.native, "DeepseekV4MoE", FakeMoE)
    layer = object.__new__(adapter.AFDDeepseekV4DecoderLayer)
    nn.Module.__init__(layer)
    layer.attn = adapter.native.PPMissingLayer()
    layer.ffn = FakeMoE()

    with pytest.raises(RuntimeError, match="FFN compute requires input_ids"):
        layer.compute_ffn_output(torch.ones((2, 4)), input_ids=None)

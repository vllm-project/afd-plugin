# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
from torch import nn  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.config.multimodal import MultiModalConfig  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402
from vllm.model_executor.models import qwen3_5 as native  # noqa: E402
from vllm.model_executor.models import utils as native_utils  # noqa: E402
from vllm.model_executor.models.utils import StageMissingLayer  # noqa: E402

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import qwen3_5 as adapter  # noqa: E402
from tests.unit.fakes.connector import install_proxy_context  # noqa: E402
from tests.unit.fakes.platform import (  # noqa: E402
    run_moe_runner_on_host,
    use_cpu_moe_factory,
)
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

QWEN_LAYER_IDX = 7
QWEN_LAYER_PREFIX = f"model.layers.{QWEN_LAYER_IDX}"
QWEN_HIDDEN_SIZE = 8
QWEN_NUM_EXPERTS = 4
QWEN_SHARED_EXPERT_SIZE = 16
# ``ProxyConnector.recv_ffn_output`` returns the reference rows times this.
FFN_OUTPUT_SCALE = 0.25
P2P_CONNECTOR = "P2pNcclAFDConnector"
NATIVE_SHARED_EXPERT_MLP = adapter.next_native.Qwen3NextMLP


class _StandInLayer(nn.Module):
    """vLLM's gate and shared-expert layers, which need tensor-parallel state."""

    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))


@pytest.fixture
def build_attention_qwen_layer(monkeypatch):
    """Builds a CUDA Attention-role Qwen3.5 decoder layer for a connector and
    an Attention TP size; DeepEP M2N computes the gate on Attention."""
    use_cpu_moe_factory(monkeypatch)
    text_config = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        rms_norm_eps=1e-6,
        num_experts=QWEN_NUM_EXPERTS,
        num_experts_per_tok=2,
        hidden_size=QWEN_HIDDEN_SIZE,
        moe_intermediate_size=16,
        norm_topk_prob=True,
        shared_expert_intermediate_size=QWEN_SHARED_EXPERT_SIZE,
        hidden_act="silu",
    )
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(
        adapter.next_native,
        "get_ep_group",
        lambda: SimpleNamespace(device_group=SimpleNamespace(size=lambda: 1)),
    )
    for name in ("GateLinear", "ReplicatedLinear", "Qwen3NextMLP"):
        monkeypatch.setattr(adapter.next_native, name, _StandInLayer)
    monkeypatch.setattr(
        adapter.native, "Qwen3NextAttention", lambda *_args, **_kwargs: nn.Identity()
    )

    def build(
        connector: str = P2P_CONNECTOR,
        tp_size: int = 1,
        shared_expert_size: int = QWEN_SHARED_EXPERT_SIZE,
    ) -> SimpleNamespace:
        text_config.shared_expert_intermediate_size = shared_expert_size
        config = attention_moe_vllm_config(
            connector=connector,
            compute_gate_on_attention=connector == DEEPEP_M2N_CONNECTOR,
            hf_text_config=text_config,
            multimodal_config=None,
        )
        config.parallel_config.tensor_parallel_size = tp_size
        monkeypatch.setattr(
            adapter.next_native,
            "get_tensor_model_parallel_world_size",
            lambda: tp_size,
        )
        with set_current_vllm_config(config):
            layer = adapter.AFDQwen3_5DecoderLayer(
                config, layer_type="full_attention", prefix=QWEN_LAYER_PREFIX
            )
        return SimpleNamespace(layer=layer, config=config)

    return build


@pytest.mark.parametrize("tp_size", [1, 2], ids=["tp1", "tp2"])
def test_attention_moe_sends_hidden_states_through_weightless_runner(
    monkeypatch, build_attention_qwen_layer, tp_size
):
    """With P2P, vLLM's MoE block keeps no gate, shared-expert or expert
    weights; its forward sends only the hidden states, tagged with the decoder
    layer, and returns the FFN output with no TP collective at any TP size.

    Why: the FFN role owns the gate, routed experts and shared expert, runs its
    native internal-router MoE on the rows it receives, and returns the
    completed output.
    """
    events: list[tuple] = []
    install_proxy_context(monkeypatch, events)
    monkeypatch.setattr(
        adapter.next_native,
        "tensor_model_parallel_all_gather",
        lambda *_args, **_kwargs: pytest.fail("unexpected TP collective"),
    )
    built = build_attention_qwen_layer(tp_size=tp_size)
    moe = built.layer.mlp
    hidden_states = torch.ones(2, QWEN_HIDDEN_SIZE)

    output = moe(hidden_states)

    assert list(moe.parameters()) == []
    assert moe.experts.shared_experts is None
    assert built.config.compilation_config.static_all_moe_layers == [
        f"{QWEN_LAYER_PREFIX}.mlp.experts"
    ]
    assert [event[0] for event in events] == ["send", "yield", "recv"]
    assert torch.equal(events[0][1], hidden_states)
    assert events[0][2].metadata.layer_idx == QWEN_LAYER_IDX
    assert events[0][3] == {}
    assert torch.equal(output, hidden_states * FFN_OUTPUT_SCALE)


def test_attention_moe_with_routes_owns_gate_and_gated_shared_expert(
    build_attention_qwen_layer,
):
    """Under DeepEP M2N, Attention owns the native gate and the gated shared
    expert, at their checkpoint names, and the runner gets that same gate and
    shared expert.

    Why: Attention routes with the checkpoint's gate and runs the shared
    expert; the FFN runs only the routed experts.
    """
    moe = build_attention_qwen_layer(connector=DEEPEP_M2N_CONNECTOR).layer.mlp

    assert set(dict(moe.named_parameters())) == {
        "gate.weight",
        "shared_expert_gate.weight",
        "shared_expert.weight",
    }
    assert moe.experts.gate is moe.gate
    assert moe.shared_expert in moe.experts.shared_experts.modules()
    assert list(moe.experts.buffers()) == []


def test_m2n_attention_rejects_a_shared_expert_fused_into_the_experts(
    monkeypatch, build_attention_qwen_layer
):
    """Under DeepEP M2N, Attention refuses a shared expert that vLLM fuses
    into the experts kernel.

    Why: the runner runs only the shared expert it is given, so a fused one
    would run nowhere and the layer would lose its output.
    """
    monkeypatch.setattr(
        adapter.next_native,
        "resolve_layer_fused_shared_expert",
        lambda *_args, **_kwargs: True,
    )

    with pytest.raises(RuntimeError, match="fused into the experts kernel"):
        build_attention_qwen_layer(connector=DEEPEP_M2N_CONNECTOR)


@pytest.mark.parametrize(
    ("connector", "tp_size", "sequence_parallel"),
    [
        (DEEPEP_M2N_CONNECTOR, 1, False),
        (DEEPEP_M2N_CONNECTOR, 2, True),
        (P2P_CONNECTOR, 2, False),
    ],
    ids=["m2n-tp1", "m2n-tp2", "p2p-tp2"],
)
def test_attention_tp_ranks_send_their_own_slice_only_with_routes(
    build_attention_qwen_layer, connector, tp_size, sequence_parallel
):
    """Only with routes and Attention TP > 1 is the MoE block sequence-parallel.

    Why: TP peers hold the same tokens, so each must send a disjoint slice.
    """
    layer = build_attention_qwen_layer(connector=connector, tp_size=tp_size).layer

    assert layer.mlp.is_sequence_parallel is sequence_parallel


@pytest.mark.parametrize(
    ("tp_size", "outcome"),
    [
        (1, nullcontext()),
        (
            2 * QWEN_NUM_EXPERTS,
            pytest.raises(ValueError, match="greater than the number of experts"),
        ),
    ],
    ids=["built", "native-error"],
)
def test_attention_moe_restores_vllm_experts_factory(
    build_attention_qwen_layer, tp_size, outcome
):
    """vLLM's experts factory is restored after the Attention MoE block, also
    when its constructor raised.

    Why: models built later in the process need vLLM's experts.
    """
    with outcome:
        build_attention_qwen_layer(tp_size=tp_size)

    assert adapter.next_native.FusedMoEFactory is fused_moe.FusedMoEFactory


@pytest.fixture
def build_with_vllm_shared_expert(monkeypatch, build_attention_qwen_layer):
    """Builds the layer with vLLM's shared-expert MLP, as Attention TP rank 0
    of 2 constructs it."""
    monkeypatch.setattr(adapter.next_native, "Qwen3NextMLP", NATIVE_SHARED_EXPERT_MLP)
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=2, rank_in_group=0)
    )
    return build_attention_qwen_layer


def test_m2n_attention_tp2_builds_the_shared_expert_whole(
    build_with_vllm_shared_expert,
):
    """Under DeepEP M2N at Attention TP 2, Attention builds the gated shared
    expert whole, not split across the TP pair.

    Why: each TP rank runs it on its own slice of the tokens, and no TP
    reduction completes a split one.
    """
    moe = build_with_vllm_shared_expert(
        connector=DEEPEP_M2N_CONNECTOR, tp_size=2
    ).layer.mlp

    assert moe.shared_expert.gate_up_proj.weight.shape == (
        2 * QWEN_SHARED_EXPERT_SIZE,
        QWEN_HIDDEN_SIZE,
    )
    assert moe.shared_expert.down_proj.weight.shape == (
        QWEN_HIDDEN_SIZE,
        QWEN_SHARED_EXPERT_SIZE,
    )


def test_p2p_attention_tp2_builds_no_shared_expert(build_with_vllm_shared_expert):
    """With P2P at Attention TP 2, Attention builds no shared expert, even one
    that TP 2 cannot split, and the model config keeps its size.

    Why: the FFN runs it; vLLM's TP linear layers reject the size.
    """
    odd_size = 3
    built = build_with_vllm_shared_expert(tp_size=2, shared_expert_size=odd_size)

    assert built.layer.mlp.shared_expert is None
    assert (
        built.config.model_config.hf_text_config.shared_expert_intermediate_size
        == odd_size
    )


class _GateStandIn(nn.Module):
    """vLLM's gate, whose logits the routes below do not use."""

    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, hidden_states):
        return hidden_states, None


class _ZeroSharedExpert(_GateStandIn):
    """vLLM's shared-expert MLP, contributing nothing."""

    def forward(self, hidden_states):
        return torch.zeros_like(hidden_states)


def _token_routes(tokens):
    """Two experts per token number, so each route names its token."""
    tokens = tokens.to(torch.int32)
    return torch.stack((tokens % 4, (tokens + 1) % 4), dim=1)


def test_attention_tp2_sends_each_token_once_and_padding_unrouted(
    monkeypatch, build_attention_qwen_layer
):
    """With routes and Attention TP 2, three tokens reach the connector as
    rank 0's tokens 1-2 and rank 1's token 3 plus one padding row. Across the
    two ranks each token is sent once with its own routes, and the padding
    row's top-k IDs are all ``UNROUTED_EXPERT_ID``.

    Why: TP peers hold the same tokens. A token sent by both ranks would run
    its experts twice, and a routed padding row would run experts for a row
    the TP gather drops.
    """
    num_tokens, tp_size = 3, 2
    monkeypatch.setattr(adapter.next_native, "GateLinear", _GateStandIn)
    monkeypatch.setattr(adapter.next_native, "Qwen3NextMLP", _ZeroSharedExpert)
    moe = build_attention_qwen_layer(
        connector=DEEPEP_M2N_CONNECTOR, tp_size=tp_size
    ).layer.mlp
    runner = moe.experts
    # Without DP metadata (Attention DP1, as in the TP2 E2E case), routed by
    # token number. The token split stays vLLM's sequence_parallel_chunk.
    run_moe_runner_on_host(
        monkeypatch,
        runner,
        lambda hidden_states, **_: (
            torch.full((hidden_states.shape[0], 2), 0.5),
            _token_routes(hidden_states[:, 0]),
        ),
    )
    monkeypatch.setattr(
        adapter.next_native,
        "sequence_parallel_chunk",
        native_utils.sequence_parallel_chunk_impl,
    )
    monkeypatch.setattr(
        native_utils, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(
        adapter.next_native,
        "tensor_model_parallel_all_gather",
        lambda tensor, dim: torch.cat([tensor] * tp_size, dim),
    )
    # Token n's row is all n; padding rows are zeros.
    tokens = torch.arange(1, num_tokens + 1, dtype=torch.float32)
    hidden_states = tokens.unsqueeze(1).repeat(1, QWEN_HIDDEN_SIZE)

    sent_tokens: list[float] = []
    padding_rows = 0
    for tp_rank in range(tp_size):
        events: list[tuple] = []
        install_proxy_context(monkeypatch, events).tokens_lens = [num_tokens]
        for module in (remote, native_utils):
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_rank", lambda rank=tp_rank: rank
            )

        moe(hidden_states.clone())

        (send,) = [event for event in events if event[0] == "send"]
        sent_states, sent_ids = send[1], send[3]["topk_ids"]
        unrouted = sent_ids == remote.UNROUTED_EXPERT_ID
        padding = unrouted.all(dim=1)
        assert torch.equal(unrouted.any(dim=1), padding)
        assert not sent_states[padding].any()
        rank_tokens = sent_states[~padding, 0]
        assert torch.equal(sent_ids[~padding], _token_routes(rank_tokens))
        sent_tokens += rank_tokens.tolist()
        padding_rows += int(padding.sum())

    assert sorted(sent_tokens) == tokens.tolist()
    assert padding_rows == 1


def test_ffn_model_hands_each_layer_routed_experts_to_the_runner():
    """The FFN model returns each MoE layer's local experts, through the
    conditional-generation and causal-LM shells.

    Why: under DeepEP M2N the FFN runs only these experts, from the native
    block vLLM loaded.
    """
    routed = [object(), object()]
    layers = []
    for routed_experts in routed:
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.Module()
        layer.mlp.experts.routed_experts = routed_experts
        layers.append(layer)
    model = object.__new__(adapter.AFDQwen3_5Model)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(layers)
    language_model = object.__new__(adapter.AFDQwen3_5MoeForCausalLM)
    nn.Module.__init__(language_model)
    language_model.model = model
    conditional = object.__new__(adapter.AFDQwen3_5MoeForConditionalGeneration)
    nn.Module.__init__(conditional)
    conditional.language_model = language_model

    assert conditional.get_routed_experts(1) is routed[1]


def test_ffn_compute_ffn_output_calls_native_internal_router():
    calls = []

    class FakeInternalMoe(native.Qwen3NextSparseMoeBlock):
        def forward(self, hidden_states):
            calls.append(hidden_states)
            return hidden_states + 1

    moe = object.__new__(FakeInternalMoe)
    nn.Module.__init__(moe)
    moe.experts = type("Experts", (), {"gate": object()})()
    layer = object.__new__(adapter.AFDQwen3_5DecoderLayer)
    nn.Module.__init__(layer)
    layer.afd_role = "ffn"
    layer.mlp = moe
    hidden_states = torch.zeros(2, 4)

    output = layer.compute_ffn_output(hidden_states)

    assert torch.equal(output, hidden_states + 1)


def test_ffn_compute_ffn_output_rejects_external_router():
    moe = object.__new__(native.Qwen3NextSparseMoeBlock)
    nn.Module.__init__(moe)
    moe.experts = type("Experts", (), {"gate": None})()
    layer = object.__new__(adapter.AFDQwen3_5DecoderLayer)
    nn.Module.__init__(layer)
    layer.afd_role = "ffn"
    layer.mlp = moe

    with pytest.raises(RuntimeError, match="must use its local router"):
        layer.compute_ffn_output(torch.zeros(2, 4))


def _bare_module(cls):
    module = object.__new__(cls)
    nn.Module.__init__(module)
    return module


def test_conditional_generation_routes_ffn_compute_to_text_model_layer():
    """The checkpoint wrapper reaches the text model's decoder layer.

    Why: the FFN runner calls the hooks on the object ``get_model()`` returns,
    which is the multimodal wrapper; its ``afd_inner_model`` override must pick
    ``language_model.model``, not the wrapper or the causal LM.
    """

    class OffsetInternalMoe(native.Qwen3NextSparseMoeBlock):
        def forward(self, hidden_states):
            return hidden_states + self.offset

    layers = []
    for offset in (1.0, 2.0):
        moe = _bare_module(OffsetInternalMoe)
        moe.experts = type("Experts", (), {"gate": object()})()
        moe.offset = offset
        layer = _bare_module(adapter.AFDQwen3_5DecoderLayer)
        layer.afd_role = "ffn"
        layer.mlp = moe
        layers.append(layer)
    text_model = _bare_module(adapter.AFDQwen3_5Model)
    text_model.layers = nn.ModuleList(layers)
    text_model.start_layer, text_model.end_layer = 0, len(layers)
    causal_lm = _bare_module(adapter.AFDQwen3_5MoeForCausalLM)
    causal_lm.model = text_model
    wrapper = _bare_module(adapter.AFDQwen3_5MoeForConditionalGeneration)
    wrapper.language_model = causal_lm
    hidden_states = torch.zeros(2, 4)

    assert wrapper.afd_inner_model() is text_model
    assert wrapper.get_experts_layer_indices() == (0, 1)
    assert torch.equal(wrapper.compute_ffn_output(hidden_states, 1), hidden_states + 2)
    assert torch.equal(
        causal_lm.compute_ffn_output(hidden_states, 0), hidden_states + 1
    )


@pytest.fixture
def qwen_causal_config(monkeypatch, build_attention_qwen_layer):
    """Keep the native VllmConfig and isolate the distributed model allocation."""
    built = build_attention_qwen_layer()
    built.config.model_config.head_dtype = built.config.model_config.dtype
    config = built.config.model_config.hf_text_config
    config.vocab_size = QWEN_HIDDEN_SIZE
    config.tie_word_embeddings = False
    model = _bare_module(adapter.AFDQwen3_5Model)
    model.start_layer, model.end_layer = QWEN_LAYER_IDX, QWEN_LAYER_IDX + 1
    model.layers = nn.ModuleList([built.layer])
    model.make_empty_intermediate_tensors = (
        native.make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], QWEN_HIDDEN_SIZE
        )
    )
    monkeypatch.setattr(adapter, "AFDQwen3_5Model", lambda **_kwargs: model)
    monkeypatch.setattr(
        native, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    monkeypatch.setattr(native, "ParallelLMHead", _StandInLayer)
    return built.config


def test_qwen_causal_lm_exposes_expert_layers_with_native_cache_config(
    qwen_causal_config,
):
    with set_current_vllm_config(qwen_causal_config):
        causal_lm = adapter.AFDQwen3_5MoeForCausalLM(vllm_config=qwen_causal_config)

    assert causal_lm.get_experts_layer_indices() == (QWEN_LAYER_IDX,)


@pytest.mark.parametrize(
    ("connector", "gate_on_attention"),
    [(P2P_CONNECTOR, False), (DEEPEP_M2N_CONNECTOR, True)],
    ids=["p2p", "deepep-m2n"],
)
def test_qwen_text_only_uses_upstream_missing_vision_tower_stage(
    monkeypatch, connector, gate_on_attention
):  # long-test: native multimodal constructor consumes the text-only AFD wrapper
    class FakeCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.make_empty_intermediate_tensors = object()

    class FakeVisionTower(nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

    multimodal_config = MultiModalConfig(
        language_model_only=True,
        mm_device_do_normalize=False,
    )
    # Native _mark_tower_model resolves the MM config through the
    # ModelConfig method rather than the raw attribute.
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            vision_config=SimpleNamespace(out_hidden_size=8),
        ),
        hf_text_config=SimpleNamespace(shared_expert_intermediate_size=16),
        multimodal_config=multimodal_config,
        get_multimodal_config=lambda: multimodal_config,
    )
    vllm_config = SimpleNamespace(
        lora_config=None,
        model_config=model_config,
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            pipeline_parallel_size=1,
            use_sequence_parallel_moe=False,
        ),
        speculative_config=None,
    )
    monkeypatch.setattr(
        adapter,
        "parse_optional_afd_config",
        lambda *_args, **_kwargs: SimpleNamespace(
            role="attention",
            connector=connector,
            compute_gate_on_attention=gate_on_attention,
        ),
    )
    monkeypatch.setattr(adapter.native, "Qwen3_VisionTransformer", FakeVisionTower)
    monkeypatch.setattr(
        adapter.native,
        "cached_tokenizer_from_config",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        adapter,
        "AFDQwen3_5MoeForCausalLM",
        lambda **_kwargs: FakeCausalLM(),
    )
    monkeypatch.setattr(
        adapter.AFDQwen3_5MoeForConditionalGeneration,
        "set_moe_parameters",
        lambda _self: None,
    )

    model = adapter.AFDQwen3_5MoeForConditionalGeneration(
        vllm_config=vllm_config,
    )

    assert model.multimodal_config.language_model_only is True
    assert multimodal_config.get_limit_per_prompt("image") == 0
    assert multimodal_config.get_limit_per_prompt("video") == 0
    assert isinstance(model.visual, StageMissingLayer)
    assert list(model.visual.named_parameters()) == []
    assert [
        name
        for name, _parameter in model.named_parameters()
        if name.startswith("visual.")
    ] == []


@pytest.fixture
def conditional_config(monkeypatch):
    afd = SimpleNamespace(
        role="attention", connector=P2P_CONNECTOR, compute_gate_on_attention=False
    )
    config = SimpleNamespace(
        lora_config=None,
        speculative_config=None,
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(language_model_only=True),
        ),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            pipeline_parallel_size=1,
            use_sequence_parallel_moe=False,
        ),
    )
    monkeypatch.setattr(adapter, "parse_optional_afd_config", lambda *a, **kw: afd)
    monkeypatch.setattr(
        adapter.native,
        "Qwen3_VisionTransformer",
        lambda *a, **kw: pytest.fail("visual path was constructed"),
    )
    return SimpleNamespace(afd=afd, config=config)


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("afd.compute_gate_on_attention", True, "compute_gate_on_attention=true with"),
        ("afd.connector", DEEPEP_M2N_CONNECTOR, "compute_gate_on_attention=true with"),
        (
            "config.speculative_config",
            SimpleNamespace(),
            "Qwen3.5/3.6 does not support speculative decoding",
        ),
        ("config.lora_config", SimpleNamespace(), "Qwen3.5/3.6 does not support LoRA"),
        (
            "config.model_config.multimodal_config.language_model_only",
            False,
            "pass --language-model-only",
        ),
    ],
)
def test_qwen_rejects_unsupported_configuration_before_construction(
    conditional_config, path, value, message
):
    *parents, field = path.split(".")
    target = conditional_config
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, field, value)

    with pytest.raises(RuntimeError, match=message):
        adapter.AFDQwen3_5MoeForConditionalGeneration(
            vllm_config=conditional_config.config
        )


def test_qwen_m2n_rejects_config_without_shared_expert(conditional_config):
    conditional_config.afd.connector = DEEPEP_M2N_CONNECTOR
    conditional_config.afd.compute_gate_on_attention = True
    conditional_config.config.model_config.hf_text_config = SimpleNamespace(
        shared_expert_intermediate_size=0
    )

    with pytest.raises(RuntimeError, match="requires a shared expert"):
        adapter.AFDQwen3_5MoeForConditionalGeneration(
            vllm_config=conditional_config.config
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
from torch import nn  # noqa: E402
from vllm.forward_context import override_forward_context  # noqa: E402
from vllm.models.deepseek_v4.nvidia.flashmla import (  # noqa: E402
    DeepseekV4FlashMLAAttention,
)

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v4 as adapter  # noqa: E402
from tests.unit.fakes.deepseek_v4 import afd_stage_context  # noqa: E402


class _FakeStage(nn.Module):
    def __init__(self, *args, prefix: str = "", **kwargs) -> None:
        super().__init__()
        self.prefix = prefix


class _FakeMoE(_FakeStage):
    pass


class _FakeMissingLayer(_FakeStage):
    pass


def _vllm_config(*, layer_count: int = 2):
    config = SimpleNamespace(
        hc_eps=1e-6,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        hidden_size=8,
        index_topk=4,
        # vLLM 0.34 reads the hash-MoE layer count off the layer schedule;
        # transformers' DeepseekV4Config has no num_hash_layers field.
        mlp_layer_types=["hash_moe"],
        num_hidden_layers=layer_count,
        rms_norm_eps=1e-6,
        vocab_size=32,
    )
    return SimpleNamespace(
        kernel_config=SimpleNamespace(
            enable_jit_warmup=False,
            moe_backend="cutlass",
        ),
        lora_config=None,
        model_config=SimpleNamespace(hf_config=config, dtype=torch.float16),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            pipeline_parallel_size=1,
            use_sequence_parallel_moe=False,
        ),
        quant_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        speculative_config=None,
    )


@pytest.fixture
def construction_env(monkeypatch):
    monkeypatch.setattr(
        adapter.native,
        "current_platform",
        SimpleNamespace(device_type="cuda"),
    )
    monkeypatch.setattr(
        adapter.native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        adapter.native,
        "_select_dsv4_attn_cls",
        lambda _config: DeepseekV4FlashMLAAttention,
    )
    # The native constructor needs a full CUDA config; keep only the module.
    monkeypatch.setattr(
        DeepseekV4FlashMLAAttention,
        "__init__",
        lambda self, *args, **kwargs: nn.Module.__init__(self),
    )
    monkeypatch.setattr(adapter.native, "DeepseekV4MoE", _FakeMoE)
    monkeypatch.setattr(adapter.native, "PPMissingLayer", _FakeMissingLayer)
    monkeypatch.setattr(adapter.native, "RMSNorm", _FakeStage)
    monkeypatch.setattr(adapter.native, "VocabParallelEmbedding", _FakeStage)
    monkeypatch.setattr(adapter.torch.cuda, "Stream", lambda: object())

    def fake_make_layers(layer_count, layer_factory, *, prefix):
        layers = nn.ModuleList(
            layer_factory(f"{prefix}.{layer_idx}") for layer_idx in range(layer_count)
        )
        return 0, layer_count, layers

    monkeypatch.setattr(adapter.native, "make_layers", fake_make_layers)


def _make_model(
    monkeypatch,
    *,
    role: str,
    vllm_config=None,
    connector: str = "P2pNcclAFDConnector",
    compute_gate_on_attention: bool = False,
):
    afd_config = SimpleNamespace(
        compute_gate_on_attention=compute_gate_on_attention,
        connector=connector,
        role=role,
    )
    monkeypatch.setattr(
        adapter,
        "parse_afd_config",
        lambda *_args, **_kwargs: afd_config,
    )
    if vllm_config is None:
        vllm_config = _vllm_config()
    return adapter.AFDDeepseekV4Model(vllm_config=vllm_config)


def _make_layer(monkeypatch, *, role: str, layer_idx: int):
    afd_config = SimpleNamespace(connector="P2pNcclAFDConnector", role=role)
    monkeypatch.setattr(
        adapter,
        "parse_afd_config",
        lambda *_args, **_kwargs: afd_config,
    )
    return adapter.AFDDeepseekV4DecoderLayer(
        _vllm_config(),
        prefix=f"model.layers.{layer_idx}",
    )


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_v4_model_constructs_only_role_owned_decoder_stages(
    monkeypatch,
    construction_env,
    role,
):
    model = _make_model(monkeypatch, role=role)

    for layer in model.layers:
        if role == "attention":
            assert isinstance(layer.attn, DeepseekV4FlashMLAAttention)
            assert isinstance(layer.ffn, _FakeMoE)
            assert isinstance(layer.ffn.gate, adapter._FFNOwnedGate)
            assert layer.ffn.shared_experts is None
            assert hasattr(layer, "hc_attn_fn")
        else:
            assert isinstance(layer.attn, _FakeMissingLayer)
            assert isinstance(layer.ffn, _FakeMoE)
            assert not hasattr(layer, "hc_attn_fn")
            assert not hasattr(layer, "attn_norm")


def test_v4_attention_layer_skips_padding_only_dbo_stage(
    monkeypatch,
    construction_env,
):
    layer = _make_layer(monkeypatch, role="attention", layer_idx=0)
    hidden_states = torch.ones((4, 8))

    # vLLM's decoder layer calls its attention as attn(positions, x, None).
    with override_forward_context(afd_stage_context(tokens=0, stages=2)):
        output = layer.attn(torch.arange(4), hidden_states, None)

    assert torch.equal(output, torch.zeros_like(hidden_states))


@pytest.mark.parametrize("backend", sorted(adapter.native.MEGA_MOE_BACKENDS))
def test_v4_model_rejects_native_and_flashinfer_mega_backends(
    monkeypatch,
    backend,
):
    monkeypatch.setattr(
        adapter.native,
        "current_platform",
        SimpleNamespace(
            device_type="cuda", is_device_capability_family=lambda _family: False
        ),
    )
    vllm_config = _vllm_config()
    vllm_config.kernel_config.moe_backend = backend

    with pytest.raises(RuntimeError, match="does not support Mega"):
        _make_model(monkeypatch, role="ffn", vllm_config=vllm_config)


def test_v4_model_rejects_lora_before_construction(monkeypatch):
    monkeypatch.setattr(
        adapter.native,
        "current_platform",
        SimpleNamespace(device_type="cuda"),
    )
    vllm_config = _vllm_config()
    vllm_config.lora_config = SimpleNamespace()

    with pytest.raises(RuntimeError, match="DeepSeek-V4 does not support LoRA"):
        _make_model(monkeypatch, role="attention", vllm_config=vllm_config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    ("connector", "compute_gate_on_attention", "tp_size", "message"),
    [
        ("CAMP2pAFDConnector", False, 1, "P2pNcclAFDConnector or"),
        ("P2pNcclAFDConnector", True, 1, "compute_gate_on_attention=true with"),
        (DEEPEP_M2N_CONNECTOR, False, 1, "compute_gate_on_attention=true with"),
        (DEEPEP_M2N_CONNECTOR, True, 2, "requires tensor_parallel_size=1"),
    ],
    ids=["other-connector", "p2p-attention-gate", "m2n-ffn-gate", "m2n-tp2"],
)
@pytest.mark.usefixtures("construction_env")
def test_v4_model_rejects_unsupported_connector_settings(
    monkeypatch, role, connector, compute_gate_on_attention, tp_size, message
):
    """Why: DeepEP M2N routes on Attention, so it needs the gate there, and
    with AFD's V4 sequence parallelism off every Attention TP rank would send
    all the tokens. P2P routes on the FFN."""
    vllm_config = _vllm_config()
    vllm_config.parallel_config.tensor_parallel_size = tp_size

    with pytest.raises(RuntimeError, match=message):
        _make_model(
            monkeypatch,
            role=role,
            vllm_config=vllm_config,
            connector=connector,
            compute_gate_on_attention=compute_gate_on_attention,
        )


def test_v4_ffn_model_has_no_head_mhc_parameters(
    monkeypatch,
    construction_env,
):
    model = _make_model(monkeypatch, role="ffn")
    parameter_names = {name for name, _ in model.named_parameters()}

    assert model.hc_head_fn is None
    assert model.hc_head_base is None
    assert model.hc_head_scale is None
    assert not {"hc_head_fn", "hc_head_base", "hc_head_scale"} & parameter_names
    assert (
        adapter.AFDDeepseekV4ForCausalLM.get_mtp_target_hidden_states(
            SimpleNamespace(model=model)
        )
        is None
    )


def test_v4_attention_model_owns_head_mhc_parameters(
    monkeypatch,
    construction_env,
):
    model = _make_model(monkeypatch, role="attention")
    parameter_names = {name for name, _ in model.named_parameters()}

    assert {"hc_head_fn", "hc_head_base", "hc_head_scale"} <= parameter_names
    assert (
        adapter.AFDDeepseekV4ForCausalLM.get_mtp_target_hidden_states(
            SimpleNamespace(model=model)
        )
        is None
    )


@pytest.mark.parametrize(
    "role,first_rank,layer_count",
    [
        ("attention", True, 1),
        ("attention", False, 1),
        ("attention", True, 0),
        ("ffn", True, 1),
    ],
    ids=["attention", "non-first-rank", "empty-model", "ffn"],
)
def test_v4_finalizes_only_attention_owned_mhc_broadcast(
    monkeypatch, construction_env, role, first_rank, layer_count
):
    model = _make_model(
        monkeypatch, role=role, vllm_config=_vllm_config(layer_count=layer_count)
    )
    monkeypatch.setattr(
        adapter.native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=first_rank),
    )
    if role == "attention" and layer_count:
        layer = model.layers[0]
        layer.hc_attn_fn.data.fill_(2)

    model.finalize_mhc_broadcast_weights()

    if role != "attention" or not layer_count:
        return
    if not first_rank:
        assert layer.hc_attn_fn_broadcast is None
        return
    expected = torch.full(
        (layer.hc_attn_fn.shape[0], layer.hidden_size), 2.0 * layer.hc_mult
    )
    torch.testing.assert_close(layer.hc_attn_fn_broadcast, expected)
    broadcast = layer.hc_attn_fn_broadcast
    layer.hc_attn_fn.data.fill_(3)
    model.finalize_mhc_broadcast_weights()
    assert layer.hc_attn_fn_broadcast is broadcast
    torch.testing.assert_close(broadcast, expected * 1.5)


@pytest.mark.parametrize(
    ("method", "expected_shape"),
    [("mtp", (8, 16)), ("dspark", None)],
)
def test_v4_attention_model_mtp_buffer_matches_draft_method(
    monkeypatch, construction_env, method, expected_shape
):
    vllm_config = _vllm_config()
    # vLLM reports both methods through use_eagle().
    vllm_config.speculative_config = SimpleNamespace(
        use_eagle=lambda: True,
        uses_draft_model=lambda: False,
        use_dspark=lambda: method == "dspark",
        uses_target_hidden_states=method == "mtp",
        uses_aux_hidden_states=method == "dspark",
    )
    model = _make_model(monkeypatch, role="attention", vllm_config=vllm_config)

    hidden_states = adapter.AFDDeepseekV4ForCausalLM.get_mtp_target_hidden_states(
        SimpleNamespace(model=model)
    )
    shape = None if hidden_states is None else tuple(hidden_states.shape)
    assert shape == expected_shape


def test_v4_ffn_layer_passes_hash_layer_contract_to_moe(
    monkeypatch,
    construction_env,
):
    moe_kwargs = []

    class _RecordingMoE(_FakeMoE):
        def __init__(self, *args, prefix: str = "", **kwargs) -> None:
            super().__init__(*args, prefix=prefix, **kwargs)
            moe_kwargs.append(kwargs)

    monkeypatch.setattr(adapter.native, "DeepseekV4MoE", _RecordingMoE)
    _make_layer(monkeypatch, role="ffn", layer_idx=0)

    assert moe_kwargs == [
        {
            "use_sequence_parallel": False,
            "num_hash_layers": 1,
        }
    ]
    # The count comes from the layer schedule, the same source the native
    # 0.34 decoder layer uses (nvidia/model.py:614).

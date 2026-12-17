# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 over DeepEP M2N: role-local construction, weights and scope."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from vllm.config import MultiModalConfig, set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config  # noqa: E402
from vllm.transformers_utils.configs.deepseek_v41 import (  # noqa: E402
    DeepseekV41Config,
)

from afd_plugin.config import DEEPEP_M2N_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn import remote  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v41 as adapter  # noqa: E402
from tests.unit.fakes.platform import use_cpu_moe_factory  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

# deepseek-ai/DeepSeek-V4.1-Flash's layer schedule and experts, at a toy width.
NUM_LAYERS = 40
NUM_EXPERTS = 384
TOP_K = 6
ROUTED_SCALING_FACTOR = 1.5
SWIGLU_LIMIT = 10.0
HIDDEN_SIZE = 16
MOE_INTERMEDIATE_SIZE = 8
VOCAB_SIZE = 64
# The checkpoint's quantization_config: MXFP8 linear layers, MXFP4 experts.
MXFP4_QUANTIZATION = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}
LAYER = "layers.3"

# One tensor of each name pattern of deepseek-ai/DeepSeek-V4.1-Flash's decoder
# layers and top-level tensors (revision 314113f8), and of the MTP drafter's
# experts and gate, by the role that loads it.
CHECKPOINT_PATTERNS: dict[str | None, tuple[str, ...]] = {
    "attention": (
        "embed.weight",
        "head.weight",
        "norm.weight",
        *(
            f"{LAYER}.{name}"
            for name in (
                "attn.attn_sink",
                "attn.compressor.norm.weight",
                "attn.compressor.wgate.weight",
                "attn.compressor.wkv.weight",
                "attn.indexer.k_norm.weight",
                "attn.indexer.weights_proj.weight",
                "attn.indexer.wk.weight",
                "attn.indexer.wq_b.scale",
                "attn.indexer.wq_b.weight",
                "attn.kv_norm.weight",
                "attn.q_norm.weight",
                "attn.wkv.scale",
                "attn.wkv.weight",
                "attn.wo_a.scale",
                "attn.wo_a.weight",
                "attn.wo_b.scale",
                "attn.wo_b.weight",
                "attn.wq_a.scale",
                "attn.wq_a.weight",
                "attn.wq_b.scale",
                "attn.wq_b.weight",
                "attn_norm.weight",
                "engram.embed.scale",
                "engram.embed.weight",
                "engram.k_weight",
                "engram.q_weight",
                "engram.wkv.scale",
                "engram.wkv.weight",
                "ffn.gate.bias",
                "ffn.gate.bias_vl",
                "ffn.gate.weight",
                "ffn.shared_experts.w1.scale",
                "ffn.shared_experts.w1.weight",
                "ffn.shared_experts.w2.scale",
                "ffn.shared_experts.w2.weight",
                "ffn.shared_experts.w3.scale",
                "ffn.shared_experts.w3.weight",
                "ffn_norm.weight",
                "hc_attn_base",
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_ffn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
            )
        ),
    ),
    "ffn": tuple(
        f"{LAYER}.ffn.experts.5.{name}"
        for name in (
            "w1.scale",
            "w1.weight",
            "w2.scale",
            "w2.weight",
            "w3.scale",
            "w3.weight",
        )
    ),
    # The MTP drafter, which vLLM's V4.1 model drops without speculative decoding.
    None: (
        "mtp.0.ffn.experts.0.w1.weight",
        "mtp.0.ffn.gate.weight",
        "mtp.0.ffn.shared_experts.w1.weight",
        "mtp.0.attn.wq_a.weight",
    ),
}


def _config(num_layers: int = NUM_LAYERS) -> DeepseekV41Config:
    return DeepseekV41Config(
        text_config={
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "hidden_act": "silu",
            "moe_intermediate_size": MOE_INTERMEDIATE_SIZE,
            "num_hidden_layers": num_layers,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "n_shared_experts": 1,
            "norm_topk_prob": True,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "routed_scaling_factor": ROUTED_SCALING_FACTOR,
            "swiglu_limit": SWIGLU_LIMIT,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rms_norm_eps": 1e-20,
            "sliding_window": 128,
            "kv_source_layer_ids": [2, 8, 14, 20],
            # Sizes vLLM's model buffer for the sparse attention's top-k indices.
            "index_topk": 4,
            # Off at this width: Engram tables and the candidate buffer are
            # vLLM's own Attention modules, which the adapter leaves alone.
            "engram_layer_ids": [],
            "candidate_source_layer_id": -1,
        },
        # A vision tower makes vLLM build the gate's bias_vl, as in the checkpoint.
        vision_config={"num_hidden_layers": 1},
    )


def _m2n_config(role: str, *, num_layers: int = NUM_LAYERS):
    config_text = _config(num_layers)
    multimodal_config = MultiModalConfig(
        language_model_only=True, limit_per_prompt={"image": 0}
    )
    config = attention_moe_vllm_config(
        connector=DEEPEP_M2N_CONNECTOR,
        compute_gate_on_attention=True,
        hf_config=config_text,
        hf_text_config=config_text,
        head_dtype=torch.float32,
        multimodal_config=multimodal_config,
        get_multimodal_config=lambda: multimodal_config,
    )
    config.additional_config["afd"]["role"] = role
    config.cache_config.swa_bounded_replay = False
    config.kernel_config.enable_jit_warmup = False
    return config


def _build(model_cls: type[nn.Module], config) -> nn.Module:
    with set_current_vllm_config(config):
        return model_cls(vllm_config=config)


class _Attention(nn.Module):
    """Stands in for vLLM's V4.1 sparse-MLA attention, which needs a GPU."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1))
        # What vLLM's decoder layer and model read off the attention module.
        self.wo_b = SimpleNamespace(reduce_results=True)
        self.swa_cache_layer = SimpleNamespace(bounded_replay=False)


@pytest.fixture
def cpu_m2n(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build vLLM's DeepSeek-V4.1 modules on CPU as one CUDA DeepEP M2N rank."""
    use_cpu_moe_factory(monkeypatch)
    single_rank = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        device_communicator=None,
    )
    for group in ("_TP", "_PP", "_DP", "_PCP", "_EP"):
        monkeypatch.setattr(parallel_state, group, single_rank)
    monkeypatch.setattr(remote, "current_platform", SimpleNamespace(device_type="cuda"))
    monkeypatch.setattr(
        adapter, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(adapter.native, "_select_dsv4_attn_cls", lambda _: _Attention)
    # vLLM's model keeps CUDA side streams, and its vision tower, which
    # --language-model-only stubs out, picks a GPU attention backend.
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: object())
    monkeypatch.setattr(adapter.native_vl, "DeepseekV4ViT", lambda _: nn.Module())
    monkeypatch.setattr(adapter.native_vl, "DeepseekV4Aligner", lambda _: nn.Module())


def test_attention_builds_vllm_v41_with_weightless_remote_experts(cpu_m2n):
    """Attention builds vLLM's DeepSeek-V4.1 model; only the routed experts
    are remote: they hold no parameters and register like native MoE layers.

    Why: the FFN role owns every routed expert, while attention, mHC, the gate
    (with its correction and vision biases) and the shared experts run on
    Attention exactly as in vLLM. vLLM's router scales the top-k weights, so
    scaling the combined output too would apply the routed scale twice.
    """
    config = _m2n_config("attention")

    model = _build(adapter.AFDDeepseekV41ForCausalLM, config)

    layer_prefix = "language_model.model.layers.0."
    names = [name for name, _ in model.named_parameters()]
    assert {
        name.removeprefix(layer_prefix)
        for name in names
        if name.startswith(layer_prefix)
    } == {
        "attn.weight",
        "attn_norm.weight",
        "ffn.gate.weight",
        "ffn.gate.e_score_correction_bias",
        "ffn.gate.bias_vl",
        "ffn.shared_experts.gate_up_proj.weight",
        "ffn.shared_experts.down_proj.weight",
        "ffn_norm.weight",
        "hc_attn_base",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_ffn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
    }
    assert not any(".experts." in name for name in names)
    experts = model.language_model.model.layers[0].ffn.experts
    assert experts.router.routed_scaling_factor == ROUTED_SCALING_FACTOR
    assert experts.routed_scaling_factor == 1.0
    assert config.compilation_config.static_all_moe_layers == [
        f"language_model.model.layers.{layer_idx}.ffn.experts"
        for layer_idx in range(NUM_LAYERS)
    ]
    assert model.get_experts_layer_indices() == tuple(range(NUM_LAYERS))
    assert adapter.v4_native.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_loads_every_checkpoint_tensor_but_the_experts(cpu_m2n):
    """Attention drops the routed-expert tensors and loads the rest with
    vLLM's loader, which also drops the MTP drafter and the stubbed vision
    tower.

    Why: the remote experts own no parameters, so an expert tensor that
    reached them would fail the load.
    """
    model = _build(adapter.AFDDeepseekV41ForCausalLM, _m2n_config("attention"))
    gate = torch.randn(NUM_EXPERTS, HIDDEN_SIZE)
    weights = [
        (f"{LAYER}.ffn.gate.weight", gate),
        (f"{LAYER}.ffn.gate.bias", torch.randn(NUM_EXPERTS)),
        (f"{LAYER}.ffn.gate.bias_vl", torch.randn(NUM_EXPERTS)),
        (
            f"{LAYER}.ffn.shared_experts.w1.weight",
            torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ),
        (
            f"{LAYER}.ffn.experts.5.w1.weight",
            torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ),
        (f"{LAYER}.ffn.experts.5.w1.scale", torch.randn(MOE_INTERMEDIATE_SIZE, 1)),
        (f"{LAYER}.attn_norm.weight", torch.randn(HIDDEN_SIZE)),
        ("mtp.0.ffn.experts.0.w1.weight", torch.randn(1)),
        ("vision.blocks.0.attn.wo.weight", torch.randn(1)),
        ("head.weight", torch.randn(VOCAB_SIZE, HIDDEN_SIZE)),
    ]

    loaded = model.load_weights(weights)

    prefix = "language_model.model.layers.3."
    assert loaded == {
        f"{prefix}ffn.gate.weight",
        f"{prefix}ffn.gate.e_score_correction_bias",
        f"{prefix}ffn.gate.bias_vl",
        f"{prefix}ffn.shared_experts.gate_up_proj.weight",
        f"{prefix}attn_norm.weight",
        "language_model.lm_head.weight",
    }
    assert torch.equal(model.language_model.model.layers[3].ffn.gate.weight, gate)


def test_real_checkpoint_tensors_split_between_the_roles(cpu_m2n):
    """Over the real checkpoint's name patterns, Attention keeps every text
    tensor but the routed experts, the FFN only the routed experts, and
    neither the MTP drafter.

    Why: a tensor both roles load wastes memory, and one neither loads leaves
    a parameter unset.
    """
    model = _build(adapter.AFDDeepseekV41ForCausalLM, _m2n_config("attention"))
    ffn = adapter.AFDDeepseekV41RoutedExperts.experts_spec.is_routed_expert_weight
    roles = {(True, False): "attention", (False, True): "ffn", (False, False): None}

    def attention(name: str) -> bool:
        mapped = model.hf_to_vllm_mapper.map_name(name)
        return mapped is not None and not adapter._is_expert_weight(name)

    owners = {
        name: roles.get((attention(name), ffn(name)), "both")
        for names in CHECKPOINT_PATTERNS.values()
        for name in names
    }

    assert owners == {
        name: owner for owner, names in CHECKPOINT_PATTERNS.items() for name in names
    }


def test_attention_restores_vllm_experts_factory_when_construction_fails(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: models built later in the process need vLLM's experts."""

    def failing_attention(*args, **kwargs):
        raise RuntimeError("attention construction failed")

    monkeypatch.setattr(
        adapter.native, "_select_dsv4_attn_cls", lambda _: failing_attention
    )

    with pytest.raises(RuntimeError, match="attention construction failed"):
        _build(adapter.AFDDeepseekV41ForCausalLM, _m2n_config("attention"))

    assert adapter.v4_native.FusedMoEFactory is fused_moe.FusedMoEFactory


def test_attention_refuses_a_replaced_experts_factory(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Why: a nested swap, or someone else's, would stack with this one."""
    monkeypatch.setattr(adapter.v4_native, "FusedMoEFactory", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="already replaced"):
        _build(adapter.AFDDeepseekV41ForCausalLM, _m2n_config("attention"))


def test_models_built_on_other_threads_keep_vllm_experts(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """While one thread builds the Attention model, another thread calling
    the experts factory gets vLLM's experts.

    Why: the swap rebinds a vLLM module attribute that every thread sees.
    """

    def vllm_factory(**kwargs):
        return "vllm experts"

    monkeypatch.setattr(fused_moe, "FusedMoEFactory", vllm_factory)
    monkeypatch.setattr(adapter.v4_native, "FusedMoEFactory", vllm_factory)
    in_swap, release = threading.Event(), threading.Event()

    def paused_build_expert(vllm_config, **kwargs):
        if not in_swap.is_set():
            in_swap.set()
            assert release.wait(timeout=30)
        return nn.Identity()

    monkeypatch.setattr(adapter, "build_expert", paused_build_expert)
    config = _m2n_config("attention")
    built: list[nn.Module | BaseException] = []

    def build() -> None:
        try:
            built.append(_build(adapter.AFDDeepseekV41ForCausalLM, config))
        except BaseException as error:
            built.append(error)

    # Daemon: a thread stuck on a broken lock must not hang the test session.
    builder = threading.Thread(target=build, daemon=True)
    builder.start()
    try:
        assert in_swap.wait(timeout=30)
        assert adapter.v4_native.FusedMoEFactory(num_experts=1) == "vllm experts"
    finally:
        release.set()
        builder.join(timeout=30)

    [model] = built
    assert isinstance(model, nn.Module), model
    assert adapter.v4_native.FusedMoEFactory is vllm_factory


def test_ffn_shell_builds_and_loads_only_the_experts(cpu_m2n):
    """The FFN role builds only vLLM's experts of every layer, at their native
    paths, with the model's clamped SiLU, and loads the per-expert checkpoint
    tensors into them.

    Why: Attention owns everything else, including about 185 GiB of Engram
    tables; the FFN runs the routes it receives with vLLM's experts kernel.
    """
    shell = _build(adapter.AFDDeepseekV41RoutedExperts, _m2n_config("ffn"))
    w1 = torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    w3 = torch.randn(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE)
    w2 = torch.randn(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE)

    loaded = shell.load_weights(
        [
            (f"{LAYER}.ffn.experts.5.w1.weight", w1),
            (f"{LAYER}.ffn.experts.5.w3.weight", w3),
            (f"{LAYER}.ffn.experts.5.w2.weight", w2),
            (f"{LAYER}.ffn.gate.weight", torch.randn(1)),
            (f"{LAYER}.ffn.shared_experts.w1.weight", torch.randn(1)),
            ("layers.1.engram.embed.weight", torch.randn(1)),
            ("mtp.0.ffn.experts.0.w1.weight", torch.randn(1)),
            ("embed.weight", torch.randn(1)),
        ]
    )

    expert_paths = (
        "ffn.experts.routed_experts.w13_weight",
        "ffn.experts.routed_experts.w2_weight",
    )
    assert {name for name, _ in shell.named_parameters()} == {
        f"model.layers.{layer_idx}.{path}"
        for layer_idx in range(NUM_LAYERS)
        for path in expert_paths
    }
    assert loaded == {f"model.layers.3.{path}" for path in expert_paths}
    experts = shell.get_routed_experts(3)
    assert torch.equal(experts.w13_weight[5, :MOE_INTERMEDIATE_SIZE], w1)
    assert torch.equal(experts.w13_weight[5, MOE_INTERMEDIATE_SIZE:], w3)
    assert torch.equal(experts.w2_weight[5], w2)
    assert experts.activation == MoEActivation.SILU
    assert experts.moe_config.swiglu_limit == SWIGLU_LIMIT
    assert shell.get_experts_layer_indices() == tuple(range(NUM_LAYERS))


def test_ffn_shell_keeps_the_mxfp4_scale_bytes(cpu_m2n):
    """The FFN loads the checkpoint's E8M0 expert scales as their raw bytes.

    Why: vLLM's MXFP4 expert parameter holds the exponent bytes, and a numeric
    copy of the float8_e8m0fnu values would store other bytes. vLLM's own V4.1
    loader converts them itself; the experts-only shell relies on vLLM's MXFP4
    weight loader.
    """
    config = _m2n_config("ffn", num_layers=2)
    config.quant_config = DeepseekV4FP8Config.from_config(MXFP4_QUANTIZATION)
    shell = _build(adapter.AFDDeepseekV41RoutedExperts, config)
    scales = shell.get_routed_experts(1).w13_weight_scale
    # w1 fills the first half of the fused w13 rows.
    rows = scales.shape[1] // 2
    exponents = torch.randint(100, 140, (rows, scales.shape[2]), dtype=torch.uint8)

    shell.load_weights(
        [("layers.1.ffn.experts.5.w1.scale", exponents.view(torch.float8_e8m0fnu))]
    )

    assert torch.equal(scales[5, :rows], exponents)


def _speculative(
    method: str = "dspark",
    architecture: str = adapter.DSPARK_DRAFT_ARCHITECTURE,
    adaptive: bool = False,
) -> SimpleNamespace:
    """A vLLM speculative config as V4.1's checkpoint resolves it."""
    return SimpleNamespace(
        use_dspark=lambda: method == "dspark",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture])
        ),
        enable_adaptive_verification=adaptive,
    )


def _supported_scope(*, is_attention: bool = True) -> SimpleNamespace:
    """A platform, AFD config and vLLM config that the V4.1 check accepts."""
    return SimpleNamespace(
        platform=SimpleNamespace(is_cuda=lambda: True),
        afd=SimpleNamespace(
            connector=DEEPEP_M2N_CONNECTOR, is_attention_server=is_attention
        ),
        vllm=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="auto"),
            parallel_config=SimpleNamespace(enable_dbo=False, use_ubatching=False),
            speculative_config=None,
            lora_config=None,
            cache_config=SimpleNamespace(swa_bounded_replay=False),
            additional_config={},
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(language_model_only=True)
            ),
        ),
    )


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("platform.is_cuda", lambda: False, "requires CUDA"),
        ("afd.connector", "P2pNcclAFDConnector", "requires DeepEPM2NAFDConnector"),
        ("vllm.kernel_config.moe_backend", "deep_gemm_mega_moe", "MegaMoE"),
        ("vllm.parallel_config.enable_dbo", True, "DBO"),
        ("vllm.parallel_config.use_ubatching", True, "microbatching"),
        ("vllm.speculative_config", _speculative(method="mtp"), "only DSpark"),
        (
            "vllm.speculative_config",
            _speculative(architecture="DSparkDraftModel"),
            "own drafter",
        ),
        (
            "vllm.speculative_config",
            _speculative(adaptive=True),
            "adaptive verification",
        ),
        ("vllm.lora_config", SimpleNamespace(), "LoRA"),
        ("vllm.cache_config.swa_bounded_replay", True, "--no-swa-bounded-replay"),
        (
            "vllm.additional_config",
            {"decode_backend": "latency_specialized"},
            "decode_backend=auto",
        ),
        (
            "vllm.model_config.multimodal_config.language_model_only",
            False,
            "--language-model-only",
        ),
    ],
    ids=[
        "not-cuda",
        "p2p",
        "megamoe",
        "dbo",
        "ubatching",
        "other-speculator",
        "other-drafter",
        "adaptive-verification",
        "lora",
        "bounded-replay",
        "specialized-decode",
        "image-input",
    ],
)
def test_unsupported_modes_fail_closed(
    monkeypatch: pytest.MonkeyPatch, setting, value, message
):
    """Why: these modes are outside the validated CUDA DeepEP M2N scope.
    MegaMoE and the specialized decode run vLLM's experts past the remote
    ones, and bounded replay sends fewer tokens to the later layers. Of the
    speculators, only V4.1's own DSpark drafter runs on Attention alone, and
    adaptive verification profiles the target without the FFN's control data."""
    scope = _supported_scope()
    *parents, field = setting.split(".")
    target = scope
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, field, value)
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    with pytest.raises(RuntimeError, match=message):
        adapter._validate_supported_config(scope.vllm, scope.afd)


def test_ffn_role_ignores_attention_only_settings(monkeypatch: pytest.MonkeyPatch):
    """Why: the FFN service builds vLLM's config with bounded replay on and
    no attention, so only Attention's settings can reject it."""
    scope = _supported_scope(is_attention=False)
    scope.vllm.cache_config.swa_bounded_replay = True
    scope.vllm.model_config.multimodal_config = None
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    adapter._validate_supported_config(scope.vllm, scope.afd)


@pytest.mark.parametrize("is_attention", [True, False], ids=["attention", "ffn"])
def test_only_attention_runs_the_dspark_drafter(
    monkeypatch: pytest.MonkeyPatch, is_attention
):
    """Attention accepts V4.1's own DSpark drafter; the FFN role refuses any
    speculative config.

    Why: the drafter runs whole on Attention and never reaches the FFN, which
    holds only the target's experts.
    """
    scope = _supported_scope(is_attention=is_attention)
    scope.vllm.speculative_config = _speculative()
    monkeypatch.setattr(adapter, "current_platform", scope.platform)

    if is_attention:
        adapter._validate_supported_config(scope.vllm, scope.afd)
    else:
        with pytest.raises(RuntimeError, match="Attention role only"):
            adapter._validate_supported_config(scope.vllm, scope.afd)


def test_drafter_experts_stay_whole_on_each_attention_rank(
    cpu_m2n, monkeypatch: pytest.MonkeyPatch
):
    """Inside the drafter scope, vLLM's experts layer holds all 128 drafter
    experts on a rank whose DP group has two ranks with expert parallelism on,
    and vLLM's factory is back afterwards.

    Why: AFD Attention runs with expert parallelism over its DP ranks; the
    drafter's experts sharded there would exchange tokens between the
    Attention ranks at every draft step.
    """
    monkeypatch.setattr(
        parallel_state,
        "_DP",
        SimpleNamespace(
            world_size=2,
            rank_in_group=1,
            is_first_rank=False,
            is_last_rank=True,
            device_communicator=None,
        ),
    )
    config = _m2n_config("attention")
    config.parallel_config.enable_expert_parallel = True

    with set_current_vllm_config(config), adapter.use_local_drafter_experts():
        experts = adapter.v4_native.FusedMoEFactory(
            num_experts=128,
            top_k=3,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=MOE_INTERMEDIATE_SIZE,
            prefix="mtp.0.ffn.experts",
            ckpt_names=("w1", "w2", "w3"),
        )

    parallel = experts.moe_config.moe_parallel_config
    assert experts.routed_experts.local_num_experts == 128
    assert experts.routed_experts.w13_weight.shape[0] == 128
    assert (parallel.use_ep, parallel.dp_size) == (False, 1)
    assert adapter.v4_native.FusedMoEFactory is fused_moe.FusedMoEFactory

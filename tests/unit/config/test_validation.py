# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.validation import (
    ATTENTION_WORKER_FQCN,
    FFN_WORKER_FQCN,
    M2N_FFN_SERVICE_ONLY_MODEL_ARCHITECTURES,
    NPU_ATTENTION_WORKER_FQCN,
    NPU_FFN_WORKER_FQCN,
    assert_compatible_afd_stack,
    cam_receive_capacity,
    validate_gpu_model_runner_v2_config,
    validate_npu_model_runner_v2_config,
)
from tests.unit.fakes.vllm_config import (
    mrv2_vllm_config,
    npu_async_cam_target_graph_config,
    npu_dspark_config,
)

MODEL_UTILS_MODULE = "afd_plugin.model_executor.models.model_utils"


def _vllm_like_config(*, afd, worker_cls):
    return SimpleNamespace(
        additional_config={} if afd is None else {"afd": afd},
        parallel_config=SimpleNamespace(worker_cls=worker_cls),
    )


@pytest.mark.parametrize(
    "afd, worker_cls, worker_override",
    [
        pytest.param(
            {"role": "attention"},
            ATTENTION_WORKER_FQCN,
            None,
            id="attention-matching-worker",
        ),
        pytest.param({"role": "ffn"}, FFN_WORKER_FQCN, None, id="ffn-matching-worker"),
        pytest.param(
            {"role": "attention", "connector": "CAMP2pAFDConnector"},
            NPU_ATTENTION_WORKER_FQCN,
            NPU_ATTENTION_WORKER_FQCN,
            id="npu-worker-override",
        ),
        pytest.param(
            {"role": "attention", "connector": "CAMAsyncAFDConnector"},
            NPU_ATTENTION_WORKER_FQCN,
            None,
            id="async-connector-npu-attention-worker",
        ),
        pytest.param(
            {"role": "ffn", "connector": "CAMAsyncAFDConnector"},
            NPU_FFN_WORKER_FQCN,
            None,
            id="async-connector-npu-ffn-worker",
        ),
    ],
)
def test_stack_validation_accepts(afd, worker_cls, worker_override):
    config = assert_compatible_afd_stack(
        _vllm_like_config(afd=afd, worker_cls=worker_cls),
        caller="test",
        expected_role=afd["role"],
        expected_worker_qualname_override=worker_override,
    )

    assert config.role == afd["role"]
    if "connector" in afd:
        assert config.connector == afd["connector"]


@pytest.mark.parametrize(
    "afd, worker_cls, expected_fragments",
    [
        pytest.param(
            None,
            ATTENTION_WORKER_FQCN,
            ("requires additional_config",),
            id="missing-afd-config",
        ),
        pytest.param(
            {"role": "ffn"},
            ATTENTION_WORKER_FQCN,
            ("invalid worker class", "remove --worker-cls"),
            id="wrong-worker",
        ),
        pytest.param(
            {"role": "attention"},
            "auto",
            ("remained 'auto'", "ensure the AFD general plugin is loaded"),
            id="auto-worker",
        ),
        pytest.param(
            {"role": "attention", "connector": "CAMAsyncAFDConnector"},
            ATTENTION_WORKER_FQCN,
            ("requires Ascend NPU worker",),
            id="async-connector-gpu-worker",
        ),
    ],
)
def test_stack_validation_rejects(afd, worker_cls, expected_fragments):
    with pytest.raises(ValueError) as exc_info:
        assert_compatible_afd_stack(
            _vllm_like_config(afd=afd, worker_cls=worker_cls),
            caller="test",
            expected_role=None if afd is None else afd["role"],
        )

    for fragment in expected_fragments:
        assert fragment in str(exc_info.value)


@pytest.fixture
def mrv2_config(monkeypatch):
    # Model registration is tested with the real vLLM runtime elsewhere.
    # Isolate that import so deployment policy tests remain CPU/dependency-safe.
    model_utils = ModuleType(MODEL_UTILS_MODULE)
    monkeypatch.setattr(
        model_utils, "has_afd_model_registration", lambda config: True, raising=False
    )
    monkeypatch.setitem(sys.modules, model_utils.__name__, model_utils)

    config = mrv2_vllm_config(
        architecture="Qwen3MoeForCausalLM",
        num_attention_ranks=2,
        num_ffn_ranks=2,
        data_parallel_size=2,
        cudagraph_mode="FULL_DECODE_ONLY",
    )
    config.parallel_config.enable_dbo = True
    config.parallel_config.use_ubatching = True
    config.parallel_config.num_ubatches = 2
    return config


# backend -> (validator, device_type, AFD config defaults for that backend)
MRV2_BACKENDS = {
    "gpu": (validate_gpu_model_runner_v2_config, "cuda", {}),
    "npu": (
        validate_npu_model_runner_v2_config,
        "npu",
        {"connector": "CAMP2pAFDConnector"},
    ),
}


def test_gpu_validator_accepts_target_config_without_removed_enable_sp(mrv2_config):
    del mrv2_config.compilation_config.pass_config

    validate_gpu_model_runner_v2_config(
        mrv2_config, expected_role="attention", device_type="cuda"
    )


@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_async_cam_target_graph_accepts_independent_attention_dps(
    monkeypatch, mrv2_config, dp_size, tp_size
):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0")
    config = npu_async_cam_target_graph_config(
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        num_attention_ranks=dp_size * tp_size,
    )
    validate_npu_model_runner_v2_config(
        config, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize("draft_eager", [True, False])
def test_async_cam_target_graph_accepts_dspark_tp4(
    monkeypatch, mrv2_config, draft_eager
):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0")
    config = npu_async_cam_target_graph_config(
        tensor_parallel_size=4, num_attention_ranks=4
    )
    config.speculative_config = npu_dspark_config(
        tp_size=4, draft_eager=draft_eager
    ).speculative_config
    validate_npu_model_runner_v2_config(
        config, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize(
    "path,value,error",
    [
        ("model_config.hf_text_config.model_type", "deepseek_v2", "DeepSeek-V4"),
        ("parallel_config.enable_dbo", True, "DBO/ubatching"),
        ("parallel_config.use_ubatching", True, "DBO/ubatching"),
        ("parallel_config.pipeline_parallel_size", 2, "PP or CP"),
        ("parallel_config.prefill_context_parallel_size", 2, "PP or CP"),
        ("parallel_config.decode_context_parallel_size", 2, "PP or CP"),
        ("compilation_config.cudagraph_mode.name", "NONE", "supports ACL graph modes"),
        (
            "compilation_config.cudagraph_mode.name",
            "PIECEWISE",
            "supports ACL graph modes",
        ),
    ],
)
def test_async_cam_target_graph_rejects_unsupported_configuration(
    monkeypatch, mrv2_config, path, value, error
):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0")
    config = npu_async_cam_target_graph_config()
    *parents, name = path.split(".")
    target = config
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, name, value)
    with pytest.raises(RuntimeError, match=error):
        validate_npu_model_runner_v2_config(
            config, expected_role="attention", device_type="npu"
        )


@pytest.mark.parametrize(
    "path,value",
    [
        ("kv_transfer_config", object()),
        ("parallel_config.use_sequence_parallel_moe", True),
        ("speculative_config", SimpleNamespace(method="ngram")),
        ("compilation_config.cudagraph_mode.name", "FULL"),
        ("compilation_config.mode", 3),
    ],
)
def test_async_cam_target_graph_preserves_native_options(
    monkeypatch, mrv2_config, path, value
):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "1")
    config = npu_async_cam_target_graph_config()
    *parents, name = path.split(".")
    target = config
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, name, value)
    validate_npu_model_runner_v2_config(
        config, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize(
    "role,tp,error",
    [
        ("attention", 1, None),
        ("attention", 2, None),
        ("ffn", 1, None),
        ("ffn", 2, "requires FFN tensor_parallel_size=1"),
    ],
)
def test_routed_transport_preserves_runner_and_gate_policy(
    mrv2_config, role, tp, error
):
    mrv2_config.additional_config["afd"].update(
        role=role, connector="DeepEPM2NAFDConnector", compute_gate_on_attention=True
    )
    mrv2_config.parallel_config.tensor_parallel_size = tp
    mrv2_config.additional_config["afd"][
        "num_attention_ranks" if role == "attention" else "num_ffn_ranks"
    ] = 2 * tp
    if error:
        with pytest.raises(RuntimeError, match=error):
            validate_gpu_model_runner_v2_config(
                mrv2_config, expected_role=role, device_type="cuda"
            )
        return
    validate_gpu_model_runner_v2_config(
        mrv2_config, expected_role=role, device_type="cuda"
    )
    mrv2_config.additional_config["afd"]["compute_gate_on_attention"] = False
    with pytest.raises(RuntimeError, match="requires compute_gate_on_attention=true"):
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda"
        )


@pytest.mark.parametrize(
    "architecture, model",
    [
        ("DeepseekV4ForCausalLM", "DeepSeek-V4"),
        ("AFDDeepseekV4ForCausalLM", "DeepSeek-V4"),
        ("DeepseekV41ForCausalLM", "DeepSeek-V4.1"),
        ("AFDDeepseekV41ForCausalLM", "DeepSeek-V4.1"),
        ("Gemma4ForCausalLM", "Gemma 4"),
        ("AFDGemma4ForCausalLM", "Gemma 4"),
        ("GlmMoeDsaForCausalLM", "GLM-5.x"),
        ("AFDGlmMoeDsaForCausalLM", "GLM-5.x"),
    ],
)
def test_routed_transport_requires_attention_tp1(mrv2_config, architecture, model):
    mrv2_config.additional_config["afd"].update(
        connector="DeepEPM2NAFDConnector",
        compute_gate_on_attention=True,
        num_attention_ranks=2,
    )
    mrv2_config.parallel_config.data_parallel_size = 1
    mrv2_config.parallel_config.tensor_parallel_size = 2
    # DP1/TP2 with matching rank counts passes every other check (Qwen3 MoE).
    validate_gpu_model_runner_v2_config(
        mrv2_config, expected_role="attention", device_type="cuda"
    )
    mrv2_config.model_config.hf_config.architectures = [architecture]
    with pytest.raises(
        RuntimeError,
        match=f"AFD {model} with DeepEPM2NAFDConnector requires tensor_parallel_size=1",
    ):
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role="attention", device_type="cuda"
        )


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    "architecture, accepted",
    [
        pytest.param("Qwen3MoeForCausalLM", True, id="qwen3-moe"),
        # Runners validate the wrapped model's AFD-prefixed architecture.
        pytest.param("AFDQwen3MoeForCausalLM", True, id="afd-qwen3-moe"),
        pytest.param("Qwen3MoeRoutedExperts", True, id="qwen3-moe-routed"),
        pytest.param("AFDQwen3MoeRoutedExperts", True, id="afd-qwen3-moe-routed"),
        pytest.param("DeepseekV2ForCausalLM", True, id="deepseek-v2"),
        pytest.param("AFDDeepseekV2ForCausalLM", True, id="afd-deepseek-v2"),
        pytest.param("GlmMoeDsaForCausalLM", True, id="glm-moe-dsa"),
        pytest.param("AFDGlmMoeDsaForCausalLM", True, id="afd-glm-moe-dsa"),
        # The FFN-only model the routed-experts architecture map selects.
        pytest.param("AFDGlmMoeDsaRoutedExperts", True, id="afd-glm-routed-experts"),
        pytest.param("DeepseekV2RoutedExperts", True, id="deepseek-v2-routed"),
        pytest.param("AFDDeepseekV2RoutedExperts", True, id="afd-deepseek-v2-routed"),
        pytest.param("DeepseekV3ForCausalLM", False, id="deepseek-v3"),
        pytest.param("AFDDeepseekV3ForCausalLM", False, id="afd-deepseek-v3"),
        pytest.param("Gemma4ForCausalLM", True, id="gemma4"),
        pytest.param("AFDGemma4ForCausalLM", True, id="afd-gemma4"),
        pytest.param("Gemma4RoutedExperts", True, id="gemma4-routed"),
        pytest.param("AFDGemma4RoutedExperts", True, id="afd-gemma4-routed"),
        # The checkpoint's multimodal class; AFD serves the text-only one.
        pytest.param("Gemma4ForConditionalGeneration", False, id="gemma4-multimodal"),
        pytest.param("Mistral5ForCausalLM", True, id="mistral5"),
        pytest.param("AFDMistral5ForCausalLM", True, id="afd-mistral5"),
        pytest.param("Mistral5ForConditionalGeneration", True, id="mistral5-mm"),
        pytest.param("AFDMistral5ForConditionalGeneration", True, id="afd-mistral5-mm"),
        pytest.param("Mistral5RoutedExperts", True, id="mistral5-routed"),
        pytest.param("AFDMistral5RoutedExperts", True, id="afd-mistral5-routed"),
        pytest.param("Qwen3_5MoeForConditionalGeneration", True, id="qwen3-5-moe"),
        pytest.param(
            "AFDQwen3_5MoeForConditionalGeneration", True, id="afd-qwen3-5-moe"
        ),
        pytest.param("Qwen3_5MoeRoutedExperts", True, id="qwen3-5-moe-routed"),
        pytest.param("AFDQwen3_5MoeRoutedExperts", True, id="afd-qwen3-5-moe-routed"),
        pytest.param("DeepseekV4ForCausalLM", True, id="deepseek-v4"),
        pytest.param("AFDDeepseekV4ForCausalLM", True, id="afd-deepseek-v4"),
        pytest.param("DeepseekV41ForCausalLM", True, id="deepseek-v41"),
        pytest.param("AFDDeepseekV41ForCausalLM", True, id="afd-deepseek-v41"),
        pytest.param("DeepseekV41RoutedExperts", True, id="deepseek-v41-routed"),
        pytest.param("AFDDeepseekV41RoutedExperts", True, id="afd-deepseek-v41-routed"),
    ],
)
def test_routed_transport_requires_model_that_routes_on_attention(
    monkeypatch, mrv2_config, role, architecture, accepted
):
    mrv2_config.additional_config["afd"].update(
        role=role, connector="DeepEPM2NAFDConnector", compute_gate_on_attention=True
    )
    mrv2_config.model_config.hf_config.architectures = [architecture]
    ffn_service = (
        role == "ffn"
        and architecture.removeprefix("AFD") in M2N_FFN_SERVICE_ONLY_MODEL_ARCHITECTURES
    )

    if accepted:
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda", ffn_service=ffn_service
        )
        return
    # Workers validate before the connector joins the AFD world; rejecting a
    # model must not need the model runtime.
    monkeypatch.setitem(sys.modules, MODEL_UTILS_MODULE, None)
    with pytest.raises(RuntimeError, match="DeepEPM2NAFDConnector supports only"):
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda"
        )


_FFN_SERVICE_ONLY_ARCHITECTURES = {
    "attention": (
        "GlmMoeDsaForCausalLM",
        "AFDGlmMoeDsaForCausalLM",
        "DeepseekV41ForCausalLM",
        "AFDDeepseekV41ForCausalLM",
        "Mistral5ForCausalLM",
        "AFDMistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "AFDMistral5ForConditionalGeneration",
    ),
    # AFDFFNWorker validates the checkpoint's architecture, the FFN service
    # the FFN-only alias it has already selected.
    "ffn": (
        "GlmMoeDsaForCausalLM",
        "AFDGlmMoeDsaForCausalLM",
        "AFDGlmMoeDsaRoutedExperts",
        "DeepseekV41ForCausalLM",
        "AFDDeepseekV41ForCausalLM",
        "AFDDeepseekV41RoutedExperts",
        "Mistral5ForCausalLM",
        "AFDMistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "AFDMistral5ForConditionalGeneration",
        "AFDMistral5RoutedExperts",
    ),
}


@pytest.mark.parametrize(
    "role, architecture",
    [
        pytest.param(role, architecture, id=f"{role}-{architecture}")
        for role, architectures in _FFN_SERVICE_ONLY_ARCHITECTURES.items()
        for architecture in architectures
    ],
)
# torchrun runs both FFN hosts under external_launcher, so the executor must
# not decide which host it is.
@pytest.mark.parametrize("executor", ["mp", "external_launcher"])
@pytest.mark.parametrize(
    "connector, ffn_service, error",
    [
        pytest.param(
            "P2pNcclAFDConnector",
            True,
            "AFD (GLM-5.x|DeepSeek-V4.1|Mistral 5) on CUDA supports only",
            id="p2p",
        ),
        pytest.param(
            "DeepEPM2NAFDConnector",
            False,
            "AFD (GLM-5.x|DeepSeek-V4.1|Mistral 5) runs the FFN on the standalone "
            "FFN service",
            id="m2n-ffn-worker",
        ),
        pytest.param("DeepEPM2NAFDConnector", True, None, id="m2n-ffn-service"),
    ],
)
def test_preflight_admits_only_m2n_with_the_ffn_service(
    monkeypatch,
    mrv2_config,
    role,
    architecture,
    executor,
    connector,
    ffn_service,
    error,
):
    mrv2_config.additional_config["afd"].update(
        role=role, connector=connector, compute_gate_on_attention=True
    )
    mrv2_config.model_config.hf_config.architectures = [architecture]
    mrv2_config.parallel_config.distributed_executor_backend = executor
    # Only the FFN role has two hosts; Attention never passes ffn_service.
    caller = {"ffn_service": ffn_service} if role == "ffn" else {}
    if error is None or (role == "attention" and connector != "P2pNcclAFDConnector"):
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda", **caller
        )
        return
    # Rejected before distributed init, without the model runtime.
    monkeypatch.setitem(sys.modules, MODEL_UTILS_MODULE, None)
    with pytest.raises(RuntimeError, match=error):
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda", **caller
        )


@pytest.mark.parametrize(
    "role,connector,architecture,accepted",
    [
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "Mistral5ForCausalLM",
            True,
            id="mistral5-attention-dp-tp",
        ),
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "AFDMistral5ForCausalLM",
            True,
            id="afd-mistral5-attention-dp-tp",
        ),
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "Mistral5ForConditionalGeneration",
            True,
            id="mistral5-mm-attention-dp-tp",
        ),
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "AFDMistral5ForConditionalGeneration",
            True,
            id="afd-mistral5-mm-attention-dp-tp",
        ),
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "Qwen3MoeForCausalLM",
            False,
            id="qwen3-moe-rejects-sp-moe",
        ),
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "DeepseekV2ForCausalLM",
            False,
            id="deepseek-v2-rejects-sp-moe",
        ),
        pytest.param(
            "attention",
            "DeepEPM2NAFDConnector",
            "Qwen3_5MoeForConditionalGeneration",
            False,
            id="qwen3-5-rejects-sp-moe",
        ),
        pytest.param(
            "ffn",
            "DeepEPM2NAFDConnector",
            "Mistral5RoutedExperts",
            False,
            id="ffn-rejects-sp-moe",
        ),
    ],
)
def test_routed_transport_allows_dp_tp_sp_moe_only_for_supported_attention_models(
    mrv2_config, role, connector, architecture, accepted
):
    mrv2_config.additional_config["afd"].update(
        role=role,
        connector=connector,
        compute_gate_on_attention=True,
        num_attention_ranks=4,
        num_ffn_ranks=2,
    )
    mrv2_config.model_config.hf_config.architectures = [architecture]
    mrv2_config.parallel_config.data_parallel_size = 2
    mrv2_config.parallel_config.tensor_parallel_size = 2 if role == "attention" else 1
    mrv2_config.parallel_config.use_sequence_parallel_moe = True
    mrv2_config.parallel_config.enable_dbo = False
    mrv2_config.parallel_config.use_ubatching = False

    if accepted:
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda"
        )
        return
    with pytest.raises(RuntimeError, match="static expert parallelism"):
        validate_gpu_model_runner_v2_config(
            mrv2_config,
            expected_role=role,
            device_type="cuda",
            ffn_service=role == "ffn",
        )


def _symmetric_ranks(dp_size, tp_size):
    return {
        "parallel_config.data_parallel_size": dp_size,
        "parallel_config.tensor_parallel_size": tp_size,
        "afd.num_attention_ranks": dp_size * tp_size,
        "afd.num_ffn_ranks": dp_size * tp_size,
    }


GRAPH = {"model_config.enforce_eager": False}
PIPELINE_PARALLEL = {"parallel_config.pipeline_parallel_size": 2}


def _run_mrv2_validator(config, backend, role, overrides):
    validator, device_type, afd_defaults = MRV2_BACKENDS[backend]
    afd = config.additional_config["afd"]
    afd.update(afd_defaults, role=role)
    for path, value in overrides.items():
        if path.startswith("afd."):
            afd[path.removeprefix("afd.")] = value
            continue
        *parents, attr = path.split(".")
        target = config
        for parent in parents:
            target = getattr(target, parent)
        setattr(target, attr, value)
    validator(config, expected_role=role, device_type=device_type)


@pytest.mark.parametrize(
    "backend, role, overrides",
    [
        pytest.param("gpu", "attention", {}, id="gpu-attention-eager"),
        pytest.param("gpu", "ffn", {}, id="gpu-ffn-eager"),
        pytest.param("gpu", "attention", GRAPH, id="gpu-attention-full-decode-graph"),
        pytest.param("gpu", "ffn", GRAPH, id="gpu-ffn-full-decode-graph"),
        pytest.param(
            "gpu", "attention", _symmetric_ranks(1, 1), id="gpu-attention-dp1-tp1"
        ),
        pytest.param("gpu", "ffn", _symmetric_ranks(1, 2), id="gpu-ffn-dp1-tp2"),
        pytest.param(
            "gpu",
            "attention",
            {**_symmetric_ranks(2, 2), **GRAPH},
            id="gpu-attention-dp2-tp2-graph",
        ),
        pytest.param(
            "gpu",
            "attention",
            {"afd.compute_gate_on_attention": True},
            id="gpu-compute-gate-on-attention",
        ),
        pytest.param(
            "gpu",
            "attention",
            {"afd.num_ffn_ranks": 1},
            id="gpu-asymmetric-attention-dp2",
        ),
        pytest.param(
            "gpu",
            "ffn",
            {"afd.num_ffn_ranks": 1, "parallel_config.data_parallel_size": 1},
            id="gpu-asymmetric-ffn-dp1",
        ),
        pytest.param("npu", "attention", {}, id="npu-sync-dbo-attention-eager"),
        pytest.param("npu", "ffn", {}, id="npu-sync-dbo-ffn-eager"),
        pytest.param("npu", "attention", GRAPH, id="npu-sync-dbo-attention-full-graph"),
        pytest.param("npu", "ffn", GRAPH, id="npu-sync-dbo-ffn-full-graph"),
    ],
)
def test_mrv2_validator_accepts_supported_deployment(
    mrv2_config, backend, role, overrides
):
    _run_mrv2_validator(mrv2_config, backend, role, overrides)


@pytest.mark.parametrize(
    "backend, role, overrides, expected_error",
    [
        pytest.param(
            "gpu",
            "attention",
            {"parallel_config.num_ubatches": 1},
            "exactly two microbatches",
            id="gpu-one-ubatch",
        ),
        pytest.param(
            "gpu",
            "attention",
            {"parallel_config.num_ubatches": 3},
            "exactly two microbatches",
            id="gpu-three-ubatches",
        ),
        pytest.param(
            "npu",
            "attention",
            PIPELINE_PARALLEL,
            "does not support PP or CP",
            id="npu-pipeline-parallel-attention",
        ),
        pytest.param(
            "npu",
            "ffn",
            PIPELINE_PARALLEL,
            "does not support PP or CP",
            id="npu-pipeline-parallel-ffn",
        ),
    ],
)
def test_mrv2_validator_rejects_before_importing_model_runtime(
    monkeypatch, mrv2_config, backend, role, overrides, expected_error
):
    # Unsupported deployments must fail before importing or constructing a
    # runner. Block the runtime module so an import before rejection fails
    # visibly even when vLLM is installed in the test environment.
    monkeypatch.setitem(sys.modules, MODEL_UTILS_MODULE, None)

    with pytest.raises(RuntimeError, match=expected_error):
        _run_mrv2_validator(mrv2_config, backend, role, overrides)


_OVERRIDE_ROOTS = {
    "par": ("parallel_config",),
    "comp": ("compilation_config",),
    "model": ("model_config",),
    "hf": ("model_config", "hf_config"),
    "sched": ("scheduler_config",),
}


def _validator_call(overrides):
    """Apply dotted-path overrides to ``mrv2_vllm_config()`` for a validator call.

    ``afd.<key>`` edits the AFD dict; other roots are ``_OVERRIDE_ROOTS``
    aliases or plain config attributes. ``expected_role`` (default: the AFD
    role) and ``device_type`` are validator arguments, not config fields.
    """

    overrides = dict(overrides)
    call = {
        "device_type": overrides.pop("device_type", None),
        "expected_role": overrides.pop("expected_role", None),
    }
    config = mrv2_vllm_config()
    afd = config.additional_config["afd"]
    for path, value in overrides.items():
        *parents, name = path.split(".")
        if parents == ["afd"]:
            afd[name] = value
            continue
        target = config
        if parents:
            parents = [*_OVERRIDE_ROOTS.get(parents[0], parents[:1]), *parents[1:]]
        for attr in parents:
            target = getattr(target, attr)
        if not hasattr(target, name):
            raise AttributeError(f"unknown validator override {path!r}")
        setattr(target, name, value)
    call["expected_role"] = call["expected_role"] or afd["role"]
    return config, call


def _err(match, exc_type=RuntimeError):
    return exc_type, match


def _expect(error):
    return nullcontext() if error is None else pytest.raises(error[0], match=error[1])


_GPU_GRAPH = {
    "model.enforce_eager": False,
    "comp.cudagraph_mode": "FULL_DECODE_ONLY",
    "comp.cudagraph_capture_sizes": [8],
    "comp.max_cudagraph_capture_size": 8,
}


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        pytest.param({}, None, id="accept-baseline"),
        pytest.param(
            {"afd.role": "ffn", "hf.architectures": ["AFDDeepseekV2ForCausalLM"]},
            None,
            id="accept-ffn-afd-prefixed-arch",
        ),
        pytest.param(
            {
                "hf.architectures": ["DeepseekV3ForCausalLM"],
                "afd.num_attention_ranks": 6,
                "afd.num_ffn_ranks": 3,
                "par.data_parallel_size": 2,
                "par.tensor_parallel_size": 3,
            },
            None,
            id="accept-attention-dp2-tp3",
        ),
        pytest.param(
            {
                "afd.role": "ffn",
                "hf.architectures": ["Qwen3MoeForCausalLM"],
                "afd.num_attention_ranks": 6,
                "afd.num_ffn_ranks": 3,
                "par.data_parallel_size": 3,
            },
            None,
            id="accept-ffn-ranks-use-ffn-count",
        ),
        pytest.param(
            {
                **_GPU_GRAPH,
                "hf.architectures": ["DeepseekV3ForCausalLM"],
                "hf.hidden_size": 5120,
                "afd.num_attention_ranks": 3,
                "afd.num_ffn_ranks": 3,
                "par.data_parallel_size": 3,
                "comp.cudagraph_capture_sizes": [4, 16],
                "comp.max_cudagraph_capture_size": 16,
                "comp.compile_sizes": [16],
                "comp.compile_ranges_endpoints": [16, 163840],
                "sched.max_num_seqs": 16,
            },
            None,
            id="accept-full-decode-only-graph",
        ),
        pytest.param(
            {**_GPU_GRAPH, "comp.cudagraph_mode": "FULL"},
            _err("FULL_DECODE_ONLY"),
            id="reject-graph-mode-full",
        ),
        pytest.param(
            {"expected_role": "ffn"},
            _err("role mismatch", ValueError),
            id="reject-role-mismatch",
        ),
        pytest.param({"device_type": "npu"}, _err("requires CUDA"), id="reject-npu"),
        pytest.param(
            {"afd.connector": "CAMAsyncAFDConnector"},
            _err("P2pNcclAFDConnector"),
            id="reject-non-p2pnccl-connector",
        ),
        pytest.param(
            {"afd.num_attention_ranks": 2},
            _err("ranks must match DP"),
            id="reject-rank-mismatch",
        ),
        pytest.param({"par.enable_dbo": True}, _err("DBO"), id="reject-dbo-1ub"),
        pytest.param(
            {"par.use_ubatching": True}, _err("ubatching"), id="reject-ubatching-1ub"
        ),
        pytest.param(
            {"par.pipeline_parallel_size": 2}, _err("PP or CP"), id="reject-pp"
        ),
        pytest.param(
            {"par.prefill_context_parallel_size": 2}, _err("PP or CP"), id="reject-pcp"
        ),
        pytest.param(
            {"par.decode_context_parallel_size": 2}, _err("PP or CP"), id="reject-dcp"
        ),
        pytest.param(
            {"par.enable_elastic_ep": True}, _err("static expert"), id="reject-elastic"
        ),
        pytest.param(
            {"par.enable_eplb": True}, _err("static expert"), id="reject-eplb"
        ),
        pytest.param(
            {"par.use_sequence_parallel_moe": True},
            _err("static expert"),
            id="reject-sp-moe",
        ),
        pytest.param(
            {"par.enable_expert_parallel": False},
            _err("static expert"),
            id="reject-no-expert-parallel",
        ),
        pytest.param(
            {"hf.architectures": ["UnsupportedForCausalLM"]},
            _err("registered AFD model"),
            id="reject-unregistered-model",
        ),
    ],
)
def test_gpu_v2_validator_outcome(mrv2_config, monkeypatch, overrides, error):
    if error is not None and error[1] == "registered AFD model":
        monkeypatch.setattr(
            sys.modules[MODEL_UTILS_MODULE],
            "has_afd_model_registration",
            lambda config: False,
        )
    config, call = _validator_call(overrides)
    with _expect(error):
        validate_gpu_model_runner_v2_config(
            config,
            expected_role=call["expected_role"],
            device_type=call["device_type"] or "cuda",
        )


_NPU_SYNC = {"afd.connector": "CAMP2pAFDConnector"}


_NPU_ASYNC = {
    "afd.connector": "CAMAsyncAFDConnector",
    "afd.async_dp": True,
    "afd.compute_gate_on_attention": True,
}


_NPU_DBO = {
    **_NPU_SYNC,
    "afd.num_attention_ranks": 2,
    "par.data_parallel_size": 2,
    "par.enable_dbo": True,
    "par.use_ubatching": True,
    "par.num_ubatches": 2,
}


_NPU_GRAPH = {
    **_NPU_SYNC,
    "model.enforce_eager": False,
    "comp.cudagraph_capture_sizes": [8],
    "comp.max_cudagraph_capture_size": 8,
}


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        pytest.param(_NPU_ASYNC, None, id="accept-async-cam"),
        pytest.param(
            {
                **_NPU_ASYNC,
                "afd.role": "ffn",
                "model.enforce_eager": False,
                "comp.cudagraph_mode": SimpleNamespace(name="FULL"),
            },
            None,
            id="accept-async-ffn-full",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.enable_dbo": True, "par.num_ubatches": 2},
            None,
            id="accept-async-attention-dbo",
        ),
        pytest.param(
            {
                **_NPU_ASYNC,
                "afd.role": "ffn",
                "par.use_ubatching": True,
                "par.num_ubatches": 2,
            },
            _err("requires the Attention role"),
            id="reject-async-ffn-dbo-before-model-registration",
        ),
        pytest.param(
            {
                **_NPU_ASYNC,
                "afd.role": "ffn",
                "model.enforce_eager": False,
                "comp.cudagraph_mode": SimpleNamespace(name="FULL"),
                "par.tensor_parallel_size": 2,
                "afd.num_ffn_ranks": 2,
            },
            _err("requires F TP=1"),
            id="reject-async-ffn-full-tp2-before-model-registration",
        ),
        pytest.param(
            {
                **_NPU_ASYNC,
                "par.use_ubatching": True,
                "par.num_ubatches": 2,
                "speculative_config": object(),
            },
            _err("does not support speculative decoding"),
            id="reject-async-dbo-speculative-before-model-registration",
        ),
        pytest.param(
            {
                **_NPU_ASYNC,
                "afd.num_attention_ranks": 4,
                "par.data_parallel_size": 2,
                "par.tensor_parallel_size": 2,
                "par.use_sequence_parallel_moe": True,
                "comp.pass_config.enable_sp": True,
            },
            None,
            id="accept-async-cam-dp2-tp2-sp",
        ),
        # Model construction, rather than a backend-wide guard, owns effective
        # SP. DeepSeek V2's negative construction regression is kept separately.
        pytest.param(
            {**_NPU_SYNC, "par.use_sequence_parallel_moe": True},
            None,
            id="accept-sync-sp-moe-deferred",
        ),
        pytest.param(
            {**_NPU_SYNC, "comp.pass_config.enable_sp": True},
            None,
            id="accept-sync-pass-sp-deferred",
        ),
        pytest.param(_NPU_DBO, None, id="accept-dbo-eager-dp2"),
        pytest.param(
            {
                **_NPU_DBO,
                "model.enforce_eager": False,
                "comp.cudagraph_mode": "FULL_DECODE_ONLY",
            },
            None,
            id="accept-dbo-graph-dp2",
        ),
        pytest.param(
            {**_NPU_GRAPH, "comp.cudagraph_mode": "FULL"},
            None,
            id="accept-acl-graph-full",
        ),
        pytest.param(
            {**_NPU_GRAPH, "comp.cudagraph_mode": "FULL_DECODE_ONLY"},
            None,
            id="accept-acl-graph-full-decode-only",
        ),
        pytest.param(
            {**_NPU_DBO, "par.data_parallel_size": 1, "afd.num_attention_ranks": 1},
            _err("DBO requires Attention DP > 1"),
            id="reject-dbo-dp1",
        ),
        pytest.param(
            {**_NPU_DBO, "par.num_ubatches": 3},
            _err("DBO requires exactly two ubatches"),
            id="reject-dbo-three-ubatches",
        ),
        pytest.param(
            {**_NPU_DBO, "speculative_config": object()},
            _err("DBO does not support speculative"),
            id="reject-dbo-speculative",
        ),
        pytest.param(
            {**_NPU_GRAPH, "comp.cudagraph_mode": "FULL_AND_PIECEWISE"},
            _err("ACL graph modes FULL"),
            id="reject-acl-graph-full-and-piecewise",
        ),
        pytest.param(
            {**_NPU_ASYNC, "afd.async_dp": False},
            _err("async DP"),
            id="reject-async-cam-sync-dp",
        ),
        pytest.param(
            {**_NPU_ASYNC, "afd.compute_gate_on_attention": False},
            _err("compute_gate_on_attention"),
            id="reject-async-cam-ffn-gate",
        ),
        pytest.param(
            {**_NPU_ASYNC, "model.enforce_eager": False},
            _err("MRV2 DeepSeek-V4"),
            id="reject-async-cam-non-dsv4-graph",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.pipeline_parallel_size": 2},
            _err("PP or CP"),
            id="reject-async-cam-pp",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.prefill_context_parallel_size": 2},
            _err("PP or CP"),
            id="reject-async-cam-pcp",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.decode_context_parallel_size": 2},
            _err("PP or CP"),
            id="reject-async-cam-dcp",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.enable_dbo": True},
            _err("DBO"),
            id="reject-async-cam-dbo-1ub",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.use_ubatching": True},
            _err("DBO"),
            id="reject-async-cam-ubatching-1ub",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.enable_elastic_ep": True},
            _err("static expert"),
            id="reject-async-cam-elastic",
        ),
        pytest.param(
            {**_NPU_ASYNC, "par.enable_eplb": True},
            _err("static expert"),
            id="reject-async-cam-eplb",
        ),
    ],
)
def test_npu_v2_validator_outcome(mrv2_config, overrides, error):
    config, call = _validator_call(overrides)
    config.model_config.hf_text_config = config.model_config.hf_config
    with _expect(error):
        validate_npu_model_runner_v2_config(
            config,
            expected_role=call["expected_role"],
            device_type=call["device_type"] or "npu",
        )


@pytest.mark.parametrize(
    "factor,capacity,error",
    [
        (None, 262144, None),
        ("1", 262144, None),
        ("0.000061035156249", 16, None),
        ("0.000003814697265625", 1, None),
        ("0.0000038146972", 1, None),
        ("0.000003814697", None, "at least one receive row"),
        *[
            (value, None, "decimal number")
            for value in (
                "",
                "invalid",
                "0",
                "-1",
                "1.00000001",
                "nan",
                "inf",
                "0.01_5625",
                "０.５",
            )
        ],
        ("1e-50", None, "at least one receive row"),
    ],
)
def test_cam_receive_capacity_validates_native_float32_envelope(
    monkeypatch, factor, capacity, error
):
    if factor is None:
        monkeypatch.delenv("BATCH_SIZE_FACTOR", raising=False)
    else:
        monkeypatch.setenv("BATCH_SIZE_FACTOR", factor)
    if error:
        with pytest.raises(RuntimeError, match=error):
            cam_receive_capacity()
    else:
        assert cam_receive_capacity() == capacity

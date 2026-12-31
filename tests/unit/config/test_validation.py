# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.config import afd_config_from_mapping
from afd_plugin.validation import (
    ATTENTION_WORKER_FQCN,
    FFN_WORKER_FQCN,
    NPU_ATTENTION_WORKER_FQCN,
    NPU_FFN_WORKER_FQCN,
    assert_compatible_afd_stack,
    cam_receive_capacity,
    validate_afd_world_size,
    validate_gpu_model_runner_v2_config,
    validate_npu_model_runner_v2_config,
    validate_recovery_runtime,
)
from tests.unit.fakes.vllm_config import (
    mrv2_vllm_config,
    npu_async_cam_target_graph_config,
    npu_dspark_config,
)

MODEL_UTILS_MODULE = "afd_plugin.model_executor.models.model_utils"


@pytest.mark.parametrize(
    "field,offset,local,expected_error",
    [
        ("dp_rank_offset", 0, 2, None),
        ("dp_rank_offset", 2, 2, "worker range"),
        ("ep_rank_offset", 2, 2, None),
        ("ep_rank_offset", 3, 2, "worker range"),
        ("dp_rank_offset", 0, 1, "complete native DP group"),
        ("dp_rank_offset", None, 2, "must match"),
    ],
)
def test_service_range_uses_offset_units_and_resolved_local_dp(
    field, offset, local, expected_error
):
    config = afd_config_from_mapping(
        {
            "role": "attention" if field == "dp_rank_offset" else "ffn",
            "connector": "CAMAsyncAFDConnector",
            "num_attention_ranks": 6,
            "num_ffn_ranks": 6,
            **({field: offset} if offset is not None else {}),
        }
    )
    native = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=2,
            data_parallel_size_local=local,
            tensor_parallel_size=2,
        )
    )
    with (
        pytest.raises(RuntimeError, match=expected_error)
        if expected_error
        else nullcontext()
    ):
        validate_afd_world_size(native, config)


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


@pytest.mark.parametrize(
    "pd_role,role,dp_size,tp_size,attention_ranks,error",
    [
        ("pa", "attention", 1, 2, 4, None),
        ("da", "attention", 1, 2, 4, None),
        ("shared_ffn", "ffn", 4, 1, 4, None),
        ("pa", "attention", 2, 2, 4, "requires role=attention, DP=1, TP=2"),
        ("da", "attention", 1, 2, 2, "requires complete Attention DPs"),
    ],
)
def test_native_pd_validates_role_local_world_size(
    mrv2_config, pd_role, role, dp_size, tp_size, attention_ranks, error
):
    config = mrv2_vllm_config(
        role=role,
        num_attention_ranks=attention_ranks,
        num_ffn_ranks=4,
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
    )
    config.additional_config["afd"].update(
        connector="CAMAsyncAFDConnector",
        **{"async": True},
        compute_gate_on_attention=True,
        connector_extra_config={"cam_v2_pd_role": pd_role, "attn_ranks_per_dp": 2},
    )
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        validate_npu_model_runner_v2_config(
            config, expected_role=role, device_type="npu"
        )


@pytest.mark.parametrize(
    "mode,pd_role,role,dp,tp,attn,ffn,error",
    [
        ("pa", "pa", "attention", 1, 4, 4, 4, None),
        ("pa", "pa", "attention", 1, 1, 1, 4, None),
        ("pa", "pa", "attention", 1, 1, 1, 12, None),
        ("pa", "shared_ffn", "ffn", 12, 1, 4, 12, None),
        ("mixed", "da", "attention", 1, 4, 8, 8, None),
        ("mixed", "pa", "attention", 1, 4, 8, 4, None),
        ("da", "da", "attention", 2, 2, 4, 2, None),
        ("pa", "pa", "attention", 1, 2, 2, 1, None),
        ("pa", "pa", "attention", 1, 1, 1, 17, "Unsupported CAM V2 FFN"),
        ("pa", "pa", "attention", 1, 5, 5, 2, None),
        ("pa", "pa", "attention", 1, 17, 17, 2, "16 Attention ranks per active role"),
        ("da", "da", "attention", 1, 2, 3, 4, "complete Attention DPs"),
        ("pa", "pa", "attention", 2, 2, 4, 4, None),
        ("da", "da", "attention", 2, 2, 4, 4, None),
        ("mixed", "shared_ffn", "ffn", 4, 1, 2, 4, None),
        ("da", "da", "attention", 1, 4, 4, 4, None),
        ("da", "shared_ffn", "ffn", 4, 1, 4, 4, None),
        ("pa", "shared_ffn", "ffn", 2, 1, 2, 2, None),
        ("mixed", "pa", "attention", 1, 1, 2, 2, None),
        ("pa", "da", "attention", 1, 4, 4, 4, "role da is disabled"),
        ("da", "pa", "attention", 1, 4, 4, 4, "role pa is disabled"),
    ],
)
def test_cam_v2_role_windows_accept_enabled_placement(
    mrv2_config, mode, pd_role, role, dp, tp, attn, ffn, error
):
    config = mrv2_vllm_config(
        role=role,
        num_attention_ranks=attn,
        num_ffn_ranks=ffn,
        data_parallel_size=dp,
        tensor_parallel_size=tp,
    )
    config.additional_config["afd"].update(
        connector="CAMAsyncAFDConnector",
        **{"async": True},
        compute_gate_on_attention=True,
        connector_extra_config={
            "cam_v2_pd_role": pd_role,
            "attention_topology": mode,
            "attn_ranks_per_dp": (tp if role == "attention" else attn)
            if mode != "mixed"
            else attn // 2,
        },
    )
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        validate_npu_model_runner_v2_config(
            config, expected_role=role, device_type="npu"
        )


@pytest.mark.parametrize(
    "role,local_dps,pa_dps",
    [("pa", 5, "5"), ("da", 3, 5), ("pa", 3, 3), ("da", 5, "3")],
)
def test_cam_v2_uses_local_dp_count_for_unequal_roles(
    mrv2_config, role, local_dps, pa_dps
):
    config = mrv2_vllm_config(
        role="attention",
        num_attention_ranks=8,
        num_ffn_ranks=8,
        data_parallel_size=local_dps,
        tensor_parallel_size=1,
    )
    config.additional_config["afd"].update(
        connector="CAMAsyncAFDConnector",
        **{"async": True},
        compute_gate_on_attention=True,
        connector_extra_config={"cam_v2_pd_role": role, "num_pa_dps": pa_dps},
    )
    validate_npu_model_runner_v2_config(
        config, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize(
    "pd_role,num_ubatches,error",
    [
        ("pa", 1, "exactly two ubatches"),
        ("pa", 3, "exactly two ubatches"),
        ("da", 1, None),
        ("da", 3, None),
        ("da", 4, "CAM V2 DA supports up to 3 microbatches"),
    ],
)
def test_cam_v2_ubatches_keep_generic_and_da_boundaries(
    mrv2_config, pd_role, num_ubatches, error
):
    """Only configured DA windows retain the 1..3 range."""
    config = mrv2_vllm_config(
        role="attention",
        num_attention_ranks=1,
        num_ffn_ranks=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
    )
    config.additional_config["afd"].update(
        connector="CAMAsyncAFDConnector",
        **{"async": True},
        compute_gate_on_attention=True,
        connector_extra_config={
            "cam_v2_pd_role": pd_role,
            "attention_topology": pd_role,
            "attn_ranks_per_dp": 1,
        },
    )
    config.parallel_config.use_ubatching = True
    config.parallel_config.num_ubatches = num_ubatches
    expectation = pytest.raises(RuntimeError, match=error) if error else nullcontext()
    with expectation:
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
        ("use_v2_model_runner", False, "ModelRunnerV2"),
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
        pytest.param("DeepseekV2RoutedExperts", True, id="deepseek-v2-routed"),
        pytest.param("AFDDeepseekV2RoutedExperts", True, id="afd-deepseek-v2-routed"),
        pytest.param("DeepseekV3ForCausalLM", False, id="deepseek-v3"),
        pytest.param("AFDDeepseekV3ForCausalLM", False, id="afd-deepseek-v3"),
        pytest.param("Qwen3_5MoeForConditionalGeneration", True, id="qwen3-5-moe"),
        pytest.param(
            "AFDQwen3_5MoeForConditionalGeneration", True, id="afd-qwen3-5-moe"
        ),
    ],
)
def test_routed_transport_requires_model_that_routes_on_attention(
    monkeypatch, mrv2_config, role, architecture, accepted
):
    mrv2_config.additional_config["afd"].update(
        role=role, connector="DeepEPM2NAFDConnector", compute_gate_on_attention=True
    )
    mrv2_config.model_config.hf_config.architectures = [architecture]

    if accepted:
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda"
        )
        return
    # Workers validate before the connector joins the AFD world; rejecting a
    # model must not need the model runtime.
    monkeypatch.setitem(sys.modules, MODEL_UTILS_MODULE, None)
    with pytest.raises(RuntimeError, match="DeepEPM2NAFDConnector supports only"):
        validate_gpu_model_runner_v2_config(
            mrv2_config, expected_role=role, device_type="cuda"
        )


def _symmetric_ranks(dp_size, tp_size):
    return {
        "parallel_config.data_parallel_size": dp_size,
        "parallel_config.tensor_parallel_size": tp_size,
        "afd.num_attention_ranks": dp_size * tp_size,
        "afd.num_ffn_ranks": dp_size * tp_size,
    }


GRAPH = {"model_config.enforce_eager": False}
V1_RUNNER = {"use_v2_model_runner": False}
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
            V1_RUNNER,
            "AFD NPU requires ModelRunnerV2",
            id="npu-v1-attention",
        ),
        pytest.param(
            "npu", "ffn", V1_RUNNER, "AFD NPU requires ModelRunnerV2", id="npu-v1-ffn"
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


@pytest.mark.parametrize(
    ("role", "tp"), [("attention", 1), ("attention", 2), ("ffn", 1)]
)
def test_eager_prefix_caching_only_blocks_attention_recovery(role, tp):
    config = npu_async_cam_target_graph_config(
        role=role,
        tensor_parallel_size=tp,
        _api_process_count=1,
        nnodes_within_dp=1,
        distributed_executor_backend="mp" if tp > 1 else "uni",
    )
    config.model_config.enforce_eager = True
    fields = config.additional_config["afd"]
    fields["dp_rank_offset" if role == "attention" else "ep_rank_offset"] = 0
    afd = afd_config_from_mapping(fields)
    validate_recovery_runtime(config, afd)

    config.cache_config.enable_prefix_caching = True
    validate_npu_model_runner_v2_config(config, expected_role=role, device_type="npu")
    if role == "attention":
        with pytest.raises(ValueError, match="prefix caching"):
            validate_recovery_runtime(config, afd)
    else:
        validate_recovery_runtime(config, afd)


@pytest.mark.parametrize(
    ("width", "mode", "pull", "allowed"),
    [
        (1, "FULL", False, True),
        (2, "FULL_DECODE_ONLY", False, True),
        (1, "FULL", True, False),
        (4, "FULL", False, True),
        (8, "FULL", False, False),
        (1, "PIECEWISE", False, False),
    ],
)
@pytest.mark.parametrize("eager_peer", [False, True])
def test_fixed_slot_graph_recovery_admission(width, mode, pull, allowed, eager_peer):
    config = npu_async_cam_target_graph_config(
        tensor_parallel_size=width,
        _api_process_count=1,
        nnodes_within_dp=1,
        distributed_executor_backend="mp" if width > 1 else "uni",
    )
    config.lora_config = None
    config.cache_config = SimpleNamespace(enable_prefix_caching=False)
    config.model_config.enforce_eager = eager_peer
    config.compilation_config.cudagraph_mode.name = mode
    if eager_peer and mode == "PIECEWISE":
        # Local graph settings are irrelevant on the eager peer.
        allowed = True
    fields = config.additional_config["afd"]
    fields["connector_extra_config"]["ffn_mega_moe"] = pull
    afd = afd_config_from_mapping(fields)
    if allowed:
        validate_recovery_runtime(config, afd, graph_peer=eager_peer)
    else:
        with pytest.raises(ValueError, match="recovery"):
            validate_recovery_runtime(config, afd, graph_peer=eager_peer)


@pytest.mark.parametrize(
    ("feature", "width", "graph", "allowed"),
    [
        ("dbo", 1, False, True),
        ("serial", 1, False, False),
        ("kv", 1, False, False),
        ("v41", 1, False, False),
        ("dbo", 2, False, True),
        ("dbo", 2, True, False),
        ("sp", 1, False, False),
        ("sp", 2, False, True),
        ("sp", 2, True, True),
        ("sp", 4, True, True),
        ("async", 1, False, True),
        ("async", 2, False, True),
        ("async", 2, True, True),
        ("async", 4, True, True),
        ("dspark", 1, False, True),
        ("dspark", 1, True, True),
        ("dspark", 2, False, True),
        ("draft-graph", 2, True, True),
        ("pull-dspark", 1, False, True),
        ("pull-dspark", 2, False, False),
        ("pull-dspark", 1, True, False),
        ("pull-draft-graph", 1, False, False),
        ("pull-async", 1, False, False),
        ("pull", 2, False, True),
        ("pull", 2, True, False),
        ("pull", 4, False, False),
        ("pull-async-only", 2, False, False),
        ("draft-graph", 1, False, False),
        ("draft-graph", 1, True, True),
        ("mtp", 1, False, False),
        ("dbo-draft", 1, False, False),
    ],
)
def test_recovery_attention_execution_modes(feature, width, graph, allowed):
    config = npu_async_cam_target_graph_config(
        tensor_parallel_size=width,
        data_parallel_size=2,
        data_parallel_size_local=2,
        _api_process_count=1,
        nnodes_within_dp=1,
        distributed_executor_backend="mp" if width > 1 else "uni",
        use_sequence_parallel_moe=feature == "sp",
        all2all_backend="allgather_reducescatter",
        enable_dbo=feature.startswith("dbo"),
        use_ubatching=feature.startswith("dbo") or feature == "serial",
        ubatch_size=2 if feature == "serial" else 0,
        num_ubatches=2,
    )
    if feature == "kv":
        config.kv_transfer_config = SimpleNamespace()
    if feature == "v41":
        config.model_config.hf_text_config.model_type = "deepseek_v41"
    config.lora_config = None
    config.cache_config = SimpleNamespace(enable_prefix_caching=False)
    config.model_config.enforce_eager = not graph
    config.scheduler_config.async_scheduling = feature in (
        "async",
        "pull-async",
        "pull-async-only",
    )
    if feature.startswith("pull"):
        config.additional_config["afd"]["connector_extra_config"]["ffn_mega_moe"] = True
    if feature in (
        "dspark",
        "draft-graph",
        "mtp",
        "dbo-draft",
        "pull-dspark",
        "pull-draft-graph",
        "pull-async",
    ):
        config.speculative_config = SimpleNamespace(
            method="mtp" if feature == "mtp" else "dspark",
            enforce_eager=not feature.endswith("draft-graph"),
        )
    afd = afd_config_from_mapping(config.additional_config["afd"])
    if allowed:
        validate_recovery_runtime(config, afd)
    else:
        with pytest.raises(ValueError, match="recovery"):
            validate_recovery_runtime(config, afd)

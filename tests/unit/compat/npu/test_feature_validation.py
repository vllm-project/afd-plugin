# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: NPU AFD feature validation rejects unsupported combinations before
#              execution.
# Create: 2026-10-19
# Note: Cases exercise the worker admission rules for both NPU roles.
# History: 2026-10-19 create
"""NPU AFD feature validation rejects unsupported combinations before execution."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace

import pytest

from afd_plugin.compat.npu import (
    afd_async_mxfp_stack,
    fail_if_unsupported_npu_afd_features,
    npu_afd_num_ubatches,
)
from afd_plugin.validation import validate_npu_model_runner_v2_config
from tests.unit.fakes.async_ffn import load_async_modules, load_host_module
from tests.unit.fakes.vllm_config import (
    async_moe_config as _async_moe_config,
)
from tests.unit.fakes.vllm_config import (  # noqa: E402
    npu_async_cam_target_graph_config,
    npu_dspark_config,
)
from tests.unit.fakes.vllm_config import (  # noqa: E402
    npu_vllm_config as _vllm_config,
)


@pytest.fixture(autouse=True)
def host_dependencies(monkeypatch):
    load_async_modules(monkeypatch)
    load_host_module(monkeypatch, "afd_plugin.model_executor.models.model_utils")
    load_host_module(monkeypatch, "afd_plugin.connectors.npu.camp2p.mxfp8_transport")
    load_host_module(monkeypatch, "afd_plugin.connectors.npu.camp2p.connector")
    load_host_module(monkeypatch, "afd_plugin.connectors.factory")


def _admit(config):
    validate_npu_model_runner_v2_config(
        config, expected_role=config.additional_config["afd"]["role"], device_type="npu"
    )
    fail_if_unsupported_npu_afd_features(config)


@pytest.fixture
def a5_bf16(monkeypatch):
    pinned = {
        name: SimpleNamespace(
            version="0.34.0",
            read_text=lambda _, sha=commit: json.dumps(
                {"vcs_info": {"vcs": "git", "commit_id": sha}}
            ),
        )
        for name, commit in afd_async_mxfp_stack.AFD_ASYNC_MXFP_STACK
    }
    monkeypatch.setattr(
        afd_async_mxfp_stack,
        "distribution",
        pinned.__getitem__,
    )
    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.npu.ops"],
        "uses_afd_async_registered_buffers",
        lambda: True,
    )
    torch = sys.modules["torch"]
    monkeypatch.setattr(torch, "bfloat16", "bf16")
    utils = sys.modules["vllm_ascend.utils"]
    monkeypatch.setattr(utils, "AscendDeviceType", SimpleNamespace(A5="a5", A3="a3"))
    monkeypatch.setattr(utils, "get_ascend_device_type", lambda: "a5")
    return torch.bfloat16


@pytest.mark.parametrize("name", ["vllm", "vllm-ascend"])
@pytest.mark.parametrize("change", ["release", "commit", "matching"])
def test_afd_async_mxfp_stack_checks_exact_build_and_recorded_source(
    monkeypatch, name, change
):
    installed = {}
    for package, commit in afd_async_mxfp_stack.AFD_ASYNC_MXFP_STACK:
        actual = (
            "0.32.0" if (package == name and change == "release") else "0.34.0+local"
        )
        source = "0" * 40 if (package == name and change == "commit") else commit
        installed[package] = SimpleNamespace(
            version=actual,
            read_text=lambda _, sha=source: json.dumps(
                {"vcs_info": {"vcs": "git", "commit_id": sha}}
            ),
        )
    monkeypatch.setattr(afd_async_mxfp_stack, "distribution", installed.__getitem__)
    if change == "matching" or (name == "vllm-ascend" and change == "release"):
        assert afd_async_mxfp_stack.check_afd_async_mxfp_stack() == {
            package: dist.version for package, dist in installed.items()
        }
    else:
        with pytest.raises(RuntimeError, match=name):
            afd_async_mxfp_stack.check_afd_async_mxfp_stack()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (None, None),
        ("integer_experts", None),
        ("wrong_build", "registered-buffer plugin build"),
        ("wrong_stack", "AFD_ASYNC MXFP4 requires vllm"),
        ("placement", "linear expert placement"),
        ("dtype", "BF16"),
        ("target", "DeepseekV4ForCausalLM"),
        ("ffn_tp", "F TP=1"),
        ("graph", "eager execution"),
        ("ubo", "without DBO or ubatching"),
        ("spec", "without draft models"),
    ],
)
def test_a5_bf16_eager_admission(a5_bf16, monkeypatch, change, message):
    config = _config_with(
        role="ffn",
        extra_config={"dynamicQuant": int(change == "integer_experts")},
        **ASYNC_CAM,
    )
    config.model_config.hf_config.architectures = [
        "DeepseekV4ForCausalLM" if change != "target" else "UnsupportedForCausalLM"
    ]
    config.model_config.dtype = "fp16" if change == "dtype" else a5_bf16
    config.model_config.enforce_eager = change != "graph"
    config.parallel_config.use_ubatching = change == "ubo"
    config.parallel_config.tensor_parallel_size = 2 if change == "ffn_tp" else 1
    if change == "wrong_build":
        monkeypatch.setattr(
            sys.modules["afd_plugin.compat.npu.ops"],
            "uses_afd_async_registered_buffers",
            lambda: False,
        )
    if change == "wrong_stack":
        monkeypatch.setattr(
            afd_async_mxfp_stack,
            "distribution",
            lambda _: SimpleNamespace(version="0.32.0"),
        )
    if change == "placement":
        config.parallel_config.expert_placement_strategy = "round_robin"
    config.speculative_config = object() if change == "spec" else None
    if message:
        with pytest.raises(RuntimeError, match=message):
            fail_if_unsupported_npu_afd_features(config)
    else:
        fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("draft_eager", [True, False])
def test_v2_v4_dspark_requires_eager_draft(a5_bf16, role, draft_eager):
    config = npu_dspark_config(role=role, draft_eager=draft_eager)
    config.model_config.dtype = a5_bf16
    config.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    config.additional_config["afd"]["connector_extra_config"].update(
        cam_v2_pd_role="da" if role == "attention" else "shared_ffn",
        attention_topology="da",
        dynamicQuant=0,
    )
    with nullcontext() if draft_eager else pytest.raises(RuntimeError, match="eager"):
        _admit(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("v2_native", [False, True])
@pytest.mark.parametrize(
    "attention,ffn,draft_experts,extra",
    [
        (1, 2, 128, {"dynamicQuant": 0}),
        (2, 2, 128, {"dynamicQuant": 0}),
        (2, 2, 128, {}),
        (2, 2, 128, {"dynamicQuant": "0"}),
        (2, 2, 127, {"dynamicQuant": 0}),
        (2, 4, 128, {"dynamicQuant": 0}),
        (4, 2, 128, {"dynamicQuant": 0}),
        (1, 3, 128, {"dynamicQuant": 0}),
    ],
)
def test_a5_v41_dspark_requires_even_draft_shards(
    a5_bf16, role, attention, ffn, draft_experts, extra, v2_native
):
    config = npu_dspark_config(role=role)
    afd = config.additional_config["afd"]
    afd.update(
        num_attention_ranks=attention, num_ffn_ranks=ffn, ffn_compute_backend="mega_ffn"
    )
    if v2_native:
        afd["ffn_compute_backend"] = "native"
        extra = dict(
            extra,
            cam_v2_pd_role="da" if role == "attention" else "shared_ffn",
            attention_topology="da",
        )
    afd["connector_extra_config"] = extra
    config.parallel_config.data_parallel_size = (
        attention if role == "attention" else ffn
    )
    config.model_config.dtype = a5_bf16
    config.model_config.hf_config.architectures = ["DeepseekV41ForCausalLM"]
    config.model_config.hf_text_config.model_type = "deepseek_v41_text"
    config.model_config.hf_text_config.n_routed_experts = 384
    config.speculative_config.draft_model_config.hf_text_config.n_routed_experts = (
        draft_experts
    )
    if draft_experts % ffn == 0:
        fail_if_unsupported_npu_afd_features(config)
    else:
        with pytest.raises(ValueError, match="draft experts divisible"):
            fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    "architecture", ["DeepseekV41ForCausalLM", "AFDDeepseekV41ForCausalLM"]
)
def test_a5_v41_eager_admission(a5_bf16, role, architecture):
    config = _config_with(
        role=role,
        model={"dtype": a5_bf16},
        extra_config={"dynamicQuant": 0},
        **ASYNC_CAM,
    )
    config.model_config.hf_config.architectures = [architecture]
    fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize("pd_role", ["pa", "da"])
@pytest.mark.parametrize("num_ubatches", [1, 2, 3])
def test_a5_generic_cam_pa_does_not_inherit_da_ubatching(
    a5_bf16, pd_role, num_ubatches
):
    """Role-neutral V4 stays bounded; only the configured DA topology opts in."""
    config = _config_with(
        role="attention",
        data_parallel_size=1,
        tensor_parallel_size=1,
        num_attention_ranks=1,
        num_ffn_ranks=1,
        use_ubatching=True,
        num_ubatches=num_ubatches,
        ubatch_size=4,
        model={"dtype": a5_bf16},
        extra_config={
            "dynamicQuant": 0,
            "cam_v2_pd_role": pd_role,
            "attention_topology": pd_role,
            "attn_ranks_per_dp": 1,
        },
        **ASYNC_CAM,
    )
    config.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    expectation = (
        nullcontext()
        if pd_role == "da"
        else pytest.raises(RuntimeError, match="requires eager execution")
    )
    with expectation:
        fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    "attn_tp,batch,allowed",
    [
        (1, 32_768, True),
        (1, 32_769, False),
        (2, 65_536, True),
        (2, 65_537, False),
    ],
)
def test_a5_eager_source_rows_per_attention_rank(
    a5_bf16, role, attn_tp, batch, allowed
):
    config = _config_with(
        role=role,
        tensor_parallel_size=attn_tp if role == "attention" else 1,
        num_attention_ranks=attn_tp,
        max_num_batched_tokens=batch,
        model={"dtype": a5_bf16},
        extra_config={"dynamicQuant": 0, "attn_ranks_per_dp": attn_tp},
        **ASYNC_CAM,
    )
    config.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    with nullcontext() if allowed else pytest.raises(RuntimeError, match="32768"):
        fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize(
    "batch,allowed", [(32_768, True), (32_770, False), (65_536, False)]
)
def test_a5_pa_pcp_members_do_not_increase_the_source_limit(a5_bf16, batch, allowed):
    config = _config_with(
        role="attention",
        data_parallel_size=2,
        prefill_context_parallel_size=2,
        num_attention_ranks=4,
        num_ffn_ranks=4,
        max_num_batched_tokens=batch,
        model={"dtype": a5_bf16},
        extra_config=dict(
            dynamicQuant=0,
            cam_v2_pd_role="pa",
            attention_topology="pa",
            attn_ranks_per_dp=2,
        ),
        **ASYNC_CAM,
    )
    config.model_config.hf_config.architectures = ["DeepseekV41ForCausalLM"]
    config.model_config.hf_text_config.model_type = "deepseek_v41_text"
    with nullcontext() if allowed else pytest.raises(RuntimeError, match="32768"):
        fail_if_unsupported_npu_afd_features(config)


TWO_UBATCH_DBO = dict(
    enable_dbo=True, use_ubatching=True, num_ubatches=2, ubatch_size=4
)
ASYNC_CAM = dict(connector="CAMAsyncAFDConnector", async_dp=True)


@pytest.mark.parametrize(
    "role,draft_eager,target_eager,model_type,error",
    [
        ("attention", True, True, "deepseek_v4", None),
        ("ffn", True, True, "deepseek_v4", None),
        ("attention", False, True, "deepseek_v4", "draft Graph requires target"),
        (
            "attention",
            True,
            True,
            "deepseek_v2",
            "requires DeepSeek V4",
        ),
        ("ffn", False, True, "deepseek_v4", None),
        ("ffn", True, False, "deepseek_v4", None),
        ("ffn", False, False, "deepseek_v4", None),
        ("attention", True, False, "deepseek_v4", None),
        ("attention", False, False, "deepseek_v4", None),
    ],
)
def test_dspark_feature_boundaries(role, draft_eager, target_eager, model_type, error):
    config = npu_dspark_config(role=role, draft_eager=draft_eager)
    config.model_config.enforce_eager = target_eager
    if role == "attention" and not target_eager:
        config.compilation_config.mode = 0
        config.compilation_config.cudagraph_mode.name = "FULL_DECODE_ONLY"
    config.model_config.hf_text_config.model_type = model_type
    if error:
        with pytest.raises(RuntimeError, match=error):
            _admit(config)
    else:
        _admit(config)


@pytest.mark.parametrize("draft_eager", [True, False])
def test_dspark_target_graph_reuses_tp4(monkeypatch, draft_eager):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0")
    config = npu_dspark_config(tp_size=4, draft_eager=draft_eager)
    config.model_config.enforce_eager = False
    config.compilation_config.mode = 0
    config.compilation_config.cudagraph_mode.name = "FULL_DECODE_ONLY"
    fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize(
    "mode", ["FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE"]
)
def test_dspark_ffn_graph_requires_full_mode(mode):
    config = npu_dspark_config(role="ffn")
    config.model_config.enforce_eager = False
    config.compilation_config.cudagraph_mode.name = mode
    with pytest.raises(ValueError, match="explicit cudagraph_mode=FULL"):
        _admit(config)


@pytest.mark.parametrize(
    "anchor,num_requests,capacity,allowed",
    [
        (True, 3, 15, True),
        (True, 4, 15, False),
        (False, 3, 18, True),
        (False, 3, 17, False),
    ],
)
def test_dspark_draft_queries_fit_native_capacity(
    anchor, num_requests, capacity, allowed
):
    config = npu_dspark_config()
    config.speculative_config.draft_model_config.hf_config.sample_from_anchor = anchor
    config.scheduler_config.max_num_seqs = num_requests
    config.scheduler_config.max_num_batched_tokens = capacity
    expected = (
        nullcontext()
        if allowed
        else pytest.raises(RuntimeError, match="draft query capacity")
    )
    with expected:
        _admit(config)


def _config_with(*, model=None, max_num_batched_tokens=None, **kwargs):
    is_async = kwargs.get("connector") == "CAMAsyncAFDConnector"
    if (
        not is_async
        and kwargs.get("use_ubatching")
        and kwargs.get("role", "attention") == "attention"
    ):
        kwargs.setdefault("data_parallel_size", 2)
    if is_async:
        kwargs.setdefault("compute_gate_on_attention", True)
        kwargs["extra_config"] = {"dynamicQuant": 1, **kwargs.get("extra_config", {})}
    config = _vllm_config(**kwargs)
    if is_async:
        config.model_config.hf_text_config.model_type = "deepseek_v4"
    for name, value in (model or {}).items():
        setattr(config.model_config, name, value)
    if max_num_batched_tokens is not None:
        config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    return config


def _mla_dbo(cudagraph_mode, **model_fields):
    return _config_with(
        use_mla=True,
        cudagraph_mode=cudagraph_mode,
        model={
            "hf_text_config": SimpleNamespace(model_type="deepseek_v2", **model_fields)
        },
        **TWO_UBATCH_DBO,
    )


def test_camp2p_admission_after_connector_preloaded(monkeypatch):
    package = import_module("afd_plugin.connectors.npu.camp2p")
    connector = import_module("afd_plugin.connectors.npu.camp2p.connector")
    monkeypatch.setattr(package, "connector", connector, raising=False)

    with monkeypatch.context() as isolated:
        load_async_modules(isolated)
        load_host_module(isolated, "afd_plugin.connectors.npu.camp2p.connector")
        load_host_module(isolated, "afd_plugin.connectors.factory")
        _admit(_config_with())

    _admit(_config_with())


@pytest.mark.parametrize(
    ("config", "error"),
    [
        pytest.param(_config_with(model={"enforce_eager": False}), None, id="graph"),
        pytest.param(_config_with(**TWO_UBATCH_DBO), None, id="two-ubatches"),
        pytest.param(
            _config_with(**{**TWO_UBATCH_DBO, "num_ubatches": 4}),
            "exactly two ubatches",
            id="four-ubatches",
        ),
        pytest.param(
            _config_with(extra_config={"quant_mode": 1}),
            r"supports quant_mode=\[0, 4\]; got 1",
            id="quant",
        ),
        pytest.param(
            _config_with(connector="P2pNcclAFDConnector", extra_config={"core_num": 8}),
            "requires either synchronous CAMP2p",
            id="unsupported-npu-connector",
        ),
        pytest.param(_mla_dbo("FULL"), "FULL_DECODE_ONLY", id="mla-full"),
        pytest.param(
            _mla_dbo("FULL_AND_PIECEWISE"), "FULL_DECODE_ONLY", id="mla-mixed"
        ),
        pytest.param(_mla_dbo("FULL_DECODE_ONLY"), None, id="mla-decode"),
        pytest.param(_mla_dbo("FULL", index_topk=8), None, id="sparse"),
        # Compressor models select the DSA backend, whose graph-params update is
        # a no-op, so the MLA DBO graph rules do not apply.
        pytest.param(
            _mla_dbo("FULL", index_topk=512, compress_ratios=[0, 4, 128]),
            None,
            id="compressor",
        ),
        pytest.param(
            _config_with(
                use_mla=True,
                cudagraph_mode="FULL_DECODE_ONLY",
                speculative_config=object(),
                **TWO_UBATCH_DBO,
            ),
            "does not support speculative decoding",
            id="mla-draft",
        ),
        pytest.param(
            _config_with(**{**ASYNC_CAM, "async_dp": False}),
            "async=true",
            id="async-off",
        ),
        # Since #545 Async CAM Attention accepts FULL; the native backend resolves
        # it to FULL_DECODE_ONLY, so this shape is valid rather than rejected.
        pytest.param(
            _config_with(model={"enforce_eager": False}, **ASYNC_CAM),
            None,
            id="async-graph",
        ),
        pytest.param(
            _config_with(use_ubatching=True, **ASYNC_CAM),
            "DBO requires exactly two ubatches",
            id="async-native-ubatching",
        ),
        pytest.param(
            _config_with(enable_dbo=True, **ASYNC_CAM),
            "DBO requires exactly two ubatches",
            id="async-native-dbo",
        ),
        *(
            pytest.param(
                _config_with(
                    use_mla=True, extra_config={"dynamicQuant": value}, **ASYNC_CAM
                ),
                error,
                id=f"async-dynamic-quant-{value}",
            )
            for value, error in (
                (0, "dynamicQuant=1"),
                ("1", None),
                (2, "dynamicQuant"),
            )
        ),
        pytest.param(
            _config_with(
                compute_gate_on_attention=True,
                use_v2_model_runner=True,
                use_mla=True,
                tensor_parallel_size=2,
                num_attention_ranks=2,
                extra_config={"attn_ranks_per_dp": 2},
                max_num_batched_tokens=5,
                **ASYNC_CAM,
            ),
            "divisible by attn_ranks_per_dp",
            id="async-mrv2-fractional-tp-capacity",
        ),
        pytest.param(_async_moe_config(), None, id="moe-request-tp1"),
        pytest.param(
            _async_moe_config(tensor_parallel_size=2, num_attention_ranks=2),
            None,
            id="moe-token-attention-tp2",
        ),
        pytest.param(
            _async_moe_config(role="ffn"),
            None,
            id="moe-token-ffn-tp1",
        ),
        pytest.param(
            _async_moe_config(compute_gate_on_attention=False),
            "compute_gate_on_attention",
            id="moe-missing-attention-gate",
        ),
        pytest.param(
            _async_moe_config(num_ubatches=3),
            "exactly two",
            id="moe-three-stages",
        ),
        pytest.param(
            _async_moe_config(decode_context_parallel_size=2),
            "CP",
            id="moe-decode-context-parallel",
        ),
        pytest.param(
            _async_moe_config(prefill_context_parallel_size=2),
            "CP",
            id="moe-prefill-context-parallel",
        ),
        pytest.param(
            _async_moe_config(
                tensor_parallel_size=2, num_attention_ranks=2, attn_ranks_per_dp=1
            ),
            "attn_ranks_per_dp",
            id="moe-attention-cam-tp-mismatch",
        ),
    ],
)
def test_npu_feature_validation(config, error):
    with (
        pytest.raises((RuntimeError, ValueError), match=error)
        if error
        else nullcontext()
    ):
        _admit(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
def test_async_cam_rejects_models_without_layered_ffn(role, model_type):
    config = _vllm_config(
        role=role,
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        use_mla=True,
        extra_config={"dynamicQuant": 1},
    )
    config.model_config.hf_text_config.model_type = model_type
    with pytest.raises(RuntimeError, match="requires DeepSeek V4"):
        _admit(config)


@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_async_cam_target_graph_feature_admission(monkeypatch, dp_size, tp_size):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "1")
    config = npu_async_cam_target_graph_config(
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        num_attention_ranks=dp_size * tp_size,
    )
    config.kv_transfer_config = object()
    config.parallel_config.use_sequence_parallel_moe = True
    fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize(
    "method,uses_draft,error",
    [
        ("mtp", True, "native draft models or MTP"),
        ("ngram", False, None),
    ],
)
def test_async_cam_target_graph_feature_preserves_draft_model_boundary(
    monkeypatch, method, uses_draft, error
):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0")
    config = npu_async_cam_target_graph_config()
    config.speculative_config = SimpleNamespace(
        method=method,
        use_eagle=lambda: False,
        uses_draft_model=lambda: uses_draft,
    )
    with pytest.raises(RuntimeError, match=error) if error else nullcontext():
        fail_if_unsupported_npu_afd_features(config)


def test_npu_afd_num_ubatches_reads_two_ubatch_dbo():
    assert npu_afd_num_ubatches(_vllm_config(**TWO_UBATCH_DBO)) == 2


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    ("factor", "max_num_batched_tokens", "mega", "rejected"),
    [
        ("0.015625", 8192, False, True),
        ("0.015625", 8192, True, False),
        ("0.015625", 4096, False, False),
        ("0.5", 8192, False, False),
        (None, 262144, False, False),
        ("0", 16, False, True),
        ("nan", 16, False, True),
        ("invalid", 16, False, True),
        ("0.01_5625", 4096, False, True),
        ("0.00000001", 16, False, True),
        ("0.00000001", 16, True, True),
    ],
)
def test_npu_async_feature_validation_checks_receive_capacity(
    monkeypatch,
    role,
    mega,
    factor,
    max_num_batched_tokens,
    rejected,
):
    if factor is None:
        monkeypatch.delenv("BATCH_SIZE_FACTOR", raising=False)
    else:
        monkeypatch.setenv("BATCH_SIZE_FACTOR", factor)
    config = _vllm_config(
        role=role,
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        use_mla=True,
        use_v2_model_runner=True,
        num_attention_ranks=2,
        tensor_parallel_size=2 if role == "attention" else 1,
        extra_config={
            "attn_ranks_per_dp": 2,
            "ffn_mega_moe": mega,
            "dynamicQuant": 1,
        },
    )
    config.model_config.hf_text_config.model_type = "deepseek_v4"
    config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    if rejected:
        with pytest.raises(RuntimeError, match="BATCH_SIZE_FACTOR"):
            _admit(config)
    else:
        _admit(config)


@pytest.mark.parametrize(
    "extra_config,additional_config,model_type,use_mla,error",
    [
        ({}, {"mix_placement": True}, "deepseek_v4", False, "routed-only"),
        *[
            (
                {},
                {"finegrained_tp_config": {key: 2}},
                "deepseek_v4",
                False,
                "finegrained TP",
            )
            for key in (
                "oproj_tensor_parallel_size",
                "mlp_tensor_parallel_size",
                "embedding_tensor_parallel_size",
                "lmhead_tensor_parallel_size",
            )
        ],
        ({}, {}, "qwen3_moe", True, "requires DeepSeek V4"),
        ({}, {}, "deepseek_v2", False, "requires DeepSeek V4"),
    ],
)
def test_npu_async_mrv2_feature_boundaries(
    extra_config, additional_config, model_type, use_mla, error
):
    config = _vllm_config(
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        use_v2_model_runner=True,
        use_mla=use_mla,
        extra_config={"dynamicQuant": 1, **extra_config},
    )
    config.additional_config.update(additional_config)
    config.model_config.hf_text_config.model_type = model_type
    with pytest.raises(RuntimeError, match=error):
        _admit(config)


def test_npu_async_mrv2_features_allow_shared_expert_dp():
    config = _config_with(
        **ASYNC_CAM,
        enable_expert_parallel=True,
        tensor_parallel_size=2,
        extra_config={"attn_ranks_per_dp": 2},
    )
    config.additional_config["enable_shared_expert_dp"] = True
    _admit(config)


@pytest.mark.parametrize(
    "model_type,use_mla,tp_size,use_sp,local_ubatching",
    [
        ("deepseek_v4", False, 1, False, False),
        ("deepseek_v4", False, 2, True, False),
        ("deepseek_v4", False, 2, False, True),
        ("deepseek_v4", False, 2, True, True),
    ],
)
def test_npu_async_mrv2_features_allow_model_layouts(
    model_type, use_mla, tp_size, use_sp, local_ubatching
):
    config = _vllm_config(
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        use_v2_model_runner=True,
        use_mla=use_mla,
        tensor_parallel_size=tp_size,
        use_sequence_parallel_moe=use_sp,
        use_ubatching=local_ubatching,
        num_ubatches=2,
        num_attention_ranks=2 * tp_size,
        data_parallel_size=2,
        extra_config={
            "attn_ranks_per_dp": tp_size,
            "dynamicQuant": 1,
        },
    )
    config.model_config.hf_text_config.model_type = model_type
    config.additional_config["enable_flashcomm1"] = use_sp
    _admit(config)


@pytest.mark.parametrize(
    "connector,gate,dynamic_quant,error",
    [
        ("P2pNcclAFDConnector", False, 0, "requires either synchronous CAMP2p"),
        ("CAMP2pAFDConnector", False, 0, None),
        ("CAMAsyncAFDConnector", False, 1, "compute_gate_on_attention"),
        ("CAMAsyncAFDConnector", True, 0, "dynamicQuant=1"),
        ("CAMAsyncAFDConnector", True, 1, None),
    ],
)
def test_dsv4_connector_and_quantization_policy(connector, gate, dynamic_quant, error):
    async_cam = connector == "CAMAsyncAFDConnector"
    config = _vllm_config(
        connector=connector,
        async_dp=async_cam,
        compute_gate_on_attention=gate,
        extra_config={"dynamicQuant": dynamic_quant} if async_cam else {},
    )
    config.model_config.hf_text_config.model_type = "deepseek_v4"
    with pytest.raises(RuntimeError, match=error) if error else nullcontext():
        _admit(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_dspark_requires_strict_model_type_even_with_dsv4_architecture(role):
    config = npu_dspark_config(role=role)
    config.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    config.model_config.hf_text_config.model_type = "deepseek_v2"
    with pytest.raises(RuntimeError, match="DSpark supports only DeepSeek-V4"):
        _admit(config)

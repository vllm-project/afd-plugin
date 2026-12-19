# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU regression checks for the two independent vLLM admission paths."""

import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from afd_plugin.compat.patches.npu import v41_dbo
from afd_plugin.validation import validate_npu_model_runner_v2_config
from tests.unit.fakes.vllm_config import npu_v41_dbo_config


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv("P2_V41_DBO", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "ascend,afd")
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(device_type="npu")),
    )
    return npu_v41_dbo_config()


@pytest.mark.parametrize(
    "change",
    [
        "off",
        "ffn",
        "draft",
        "prefix",
        "encoder",
        "vision",
        "rank_mismatch",
        "overlap",
        "graph",
        "shared",
        "disk",
        "no_engram",
        "platform",
        "plugin",
        "missing_quant",
        "quant",
    ],
)
def test_standalone_dbo_rejects_incompatible_config(config, monkeypatch, change):
    assert v41_dbo.allows_v41_dbo(config)
    afd = config.additional_config["afd"]
    if change == "off":
        monkeypatch.delenv("P2_V41_DBO")
    elif change == "ffn":
        afd["role"] = "ffn"
    elif change == "draft":
        config.speculative_config = SimpleNamespace(method="dspark")
    elif change == "prefix":
        config.cache_config.enable_prefix_caching = True
    elif change == "encoder":
        config.model_config.is_encoder_decoder = True
    elif change == "vision":
        config.model_config.supports_multimodal_inputs = True
    elif change == "rank_mismatch":
        config.engram_config.cpu_offload = False
        config.parallel_config.data_parallel_size = 2
    elif change == "overlap":
        config.parallel_config.num_ubatches = 3
    elif change == "graph":
        config.model_config.enforce_eager = False
    elif change == "shared":
        config.engram_config.dp_shared_memory = True
    elif change == "disk":
        config.engram_config.disk_offload = True
    elif change == "no_engram":
        config.model_config.hf_text_config.engram_layer_ids = []
    elif change == "platform":
        sys.modules["vllm.platforms"].current_platform.device_type = "cuda"
    elif change == "plugin":
        monkeypatch.setenv("VLLM_PLUGINS", "ascend")
    elif change == "missing_quant":
        del afd["connector_extra_config"]["dynamicQuant"]
    else:
        afd["connector_extra_config"]["dynamicQuant"] = 1
    assert not v41_dbo.allows_v41_dbo(config)


@pytest.fixture
def target(config):
    config.engram_config.cpu_offload = False
    config.parallel_config.use_ubatching = True
    config.parallel_config.data_parallel_size = 2
    config.additional_config["afd"].update(num_attention_ranks=2, num_ffn_ranks=2)
    return config


@pytest.mark.parametrize(
    "layers,engram_ids,experts,attention,ffn",
    [
        (43, [1], 384, 1, 1),
        (3, [0, 2], 384, 1, 1),
        (3, [1], 128, 1, 1),
        (3, [1], 384, 2, 2),
        (43, [1, 14], 256, 2, 4),
        (43, [1, 14], 384, 4, 12),
    ],
)
def test_standalone_dbo_accepts_model_layout(
    target, layers, engram_ids, experts, attention, ffn
):
    text = target.model_config.hf_text_config
    text.num_hidden_layers = layers
    text.engram_layer_ids = engram_ids
    text.n_routed_experts = experts
    target.parallel_config.data_parallel_size = attention
    target.additional_config["afd"].update(
        num_attention_ranks=attention, num_ffn_ranks=ffn
    )
    assert v41_dbo.allows_v41_dbo(target)
    validate_npu_model_runner_v2_config(
        target, expected_role="attention", device_type="npu"
    )


@pytest.fixture
def dspark(target):
    target.speculative_config = SimpleNamespace(
        method="dspark",
        enforce_eager=True,
        target_model_config=target.model_config,
        draft_model_config=SimpleNamespace(architecture="DSparkDraftModel"),
    )
    return target


@pytest.mark.parametrize(
    "attention,ffn,extra",
    [
        (1, 1, {"dynamicQuant": 0}),
        (2, 2, {"dynamicQuant": 0}),
        (2, 2, {}),
        (2, 2, {"dynamicQuant": "0"}),
        (2, 4, {"dynamicQuant": 0}),
    ],
)
def test_dspark_target_dbo_admission(dspark, attention, ffn, extra):
    dspark.parallel_config.data_parallel_size = attention
    dspark.additional_config["afd"].update(
        num_attention_ranks=attention, num_ffn_ranks=ffn, connector_extra_config=extra
    )
    assert v41_dbo.allows_v41_dbo(dspark)
    validate_npu_model_runner_v2_config(
        dspark, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize("change", ["graph", "mtp", "disabled", "role", "dp", "quant"])
def test_dspark_does_not_bypass_dbo_guards(dspark, monkeypatch, change):
    if change == "graph":
        dspark.speculative_config.enforce_eager = False
    elif change == "mtp":
        dspark.speculative_config.method = "mtp"
    elif change == "disabled":
        monkeypatch.delenv("P2_V41_DBO")
    elif change == "role":
        dspark.additional_config["afd"]["role"] = "ffn"
    elif change == "quant":
        dspark.additional_config["afd"]["connector_extra_config"]["dynamicQuant"] = "1"
    else:
        dspark.parallel_config.data_parallel_size = 1
    assert not v41_dbo.allows_v41_dbo(dspark)


def test_dspark_draft_validates_target_engram(dspark, monkeypatch):
    calls: list[object] = []
    dspark.engram_config.verify_model_config = calls.append
    dspark.engram_config.resolve_dp_shared_memory = calls.append
    dspark.engram_config.verify_parallel_config = calls.append
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(VllmConfig=object))
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.vllm",
        SimpleNamespace(logger=SimpleNamespace(info_once=lambda *args: None)),
    )
    dspark.model_config = dspark.speculative_config.draft_model_config
    v41_dbo._resolve_and_verify_engram_config(dspark)
    assert calls == [
        dspark.speculative_config.target_model_config,
        dspark.parallel_config,
        dspark.parallel_config,
    ]
    assert not v41_dbo.allows_v41_dbo(dspark)


@pytest.mark.parametrize("cpu_offload", [True, False], ids=["host", "hbm"])
def test_revalidation_keeps_native_checks(config, monkeypatch, cpu_offload):
    config.engram_config.cpu_offload = cpu_offload
    calls: list[object] = []

    class Config:
        def _resolve_and_verify_engram_config(self):
            raise ValueError("native rejection")

        def _get_dbo_unsupported_features(self):
            return ["dual batch overlap with multimodal models", "LoRA"]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.34.0"))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(VllmConfig=Config))
    monkeypatch.setitem(
        sys.modules,
        "vllm.config.vllm",
        SimpleNamespace(logger=SimpleNamespace(info_once=lambda *args: None)),
    )
    config.engram_config.verify_model_config = calls.append
    config.engram_config.resolve_dp_shared_memory = calls.append
    config.engram_config.verify_parallel_config = calls.append
    for _ in range(2):
        v41_dbo.install_config_checks()
        Config._resolve_and_verify_engram_config(config)
        assert Config._get_dbo_unsupported_features(config) == ["LoRA"]
    assert (
        calls
        == [config.model_config, config.parallel_config, config.parallel_config] * 2
    )
    config.parallel_config.enable_dbo = False
    with pytest.raises(ValueError, match="native rejection"):
        Config._resolve_and_verify_engram_config(config)
    assert len(Config._get_dbo_unsupported_features(config)) == 2


@pytest.fixture
def async_llm(monkeypatch):
    class AsyncLLM:
        def __init__(self, config, pending=False):
            self.vllm_config = config
            self.events: list[int | str | None] = []
            self.output_handler = self.events
            self.output_processor = SimpleNamespace(
                has_unfinished_requests=lambda: pending
            )
            self.engine_core = SimpleNamespace(
                shutdown=lambda timeout: self.events.append(timeout)
            )

        def shutdown(self, timeout=None):
            self.engine_core.shutdown(timeout=timeout)
            self.events.append("cancel")

    module = SimpleNamespace(
        AsyncLLM=AsyncLLM,
        shutdown_prometheus=lambda: None,
        cancel_task_threadsafe=lambda events: events.append("cancel"),
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.34.0"))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", module)
    return AsyncLLM


@pytest.mark.parametrize("pending", [False, True])
def test_drain_precedes_cancel_only_for_pending_clients(config, async_llm, pending):
    v41_dbo.install_shutdown(config)
    client = async_llm(config, pending)
    client.shutdown(timeout=30)
    assert client.events == ([30, "cancel"] if pending else ["cancel", 30])


def test_flag_off_leaves_native_shutdown_installed(config, async_llm, monkeypatch):
    monkeypatch.delenv("P2_V41_DBO")
    native = async_llm.shutdown
    v41_dbo.install_shutdown(config)
    assert async_llm.shutdown is native


@pytest.mark.parametrize("opt_out", ["flag", "config"])
def test_mixed_clients_keep_native_shutdown_for_opt_out(
    config, async_llm, monkeypatch, opt_out
):
    v41_dbo.install_shutdown(config)
    enabled = async_llm(config)
    other = deepcopy(config)
    if opt_out == "flag":
        monkeypatch.delenv("P2_V41_DBO")
    else:
        other.parallel_config.enable_dbo = False
    v41_dbo.install_shutdown(other)
    disabled = async_llm(other)
    disabled.shutdown(timeout=30)
    assert disabled.events == [30, "cancel"]

    monkeypatch.setenv("P2_V41_DBO", "1")
    enabled.shutdown(timeout=30)
    assert enabled.events == ["cancel", 30]


@pytest.fixture
def graph_config(monkeypatch):
    pytest.importorskip("torch")
    ascend = pytest.importorskip("vllm_ascend.ascend_config")
    utils = pytest.importorskip("vllm_ascend.utils")
    runtime = ascend.AscendConfig(
        sparse_kv_offload_config=ascend.SparseKVOffloadConfig(),
        multistream_dsv4_dsa_overlap=False,
    )
    monkeypatch.setattr(ascend, "get_ascend_config", lambda: runtime)
    monkeypatch.setattr(
        utils, "get_ascend_device_type", lambda: utils.AscendDeviceType.A5
    )
    monkeypatch.setenv("AFD_V41_DBO_GRAPH", "1")
    return runtime


@pytest.mark.parametrize(
    "change", ["off", "no_dbo", "kv", "lora", "multi_ffn", "spec", "mrv1", "not_a5"]
)
def test_decode_graphs_require_standalone_dbo(
    monkeypatch, graph_config, config, change
):
    from afd_plugin.model_executor.models.npu.v41_decode_graph import (
        enable_decode_graphs,
    )

    config.lora_config = None
    assert enable_decode_graphs(config)
    if change == "off":
        monkeypatch.delenv("AFD_V41_DBO_GRAPH")
    elif change == "no_dbo":
        monkeypatch.delenv("P2_V41_DBO")
    elif change == "kv":
        config.kv_transfer_config = object()
    elif change == "lora":
        config.lora_config = object()
    elif change == "multi_ffn":
        config.additional_config["afd"]["num_ffn_ranks"] = 2
    elif change == "spec":
        config.speculative_config = SimpleNamespace(
            method="dspark", enforce_eager=True, draft_model_config=object()
        )
    elif change == "mrv1":
        config.use_v2_model_runner = False
    else:
        from vllm_ascend import utils

        monkeypatch.setattr(utils, "get_ascend_device_type", lambda: None)
    assert not enable_decode_graphs(config)


@pytest.mark.parametrize(
    "raw,resolved,eligible",
    [
        (None, None, False),
        (True, True, False),
        (False, False, True),
        (True, False, True),
        (False, True, False),
    ],
)
def test_graphs_follow_resolved_overlap(graph_config, config, raw, resolved, eligible):
    from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig

    from afd_plugin.model_executor.models.npu.v41_decode_graph import (
        enable_decode_graphs,
    )

    config.lora_config = None
    if raw is not None:
        config.additional_config["multistream_dsv4_dsa_overlap"] = raw
    graph_config.multistream_dsv4_dsa_overlap = (
        AscendConfig(
            sparse_kv_offload_config=SparseKVOffloadConfig()
        ).multistream_dsv4_dsa_overlap
        if resolved is None
        else resolved
    )
    before = deepcopy(config.additional_config)
    assert enable_decode_graphs(config) is eligible
    assert config.additional_config == before
    assert graph_config.multistream_dsv4_dsa_overlap is not eligible


def test_disabled_graphs_do_not_require_a_runtime(monkeypatch):
    pytest.importorskip("torch")
    from afd_plugin.model_executor.models.npu.v41_decode_graph import (
        enable_decode_graphs,
    )

    monkeypatch.delenv("AFD_V41_DBO_GRAPH", raising=False)
    assert not enable_decode_graphs(None)

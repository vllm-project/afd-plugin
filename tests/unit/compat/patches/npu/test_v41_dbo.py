# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU regression checks for the two independent vLLM admission paths."""

import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from afd_plugin.compat.patches.npu import v41_dbo
from afd_plugin.validation import validate_npu_model_runner_v2_config


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv("P2_V41_DBO", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "ascend,afd")
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(device_type="npu")),
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            enforce_eager=True,
            supports_multimodal_inputs=False,
            is_encoder_decoder=False,
            enable_prompt_embeds=False,
            hf_text_config=SimpleNamespace(
                num_hidden_layers=3, n_routed_experts=384, engram_layer_ids=[1]
            ),
        ),
        parallel_config=SimpleNamespace(
            enable_dbo=True,
            num_ubatches=2,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        engram_config=SimpleNamespace(
            cpu_offload=True,
            disk_offload=False,
            dp_shared_memory=False,
            embedding_across_dp=False,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        speculative_config=None,
        additional_config={
            "afd": dict(
                connector="CAMAsyncAFDConnector",
                role="attention",
                num_attention_ranks=1,
                num_ffn_ranks=1,
                async_dp=True,
                compute_gate_on_attention=True,
                ffn_compute_backend="mega_ffn",
                mega_ffn_execution_mode="persistent",
                connector_extra_config={"dynamicQuant": 0},
            )
        },
    )


@pytest.mark.parametrize(
    "change",
    [
        "off",
        "ffn",
        "draft",
        "prefix",
        "encoder",
        "vision",
        "multi_dp",
        "overlap",
        "graph",
        "shared",
        "disk",
        "experts",
        "platform",
        "plugin",
        "missing_quant",
        "quant",
    ],
)
def test_only_verified_target_is_admitted(config, monkeypatch, change):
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
    elif change == "multi_dp":
        config.parallel_config.data_parallel_size = 2
    elif change == "overlap":
        config.parallel_config.num_ubatches = 3
    elif change == "graph":
        config.model_config.enforce_eager = False
    elif change == "shared":
        config.engram_config.dp_shared_memory = True
    elif change == "disk":
        config.engram_config.disk_offload = True
    elif change == "experts":
        config.model_config.hf_text_config.n_routed_experts = 128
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
def dspark(config):
    config.model_config.hf_config = SimpleNamespace(
        architectures=[config.model_config.architecture]
    )
    config.model_config.hf_text_config.model_type = "deepseek_v41_text"
    config.engram_config.cpu_offload = False
    config.use_v2_model_runner = True
    config.parallel_config.enable_expert_parallel = True
    config.parallel_config.enable_elastic_ep = False
    config.parallel_config.enable_eplb = False
    config.parallel_config.use_ubatching = True
    config.parallel_config.data_parallel_size = 2
    config.additional_config["afd"].update(num_attention_ranks=2, num_ffn_ranks=2)
    config.speculative_config = SimpleNamespace(
        method="dspark",
        enforce_eager=True,
        target_model_config=config.model_config,
        draft_model_config=SimpleNamespace(architecture="DSparkDraftModel"),
    )
    return config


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
    calls = []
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
    calls = []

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
            self.events = []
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

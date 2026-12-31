# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU regression checks for V4.1 configuration checks and API shutdown."""

import sys
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from afd_plugin.compat.npu.runtime_config import uses_v41_local_replay
from afd_plugin.compat.patches.npu import ascend_platform, v41_dbo, v41_shutdown
from afd_plugin.config import uses_private_engram
from afd_plugin.validation import validate_npu_model_runner_v2_config
from tests.unit.fakes.vllm_config import npu_v41_dbo_config, npu_vllm_config


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv("VLLM_PLUGINS", "ascend,afd")
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(device_type="npu")),
    )
    return npu_v41_dbo_config()


@pytest.fixture
def pa_config(config, monkeypatch):
    config.additional_config = npu_vllm_config(
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        num_attention_ranks=4,
        num_ffn_ranks=4,
        extra_config=dict(
            dynamicQuant=0,
            cam_v2_pd_role="pa",
            attention_topology="pa",
            attn_ranks_per_dp=2,
        ),
    ).additional_config
    config.engram_config.dp_shared_memory = True
    config.model_config.multimodal_config = None
    config.parallel_config.data_parallel_size = 2
    config.parallel_config.prefill_context_parallel_size = 2
    return config


def test_cam_pa_accepts_two_pcp_stages_without_legacy_flag(pa_config):
    assert v41_dbo.v41_ubatch_error(pa_config) is None


@pytest.mark.parametrize("dbo", [False, True])
def test_cam_pa_honors_legacy_aliases_and_connector_defaults(pa_config, dbo):
    afd = pa_config.additional_config["afd"]
    afd.pop("role")
    afd["afd_connector"] = afd.pop("connector")
    afd.pop("async_dp", None)
    afd["async"] = "true"
    afd["compute_gate_on_attention"] = 1
    extra = afd["connector_extra_config"]
    extra.pop("dynamicQuant")
    extra["attn_ranks_per_dp"] = "2"
    pa_config.parallel_config.enable_dbo = dbo

    assert uses_v41_local_replay(pa_config)
    assert (v41_dbo.v41_ubatch_error(pa_config) is None) is dbo
    validate_npu_model_runner_v2_config(
        pa_config, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize("dbo", [False, True])
@pytest.mark.parametrize(
    "cpu,shared,across",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, True),
    ],
)
def test_pa_pcp_requires_shared_engram(pa_config, dbo, cpu, shared, across):
    pa_config.parallel_config.enable_dbo = dbo
    pa_config.engram_config.cpu_offload = cpu
    pa_config.engram_config.dp_shared_memory = shared
    pa_config.engram_config.embedding_across_dp = across
    assert v41_dbo.v41_ubatch_error(pa_config) is not None
    with pytest.raises(ValueError, match="shared Engram"):
        validate_npu_model_runner_v2_config(
            pa_config, expected_role="attention", device_type="npu"
        )


def test_pa_pcp_rejects_missing_engram_without_dbo(pa_config):
    pa_config.parallel_config.enable_dbo = False
    pa_config.engram_config = None
    with pytest.raises(ValueError, match="shared Engram"):
        validate_npu_model_runner_v2_config(
            pa_config, expected_role="attention", device_type="npu"
        )


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dbo", [False, True])
def test_pa_dp2_pcp1_engram_preflight(pa_config, model_type, shared, dbo):
    parallel = pa_config.parallel_config
    parallel.enable_dbo = dbo
    parallel.num_ubatches = 2 if dbo else 1
    parallel.prefill_context_parallel_size = 1
    parallel.data_parallel_size_local = parallel.data_parallel_size
    afd = pa_config.additional_config["afd"]
    afd["num_attention_ranks"] = parallel.data_parallel_size
    afd["connector_extra_config"]["attn_ranks_per_dp"] = 1
    pa_config.model_config.hf_text_config.model_type = model_type
    pa_config.engram_config.dp_shared_memory = shared
    expectation = (
        nullcontext() if shared else pytest.raises(ValueError, match="shared Engram")
    )
    with expectation:
        validate_npu_model_runner_v2_config(
            pa_config, expected_role="attention", device_type="npu"
        )


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("backend", ["native", "mega_ffn"])
def test_pa_backend_preflight_without_dbo(pa_config, role, backend):
    afd = pa_config.additional_config["afd"]
    afd["afd_connector"] = afd.pop("connector")
    afd["async"] = "true"
    afd.update(role=role, ffn_compute_backend=backend)
    parallel = pa_config.parallel_config
    parallel.enable_dbo = False
    if role == "ffn":
        afd["connector_extra_config"]["cam_v2_pd_role"] = "shared_ffn"
        parallel.data_parallel_size = 4
        parallel.prefill_context_parallel_size = 1
        pa_config.engram_config = None
    expectation = (
        nullcontext()
        if backend == "native"
        else pytest.raises(ValueError, match="requires native FFN")
    )
    with expectation:
        validate_npu_model_runner_v2_config(
            pa_config, expected_role=role, device_type="npu"
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cam_v2_pd_role", "da"),
        ("attention_topology", "mixed"),
        ("attn_ranks_per_dp", 1),
        ("dynamicQuant", 1),
    ],
)
def test_cam_pa_rejects_incompatible_placement(pa_config, field, value):
    pa_config.additional_config["afd"]["connector_extra_config"][field] = value
    assert v41_dbo.v41_ubatch_error(pa_config) is not None


def test_cam_pa_no_dbo_keeps_local_replay(pa_config):
    pa_config.parallel_config.enable_dbo = False
    assert uses_v41_local_replay(pa_config)
    assert v41_dbo.v41_ubatch_error(pa_config) is not None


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
    assert v41_dbo.v41_ubatch_error(config) is None
    afd = config.additional_config["afd"]
    if change == "off":
        config.parallel_config.enable_dbo = False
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
        config.compilation_config.cudagraph_mode = "FULL"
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
    assert v41_dbo.v41_ubatch_error(config) is not None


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
    assert v41_dbo.v41_ubatch_error(target) is None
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
    assert v41_dbo.v41_ubatch_error(dspark) is None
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
        dspark.parallel_config.enable_dbo = False
    elif change == "role":
        dspark.additional_config["afd"]["role"] = "ffn"
    elif change == "quant":
        dspark.additional_config["afd"]["connector_extra_config"]["dynamicQuant"] = "1"
    else:
        dspark.parallel_config.data_parallel_size = 1
    assert v41_dbo.v41_ubatch_error(dspark) is not None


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
    assert v41_dbo.v41_ubatch_error(dspark) is not None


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
            self.pending = pending
            self.loop = SimpleNamespace(
                is_running=lambda: False, is_closed=lambda: False
            )
            self.output_handler = SimpleNamespace(
                get_loop=lambda: self.loop,
                done=lambda: "cancel" in self.events,
                cancel=lambda: self.events.append("cancel"),
            )
            self.output_processor = SimpleNamespace(
                has_unfinished_requests=lambda: self.pending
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
        cancel_task_threadsafe=lambda task: not task.done() and task.cancel(),
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.34.0"))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", module)
    return AsyncLLM


@pytest.mark.parametrize("pending", [False, True])
def test_drain_precedes_cancel_only_for_pending_clients(config, async_llm, pending):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config, pending)
    client.shutdown(timeout=30)
    assert client.events == ([30, "cancel"] if pending else ["cancel", 30])


@pytest.mark.parametrize("timeout", [None, 0])
def test_pending_client_cancels_after_engine_without_positive_timeout(
    config, async_llm, timeout
):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config, pending=True)

    client.shutdown(timeout=timeout)

    assert client.events == [timeout, "cancel"]


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        (TimeoutError, "shutdown timed out"),
        (RuntimeError, "engine exited"),
        (SystemExit, "engine crashed"),
    ],
)
def test_engine_failure_still_cancels_reader_and_preserves_first_error(
    config, async_llm, error_type, message
):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config, pending=True)

    def fail_engine(timeout):
        client.events.append(timeout)
        raise error_type(message)

    def fail_cancel():
        client.events.append("cancel")
        raise RuntimeError("secondary reader failure")

    client.engine_core.shutdown = fail_engine
    client.output_handler.cancel = fail_cancel

    with pytest.raises(error_type, match=message):
        client.shutdown(timeout=30)

    assert client.events == [30, "cancel"]


def test_stopped_reader_loop_cancels_directly_instead_of_scheduling(
    config, async_llm, monkeypatch
):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config, pending=True)
    module = sys.modules["vllm.v1.engine.async_llm"]
    monkeypatch.setattr(
        module,
        "cancel_task_threadsafe",
        lambda task: client.events.append("scheduled"),
    )
    client.output_handler.cancel = lambda: client.events.append("direct")

    client.shutdown(timeout=30)

    assert client.events == [30, "direct"]


def test_closed_reader_loop_needs_no_cancel_schedule(config, async_llm):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config, pending=True)
    client.loop = SimpleNamespace(
        is_running=lambda: False,
        is_closed=lambda: True,
    )

    client.shutdown(timeout=30)

    assert client.events == [30]


def test_shutdown_after_import_teardown_still_releases_reader(
    config, async_llm, monkeypatch
):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config, pending=True)
    # __del__ may run after the import machinery has removed async_llm.
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", None)

    client.shutdown()

    assert client.events == [None, "cancel"]


def test_repeated_shutdown_does_not_cancel_reader_twice(config, async_llm):
    v41_shutdown.install_shutdown(config)
    client = async_llm(config)

    client.shutdown(timeout=30)
    client.shutdown(timeout=30)

    assert client.events == ["cancel", 30, 30]


@pytest.mark.parametrize("role,placement", [("attention", "pa"), ("ffn", "shared_ffn")])
@pytest.mark.parametrize("pending", [False, True])
def test_pa_service_drains_only_pending_clients(
    pa_config, async_llm, pending, role, placement
):
    afd = pa_config.additional_config["afd"]
    afd["role"] = role
    afd["connector_extra_config"]["cam_v2_pd_role"] = placement
    pa_config.parallel_config.enable_dbo = False
    v41_shutdown.install_shutdown(pa_config)
    client = async_llm(pa_config, pending)
    client.shutdown(timeout=60)
    assert client.events == ([60, "cancel"] if pending else ["cancel", 60])


def test_pa_reader_outlives_last_response_but_retires_before_ipc_close(
    pa_config, async_llm
):
    v41_shutdown.install_shutdown(pa_config)
    client = async_llm(pa_config, pending=True)
    scheduled: list[Callable[[], object]] = []
    client.loop = SimpleNamespace(
        is_running=lambda: True,
        call_soon_threadsafe=scheduled.append,
        call_later=lambda delay, cb: scheduled.append(cb),
    )

    def drain(timeout):
        scheduled.pop()()
        client.events.append("final response")
        client.pending = False
        scheduled.pop()()
        client.events.append("close IPC")

    client.engine_core.shutdown = drain
    client.shutdown(timeout=60)
    assert client.events == ["final response", "cancel", "close IPC"]


@pytest.mark.parametrize("enabled", [True, False])
def test_async_cam_retirement_is_independent_of_dbo(
    config, async_llm, monkeypatch, enabled
):
    config.parallel_config.enable_dbo = enabled
    v41_shutdown.install_shutdown(config)
    client = async_llm(config)
    client.shutdown(timeout=30)
    assert client.events == ["cancel", 30]


@pytest.mark.parametrize(
    "other_service", ["no_plugin", "other_connector", "other_model"]
)
def test_mixed_clients_keep_native_shutdown_for_other_services(
    config, async_llm, other_service
):
    v41_shutdown.install_shutdown(config)
    other = deepcopy(config)
    if other_service == "no_plugin":
        other.additional_config = {}
    elif other_service == "other_connector":
        other.additional_config["afd"]["connector"] = "CAMP2pAFDConnector"
    else:
        other.model_config.architecture = "DeepseekV4ForCausalLM"
    client = async_llm(other)
    client.shutdown(timeout=30)
    assert client.events == [30, "cancel"]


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
    assert not enable_decode_graphs(config)
    if change == "off":
        config.compilation_config.cudagraph_mode = "NONE"
    elif change == "no_dbo":
        config.parallel_config.enable_dbo = False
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
    assert not enable_decode_graphs(config)
    assert config.additional_config == before
    assert graph_config.multistream_dsv4_dsa_overlap is not eligible


def test_disabled_graphs_do_not_require_a_runtime(monkeypatch):
    pytest.importorskip("torch")
    from afd_plugin.model_executor.models.npu.v41_decode_graph import (
        enable_decode_graphs,
    )

    assert not enable_decode_graphs(None)


@pytest.mark.parametrize(
    "role,dp,expected",
    [("da", 4, True), ("pa", 4, True), ("da", 8, False), ("da", 3, False)],
)
def test_v2_dbo_uses_group_local_placement(config, role, dp, expected):
    config.parallel_config.data_parallel_size = dp
    afd = config.additional_config["afd"]
    afd.update(num_attention_ranks=8, num_ffn_ranks=8)
    afd["connector_extra_config"].update(
        cam_version="v2",
        cam_v2_pd_role=role,
        attention_topology="mixed",
        num_pa_dps=4,
        attn_ranks_per_dp=1,
        dispatch_dtype="bf16",
    )
    assert (v41_dbo.v41_ubatch_error(config) is None) is expected
    assert afd["num_attention_ranks"] == 8


@pytest.mark.parametrize(
    "role,shared,bounded,accepted",
    [
        ("da", True, False, True),
        ("pa", True, False, True),
        ("pa", False, False, False),
        ("pa", True, True, False),
        ("da", False, False, False),
        ("da", True, True, False),
    ],
)
def test_v2_dspark_dbo_with_offloaded_engram(dspark, role, shared, bounded, accepted):
    dspark.parallel_config.data_parallel_size = 4
    dspark.parallel_config.ubatch_size = 2
    dspark.engram_config.cpu_offload = True
    dspark.engram_config.dp_shared_memory = shared
    dspark.cache_config.swa_bounded_replay = bounded
    afd = dspark.additional_config["afd"]
    afd.update(num_attention_ranks=8, num_ffn_ranks=8)
    afd["connector_extra_config"].update(
        cam_version="v2",
        cam_v2_pd_role=role,
        attention_topology="mixed",
        num_pa_dps=4,
        attn_ranks_per_dp=1,
        dispatch_dtype="bf16",
    )
    assert (v41_dbo.v41_ubatch_error(dspark) is None) is accepted
    assert uses_v41_local_replay(dspark) is accepted
    if accepted:
        validate_npu_model_runner_v2_config(
            dspark, expected_role="attention", device_type="npu"
        )
        dspark.speculative_config.enforce_eager = False
        assert not uses_v41_local_replay(dspark)
        assert v41_dbo.v41_ubatch_error(dspark) is not None


@pytest.mark.parametrize("role", ["da", "pa"])
def test_v2_dspark_dbo_uses_da_local_placement(dspark, role):
    dspark.parallel_config.data_parallel_size = 2
    afd = dspark.additional_config["afd"]
    afd.update(num_attention_ranks=4, num_ffn_ranks=2)
    afd["connector_extra_config"].update(
        cam_v2_pd_role=role, attention_topology="mixed", dispatch_dtype="bf16"
    )
    if role == "pa":
        assert "unsupported speculative layout" in v41_dbo.v41_ubatch_error(dspark)
        return
    assert v41_dbo.v41_ubatch_error(dspark) is None
    validate_npu_model_runner_v2_config(
        dspark, expected_role="attention", device_type="npu"
    )


@pytest.mark.parametrize(
    "role,shared,expected",
    [("da", False, False), ("da", True, True), ("pa", False, False)],
)
@pytest.mark.parametrize("dbo", [True, False])
def test_platform_preserves_explicit_private_engram(
    config, monkeypatch, role, shared, expected, dbo
):
    class Platform:
        @classmethod
        def check_and_update_config(cls, config):
            config.parallel_config.enable_dbo = False
            config.engram_config.dp_shared_memory = True

    monkeypatch.setitem(
        sys.modules, "vllm_ascend.platform", SimpleNamespace(NPUPlatform=Platform)
    )
    config.parallel_config.data_parallel_size = 4
    config.parallel_config.enable_dbo = dbo
    config.parallel_config.ubatch_size = int(dbo)
    config.parallel_config.all2all_backend = "allgather_reducescatter"
    config.engram_config.dp_shared_memory = shared
    afd = config.additional_config["afd"]
    afd.update(num_attention_ranks=8, num_ffn_ranks=8)
    afd["connector_extra_config"].update(
        cam_version="v2",
        cam_v2_pd_role=role,
        attention_topology="mixed",
        num_pa_dps=4,
        attn_ranks_per_dp=1,
        dispatch_dtype="bf16",
    )
    assert ascend_platform.apply_afd_ascend_dbo_config_patch()
    Platform.check_and_update_config(config)
    assert config.engram_config.dp_shared_memory is expected
    assert config.parallel_config.enable_dbo is dbo
    assert uses_private_engram(config) is (not shared)
    assert v41_dbo.uses_private_engram_dbo(config) is (dbo and not shared)


@pytest.mark.parametrize("role", ["pa", "da"])
@pytest.mark.parametrize("shared", [False, True])
def test_mixed_full_model_engram_admission(config, role, shared, monkeypatch):
    """Check both services with the same local DP and the full expert layout."""
    config.parallel_config.data_parallel_size = 2
    config.engram_config.dp_shared_memory = shared
    config.model_config.hf_text_config.num_hidden_layers = 40
    config.model_config.multimodal_config = None
    afd = config.additional_config["afd"]
    afd.update(num_attention_ranks=4, num_ffn_ranks=4)
    afd["connector_extra_config"].update(
        cam_version="v2",
        cam_v2_pd_role=role,
        attention_topology="mixed",
        num_pa_dps=2,
        attn_ranks_per_dp=1,
        dispatch_dtype="bf16",
    )
    assert v41_dbo.v41_ubatch_error(config) is None
    assert uses_v41_local_replay(config) is shared
    validate_npu_model_runner_v2_config(
        config, expected_role="attention", device_type="npu"
    )
    config.parallel_config.num_ubatches = 3
    with pytest.raises(RuntimeError, match="two DBO stages"):
        validate_npu_model_runner_v2_config(
            config, expected_role="attention", device_type="npu"
        )


@pytest.mark.parametrize("role", ["pa", "da"])
def test_shared_engram_revalidation_uses_native_single_batch(config, role, monkeypatch):
    parallel = config.parallel_config
    parallel.data_parallel_size = 2
    parallel.ubatch_size = 2
    config.engram_config.dp_shared_memory = True
    afd = config.additional_config["afd"]
    afd.update(num_attention_ranks=4, num_ffn_ranks=4)
    afd["connector_extra_config"].update(
        cam_version="v2", cam_v2_pd_role=role, attention_topology="mixed", num_pa_dps=2
    )
    calls = []

    class Config:
        parallel_config: SimpleNamespace
        engram_config: SimpleNamespace

        def _afd_original_engram(self):
            calls.append(
                (self.parallel_config.enable_dbo, self.parallel_config.ubatch_size)
            )
            assert self.engram_config.dp_shared_memory
            assert self.parallel_config.data_parallel_size == 2

    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(VllmConfig=Config))
    monkeypatch.setitem(sys.modules, "vllm.config.vllm", SimpleNamespace(logger=None))
    for _ in range(2):
        v41_dbo._resolve_and_verify_engram_config(config)
    assert calls == [(False, 0)] * 2
    assert config.parallel_config is parallel
    assert parallel.enable_dbo and parallel.ubatch_size == 2
    assert config.engram_config.dp_shared_memory

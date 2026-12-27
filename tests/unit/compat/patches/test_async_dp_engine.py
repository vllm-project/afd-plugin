# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# mypy: disable-error-code="attr-defined"

from __future__ import annotations

import importlib
import logging
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest


def _config(
    *,
    connector: str = "CAMAsyncAFDConnector",
    role: str = "attention",
    async_dp: bool = True,
    is_moe: bool = True,
    data_parallel_size: int = 2,
    device_type: str = "npu",
):
    return SimpleNamespace(
        additional_config={
            "afd": {
                "connector": connector,
                "role": role,
                "async": async_dp,
            },
        },
        model_config=SimpleNamespace(is_moe=is_moe, multimodal_config=None),
        parallel_config=SimpleNamespace(
            data_parallel_size=data_parallel_size,
            data_parallel_size_local=data_parallel_size,
            data_parallel_rank=0,
            data_parallel_rank_local=None,
            data_parallel_master_ip="127.0.0.1",
            data_parallel_rpc_port=0,
            local_engines_only=False,
            data_parallel_backend="mp",
            enable_elastic_ep=False,
            _coord_store_port=None,
            numa_bind=False,
        ),
        kv_transfer_config=None,
        needs_dp_coordinator=True,
        cache_config=SimpleNamespace(),
        device_config=SimpleNamespace(device_type=device_type),
        logging_config=None,
        watchdog_config=SimpleNamespace(),
    )


def _install_fake_vllm_engine(monkeypatch: pytest.MonkeyPatch):
    vllm_module = types.ModuleType("vllm")
    vllm_module.__version__ = "0.36.0"
    vllm_v1_module = types.ModuleType("vllm.v1")
    engine_module = types.ModuleType("vllm.v1.engine")
    core_module = types.ModuleType("vllm.v1.engine.core")
    utils_module = types.ModuleType("vllm.v1.engine.utils")
    client_module = types.ModuleType("vllm.v1.engine.core_client")
    serve_module = types.ModuleType("vllm.entrypoints.cli.serve")

    engine_module.EngineCoreRequestType = SimpleNamespace(ADD="ADD", WAKEUP="WAKEUP")

    class EngineCoreProc:
        def __init__(self, *_args, engine_index=0, **_kwargs):
            self.kind = "engine"
            self.engine_index = engine_index
            self.shutdown_called = False
            core_module.last_engine = self

        @staticmethod
        def run_engine_core(*args, dp_rank=0, local_dp_rank=0, **kwargs):
            # As upstream, resolve the engine class when the process starts.
            del local_dp_rank
            config = kwargs["vllm_config"]
            data_parallel = config.parallel_config.data_parallel_size > 1 or dp_rank > 0
            if data_parallel and config.model_config.is_moe:
                engine = core_module.DPEngineCoreProc(*args, **kwargs)
            else:
                engine = core_module.EngineCoreProc(
                    *args, engine_index=dp_rank, **kwargs
                )
            try:
                engine.run_busy_loop()
            finally:
                engine.shutdown()

        def run_busy_loop(self):
            return None

        def shutdown(self):
            self.shutdown_called = True

    class DPEngineCoreProc(EngineCoreProc):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.kind = "dp"

    core_module.EngineCoreProc = EngineCoreProc
    core_module.DPEngineCoreProc = DPEngineCoreProc
    core_module.logger = logging.getLogger("fake-async-dp-engine")
    core_module.last_engine = None

    @dataclass
    class CoreEngineLaunch:
        engine_manager: object | None
        coordinator: object | None
        addresses: object
        tensor_queue: object | None
        watched_frontend_processes: tuple = field(default=())

    class DPCoordinator:
        def __init__(
            self, parallel_config, enable_wave_coordination=True, logging_config=None
        ):
            self.parallel_config = parallel_config
            self.enable_wave_coordination = enable_wave_coordination
            self.logging_config = logging_config
            self.proc = SimpleNamespace(pid=123)

    @contextmanager
    def launch_core_engines(
        vllm_config,
        _executor_class,
        _collect_stats,
        _addresses,
    ):
        yield utils_module.CoreEngineLaunch(
            None,
            utils_module.DPCoordinator(
                vllm_config.parallel_config,
                enable_wave_coordination=True,
            ),
            _addresses,
            None,
        )

    utils_module.CoreEngineLaunch = CoreEngineLaunch
    utils_module.DPCoordinator = DPCoordinator
    utils_module.logger = logging.getLogger("fake-async-dp-utils")
    utils_module.launch_core_engines = launch_core_engines
    client_module.launch_core_engines = launch_core_engines
    serve_module.launch_core_engines = launch_core_engines

    class DPAsyncMPClient:
        async def add_request_async(self, request):
            return None

    client_module.DPAsyncMPClient = DPAsyncMPClient

    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.v1", vllm_v1_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", engine_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core", core_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.utils", utils_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core_client", client_module)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.serve", serve_module)
    return core_module, utils_module, client_module


def _load_patch_module(monkeypatch: pytest.MonkeyPatch):
    _install_fake_vllm_engine(monkeypatch)
    return _import_patch_module()


def _import_patch_module():
    module_name = "afd_plugin.compat.patches.async_dp_engine"
    if module_name in sys.modules:
        return importlib.reload(sys.modules[module_name])
    return importlib.import_module(module_name)


def test_async_dp_attention_uses_regular_engine_core(monkeypatch):
    _load_patch_module(monkeypatch)
    core_module = sys.modules["vllm.v1.engine.core"]

    core_module.EngineCoreProc.run_engine_core(
        vllm_config=_config(),
        dp_rank=1,
    )
    engine = core_module.last_engine

    assert engine.kind == "engine"
    assert engine.engine_index == 1
    assert engine.shutdown_called is True


@pytest.mark.parametrize(
    "dp_size, dp_rank, is_moe",
    [(2, 1, True), (1, 0, True), (2, 1, False)],
)
def test_async_attention_allows_platform_dp_subclasses_during_init(
    monkeypatch, dp_size, dp_rank, is_moe
):
    _load_patch_module(monkeypatch)
    core_module = sys.modules["vllm.v1.engine.core"]
    native_dp = core_module.DPEngineCoreProc
    native_init = core_module.EngineCoreProc.__init__

    def init_with_platform(self, *args, **kwargs):
        # Ascend imports the balance scheduler during config revalidation.
        core_module.BalanceDPEngineCoreProc = types.new_class(
            "BalanceDPEngineCoreProc", (core_module.DPEngineCoreProc,)
        )
        native_init(self, *args, **kwargs)

    monkeypatch.setattr(core_module.EngineCoreProc, "__init__", init_with_platform)
    config = _config(data_parallel_size=dp_size, is_moe=is_moe)
    core_module.EngineCoreProc.run_engine_core(vllm_config=config, dp_rank=dp_rank)

    assert issubclass(core_module.BalanceDPEngineCoreProc, native_dp)


def test_async_dp_engine_patch_preserves_non_async_moe_dp(monkeypatch):
    _load_patch_module(monkeypatch)
    core_module = sys.modules["vllm.v1.engine.core"]

    core_module.EngineCoreProc.run_engine_core(
        vllm_config=_config(connector="CAMP2pAFDConnector", async_dp=False),
        dp_rank=1,
    )
    engine = core_module.last_engine

    assert engine.kind == "dp"


def test_async_dp_engine_patch_preserves_moe_dp_without_afd_config(monkeypatch):
    _load_patch_module(monkeypatch)
    core_module = sys.modules["vllm.v1.engine.core"]
    config = _config()
    config.additional_config = {}

    core_module.EngineCoreProc.run_engine_core(
        vllm_config=config,
        dp_rank=1,
    )
    engine = core_module.last_engine

    assert engine.kind == "dp"


def test_async_dp_engine_patch_rebinds_after_backend_override(monkeypatch):
    patch_module = _load_patch_module(monkeypatch)
    core_module = sys.modules["vllm.v1.engine.core"]

    backend_calls = []
    core_module.EngineCoreProc.run_engine_core = staticmethod(
        lambda **_kwargs: backend_calls.append(True)
    )

    assert patch_module.apply_async_dp_engine_patch() is True
    core_module.EngineCoreProc.run_engine_core(vllm_config=_config(), dp_rank=1)
    assert core_module.last_engine.kind == "engine"
    assert core_module.last_engine.engine_index == 1
    assert core_module.last_engine.shutdown_called is True
    assert backend_calls == []


def test_async_dp_engine_reload_keeps_the_native_functions(monkeypatch):
    """A reload must wrap vLLM's own functions, not the installed wrappers."""
    patch_module = _load_patch_module(monkeypatch)
    native_run = patch_module._native_run_engine_core
    native_launch = patch_module._native_launch_core_engines

    reloaded = _import_patch_module()

    assert reloaded._native_run_engine_core is native_run
    assert reloaded._native_launch_core_engines is native_launch


def test_async_dp_engine_class_is_restored_when_the_engine_fails(monkeypatch):
    patch_module = _load_patch_module(monkeypatch)
    core_module = sys.modules["vllm.v1.engine.core"]
    native_class = core_module.DPEngineCoreProc

    def failing_loop(_self):
        raise RuntimeError("engine failed")

    monkeypatch.setattr(core_module.EngineCoreProc, "run_busy_loop", failing_loop)

    with pytest.raises(RuntimeError, match="engine failed"):
        patch_module.run_engine_core(vllm_config=_config(), dp_rank=1)

    assert core_module.last_engine.shutdown_called is True
    assert core_module.DPEngineCoreProc is native_class


@pytest.mark.parametrize(
    "entrypoint",
    ["vllm.v1.engine.core_client", "vllm.entrypoints.cli.serve"],
)
def test_async_dp_coordinator_disables_wave_coordination(monkeypatch, entrypoint):
    _load_patch_module(monkeypatch)
    entrypoint_module = sys.modules[entrypoint]

    addresses = SimpleNamespace()
    with entrypoint_module.launch_core_engines(
        _config(),
        object,
        False,
        addresses,
    ) as launch:
        assert launch.coordinator.enable_wave_coordination is False
        assert launch.addresses is addresses


def test_non_afd_launch_keeps_upstream_wave_coordination(monkeypatch):
    _load_patch_module(monkeypatch)
    utils_module = sys.modules["vllm.v1.engine.utils"]

    addresses = SimpleNamespace()
    with utils_module.launch_core_engines(
        _config(async_dp=False),
        object,
        False,
        addresses,
    ) as launch:
        assert launch.coordinator.enable_wave_coordination is True


@pytest.mark.parametrize(
    "async_dp, role, wave_coordination",
    [(False, "attention", True), (True, "attention", False), (True, "ffn", True)],
)
def test_launch_selects_wave_coordination_and_restores_the_coordinator(
    monkeypatch, async_dp, role, wave_coordination
):
    patch = _load_patch_module(monkeypatch)
    config = _config(async_dp=async_dp, role=role)
    addresses = SimpleNamespace()
    with patch.launch_core_engines(config, object, False, addresses) as launch:
        assert launch.coordinator.enable_wave_coordination is wave_coordination
        assert launch.addresses is addresses
    assert sys.modules["vllm.v1.engine.utils"].DPCoordinator is type(launch.coordinator)


def test_overlapping_launch_keeps_its_own_wave_coordination(monkeypatch):
    """Only the AFD launch loses waves, during its startup and afterwards.

    Why: the coordinator class is replaced module-wide, so another engine that
    starts in the same process would otherwise get the AFD setting.
    """
    _install_fake_vllm_engine(monkeypatch)
    utils_module = sys.modules["vllm.v1.engine.utils"]
    native_launch = utils_module.launch_core_engines
    native_coordinator = utils_module.DPCoordinator
    other = _config(async_dp=False)
    during = []

    @contextmanager
    def launch_with_an_overlap(config, *args):
        if config is not other:
            with native_launch(other, *args) as launch:
                during.append(launch.coordinator)
        with native_launch(config, *args) as launch:
            yield launch

    utils_module.launch_core_engines = launch_with_an_overlap
    patch = _import_patch_module()

    args = (object, False, SimpleNamespace())
    with patch.launch_core_engines(_config(), *args) as afd:
        assert utils_module.DPCoordinator is native_coordinator
        with patch.launch_core_engines(other, *args) as after:
            assert after.coordinator.enable_wave_coordination is True
        assert afd.coordinator.enable_wave_coordination is False
    assert during[0].enable_wave_coordination is True


def test_launch_error_reaches_the_native_launcher(monkeypatch):
    _install_fake_vllm_engine(monkeypatch)
    utils_module = sys.modules["vllm.v1.engine.utils"]
    seen = []

    @contextmanager
    def native(*_args):
        try:
            yield "launch"
        except RuntimeError as error:
            seen.append(error)
            raise

    utils_module.launch_core_engines = native
    patch = _import_patch_module()

    with (
        pytest.raises(RuntimeError, match="client failed"),
        patch.launch_core_engines(_config(), object, False, SimpleNamespace()),
    ):
        raise RuntimeError("client failed")
    assert len(seen) == 1


@pytest.mark.parametrize("version", ["0.32.0", "0.29.0"])
def test_non_target_vllm_release_keeps_native_engine_bindings(monkeypatch, version):
    core_module, utils_module, client_module = _install_fake_vllm_engine(monkeypatch)
    sys.modules["vllm"].__version__ = version
    native_run_engine_core = core_module.EngineCoreProc.run_engine_core
    native_launch = utils_module.launch_core_engines
    native_add_request = client_module.DPAsyncMPClient.add_request_async

    patch_module = _import_patch_module()

    assert patch_module.apply_async_dp_engine_patch() is False
    assert core_module.EngineCoreProc.run_engine_core is native_run_engine_core
    assert utils_module.launch_core_engines is native_launch
    assert client_module.DPAsyncMPClient.add_request_async is native_add_request


def test_target_vllm_keeps_native_dp_request_admission(monkeypatch):
    _, _, client_module = _install_fake_vllm_engine(monkeypatch)
    native_add_request = client_module.DPAsyncMPClient.add_request_async

    patch = _import_patch_module()

    assert patch.apply_async_dp_engine_patch() is True
    assert client_module.DPAsyncMPClient.add_request_async is native_add_request

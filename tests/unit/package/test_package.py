# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: The plugin entry point registers lazy AFD aliases without replacing
#              vLLM.
# Create: 2026-05-15
# Note: Tests use the general-plugin entry point and the model registry.
# History: 2026-05-15 create
"""The plugin entry point registers lazy AFD aliases without replacing vLLM."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest

import afd_plugin
from afd_plugin.compat import vllm as compat
from afd_plugin.compat.npu.ops import prepare_afd_a3_vendor
from tests.unit.fakes.platform import install_a3_vendors


def test_models_metadata_compat_export(monkeypatch):
    from afd_plugin.model_executor import models

    context = ModuleType("afd_plugin.forward_context")
    metadata_reader = object()
    context.__dict__["get_afd_metadata_from_forward_context"] = metadata_reader
    monkeypatch.setitem(sys.modules, context.__name__, context)

    assert models.get_afd_metadata_from_forward_context is metadata_reader


@pytest.fixture(params=["cuda", "npu", "npu-without-ascend"])
def registration(monkeypatch, request, afd_vendor):
    device_type = "npu" if request.param.startswith("npu") else "cuda"
    ascend_available = request.param != "npu-without-ascend" and device_type == "npu"
    config_map: dict[str, object] = {}
    native = {
        name: object()
        for name in (
            "DeepseekV2ForCausalLM",
            "DeepseekV4ForCausalLM",
            "DeepseekV41ForCausalLM",
            "Qwen3MoeForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
        )
    }
    models = dict(native)
    sent = []

    def register_model(name, path):
        sent.append((name, path))
        models[name] = path

    modules: dict[
        str,
        dict[
            str,
            ModuleSpec
            | list[str]
            | SimpleNamespace
            | Callable[..., None]
            | dict[str, object],
        ],
    ] = {
        "vllm": {"__spec__": ModuleSpec("vllm", loader=None), "__path__": []},
        "vllm.platforms": {
            "current_platform": SimpleNamespace(device_type=device_type)
        },
        "vllm.model_executor": {"__path__": []},
        "vllm.model_executor.models": {
            "__path__": [],
            "ModelRegistry": SimpleNamespace(register_model=register_model),
        },
        "vllm.model_executor.models.config": {"MODELS_CONFIG_MAP": config_map},
        "afd_plugin.model_executor.routing_simulator": {
            "register_afd_balanced_routing_strategy": lambda: None
        },
        "afd_plugin.v1.worker.dbo": {"register_dbo_yield_custom_op": lambda: None},
        "afd_plugin.compat.patches.npu.ascend_config": {
            "apply_afd_ascend_config_patch": lambda: None
        },
    }
    for name in (
        "async_dp_engine",
        "async_dp_forward_context",
        "config_validation",
        "engine_core",
    ):
        modules[f"afd_plugin.compat.patches.{name}"] = {}
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    installed_version = "0.36.0"
    monkeypatch.setattr(compat, "get_installed_vllm_version", lambda: installed_version)
    find_spec = importlib.util.find_spec

    def controlled_find_spec(name, *args, **kwargs):
        if name == "torch_npu":
            return ModuleSpec(name, loader=None) if device_type == "npu" else None
        if name == "vllm_ascend":
            return ModuleSpec(name, loader=None) if ascend_available else None
        return find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", controlled_find_spec)
    monkeypatch.delenv("AFD_FORCE_SPAWN_MULTIPROCESSING", raising=False)
    # A fresh module isolates registration state from test order without
    # asserting or changing the real package's private registration flag.
    spec = importlib.util.spec_from_file_location(
        "afd_registration_test", afd_plugin.__file__
    )
    assert spec is not None and spec.loader is not None
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return SimpleNamespace(
        plugin=plugin,
        models=models,
        native=native,
        sent=sent,
        device=device_type,
        ascend_available=ascend_available,
        config_map=config_map,
    )


def test_register_afd_preserves_native_models_and_is_idempotent(registration):
    deepseek = "afd_plugin.model_executor.models.deepseek_v2:"
    expected = {
        "AFDDeepseekForCausalLM": deepseek + "AFDDeepseekForCausalLM",
        "AFDDeepseekV2ForCausalLM": deepseek + "AFDDeepseekV2ForCausalLM",
        "AFDDeepseekV2RoutedExperts": deepseek + "AFDDeepseekV2RoutedExperts",
        "AFDDeepseekV3ForCausalLM": deepseek + "AFDDeepseekV3ForCausalLM",
        "AFDDeepseekV32ForCausalLM": deepseek + "AFDDeepseekV3ForCausalLM",
        "AFDGlmMoeDsaForCausalLM": (
            deepseek + "AFDGlmMoeDsaForCausalLM"
            if registration.device == "npu"
            else "afd_plugin.model_executor.models.deepseek_v32:AFDGlmMoeDsaForCausalLM"
        ),
        "AFDGlmMoeDsaRoutedExperts": (
            "afd_plugin.model_executor.models.deepseek_v32:AFDGlmMoeDsaRoutedExperts"
        ),
        **(
            {
                "AFDGlmLoopForCausalLM": (
                    "afd_plugin.model_executor.models.npu.glm54_a:AFDGlm54ForCausalLM"
                ),
                "AFDGlm54SyncFFN": (
                    "afd_plugin.model_executor.models.npu.glm54:AFDGlm54SyncFFN"
                ),
                "AFDGlm54MegaFFN": (
                    "afd_plugin.model_executor.models.npu.glm54_mega:AFDGlm54MegaFFN"
                ),
                "AFDGlm54TextOnlyConditionalGeneration": (
                    "afd_plugin.model_executor.models.npu.glm54_a:"
                    "AFDGlm54TextOnlyConditionalGeneration"
                ),
            }
            if registration.device == "npu"
            else {}
        ),
        "AFDDeepseekV4ForCausalLM": (
            "afd_plugin.model_executor.models.npu.deepseek_v4:AFDDeepseekV4ForCausalLM"
            if registration.device == "npu"
            else "afd_plugin.model_executor.models.deepseek_v4:AFDDeepseekV4ForCausalLM"
        ),
        "AFDDeepseekV41ForCausalLM": (
            "afd_plugin.model_executor.models.npu.deepseek_v41:"
            "AFDDeepseekV41ForCausalLM"
            if registration.device == "npu"
            else "afd_plugin.model_executor.models.deepseek_v41:"
            "AFDDeepseekV41ForCausalLM"
        ),
        "AFDDeepseekV41RoutedExperts": (
            "afd_plugin.model_executor.models.deepseek_v41:AFDDeepseekV41RoutedExperts"
        ),
        "AFDDSparkDraftModel": (
            "afd_plugin.model_executor.models.npu.deepseek_v4_dspark:"
            "AFDDSparkDeepseekV4ForCausalLM"
        ),
        "AFDGemma4ForCausalLM": (
            "afd_plugin.model_executor.models.gemma4:AFDGemma4ForCausalLM"
        ),
        "AFDGemma4RoutedExperts": (
            "afd_plugin.model_executor.models.gemma4:AFDGemma4RoutedExperts"
        ),
        "AFDQwen3MoeForCausalLM": (
            "afd_plugin.model_executor.models.qwen3_moe:AFDQwen3MoeForCausalLM"
        ),
        "AFDQwen3MoeRoutedExperts": (
            "afd_plugin.model_executor.models.qwen3_moe:AFDQwen3MoeRoutedExperts"
        ),
        "AFDQwen3_5MoeForConditionalGeneration": (
            "afd_plugin.model_executor.models.qwen3_5:"
            "AFDQwen3_5MoeForConditionalGeneration"
        ),
        "AFDQwen3_5MoeRoutedExperts": (
            "afd_plugin.model_executor.models.qwen3_5:AFDQwen3_5MoeRoutedExperts"
        ),
    }
    registration.plugin.register_afd()
    registration.plugin.register_afd()

    assert registration.models == {**registration.native, **expected}
    # ModelRegistry is the external registration seam; compare requests without
    # requiring the implementation's iteration order.
    assert sorted(registration.sent) == sorted(expected.items())


def test_register_glm_configs_are_npu_only(registration):
    from afd_plugin.compat.patches.npu.glm54_config import (
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        GLM54_CAUSAL_LM_ARCHITECTURE,
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        GLM54_MEGA_FFN_ARCHITECTURE,
        GLM54_SYNC_FFN_ARCHITECTURE,
    )

    expected = (
        {
            GLM54_CAUSAL_LM_ARCHITECTURE,
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
            GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
            GLM54_SYNC_FFN_ARCHITECTURE,
            GLM54_MEGA_FFN_ARCHITECTURE,
        }
        if registration.device == "npu"
        else set()
    )

    registration.plugin.register_afd()

    assert set(registration.config_map) == expected


def test_register_afd_accepts_active_backend_pin(registration, recwarn):
    registration.plugin.register_afd()

    assert not recwarn.list


@pytest.mark.parametrize("registration", ["npu"], indirect=True)
def test_register_publishes_a5_vendor_before_runtime_setup(
    registration, monkeypatch, afd_vendor
):
    library = afd_vendor / "op_api/lib/libafd_cust_opapi.so"
    library.parent.mkdir(parents=True)
    library.touch()
    # A stale generic library must not activate the A3 path on an A5 install.
    library.with_name("libcust_opapi.so").touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/native/lib")
    monkeypatch.delenv("AFD_CUST_OPAPI_LIB_PATH", raising=False)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/native/vendor")
    observed = []

    def check_version(*, strict):
        observed.append(
            (
                os.environ.get("AFD_CUST_OPAPI_LIB_PATH"),
                os.environ["ASCEND_CUSTOM_OPP_PATH"],
            )
        )

    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.vllm"],
        "assert_vllm_version_supported",
        check_version,
    )
    registration.plugin.register_afd()
    assert observed == [
        (str(library), os.pathsep.join(("/native/vendor", str(afd_vendor))))
    ]

    monkeypatch.setenv("VLLM_PLUGINS", "ascend,afd_ascend_ops")
    registration.plugin.register_afd_ascend_ops()
    assert os.environ["AFD_CUST_OPAPI_LIB_PATH"] == str(library)
    assert os.environ["LD_LIBRARY_PATH"] == "/native/lib"


@pytest.mark.parametrize("registration", ["npu"], indirect=True)
def test_a3_discovery_preserves_native_override(registration, monkeypatch, afd_vendor):
    native = install_a3_vendors(monkeypatch, afd_vendor)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    registration.plugin.register_afd()
    registration.plugin.register_afd_ascend_ops()
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) == [
        "/override",
        native,
    ]


@pytest.mark.parametrize("registration", ["npu"], indirect=True)
@pytest.mark.parametrize("active", [False, True])
def test_a3_child_restores_only_configured_vendor_order(
    registration, monkeypatch, afd_vendor, active
):
    native = install_a3_vendors(monkeypatch, afd_vendor)
    if active:
        prepare_afd_a3_vendor()
    # FlashInfer can register again while Python starts the spawned worker.
    inherited = ["/flashinfer", native, str(afd_vendor)]
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", os.pathsep.join(inherited))
    monkeypatch.setattr(registration.plugin.multiprocessing, "parent_process", object)
    registration.plugin.register_afd()
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) == (
        [native, str(afd_vendor), "/flashinfer", "/override", "/old" + native]
        if active
        else inherited
    )


@pytest.mark.parametrize("registration", ["npu"], indirect=True)
def test_a3_prefill_orders_vendors_without_afd_models(
    registration, monkeypatch, afd_vendor
):
    native = install_a3_vendors(monkeypatch, afd_vendor)
    monkeypatch.setenv("VLLM_PLUGINS", "ascend,ascend_kv_connector,afd_ascend_ops")
    registration.plugin.register_afd_ascend_ops()
    assert registration.models == registration.native
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) == [
        native,
        str(afd_vendor),
        "/flashinfer",
        "/override",
        "/old" + native,
    ]


def test_entry_point_is_registered():
    """The installed distribution has to expose the vLLM plugin entry point.

    Importing the package from a source tree does not register installation
    metadata, so the entry point can only be checked on an installed build.
    """
    try:
        distribution = importlib.metadata.distribution("vllm-afd-plugin")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("the plugin is not installed in this environment")
    registered = {
        entry_point.name: entry_point.value
        for entry_point in distribution.entry_points
        if entry_point.group == "vllm.general_plugins"
    }
    assert registered["afd"] == "afd_plugin:register_afd"
    assert registered["afd_ascend_ops"] == "afd_plugin:register_afd_ascend_ops"

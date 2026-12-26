#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Target-zone import, config-map, and registry smoke for GLM-5.4 stage 1.

This intentionally stops before model construction or checkpoint loading.
Run it only on the fixed GLM target stack with the pinned AFD commit.
"""

from __future__ import annotations

import importlib.metadata as metadata
import traceback
from types import SimpleNamespace


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception as exc:  # pragma: no cover - target environment probe
        return f"MISSING({exc})"


def _stage(name: str, fn) -> bool:
    try:
        value = fn()
    except Exception as exc:
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return False
    print(f"PASS {name}: {value}")
    return True


def _probe_environment():
    import torch
    import torch_npu
    import vllm
    import vllm_ascend

    from vllm.platforms import current_platform

    print(
        "ENV "
        f"vllm={_version('vllm')} "
        f"vllm_ascend={_version('vllm-ascend')} "
        f"afd_plugin={_version('vllm-afd-plugin')} "
        f"torch={_version('torch')} "
        f"torch_npu={_version('torch-npu')}"
    )
    print(
        "PATH "
        f"vllm={vllm.__file__} "
        f"vllm_ascend={vllm_ascend.__file__} "
        f"torch={torch.__version__} "
        f"torch_npu={torch_npu.__version__} "
        f"device_type={current_platform.device_type}"
    )
    return current_platform.device_type


def _probe_imports():
    import afd_plugin  # noqa: F401
    from afd_plugin.compat.patches.npu import glm54_config  # noqa: F401
    from afd_plugin.model_executor.models.npu import glm54, glm54_a  # noqa: F401

    return (
        f"afd_plugin={afd_plugin.__file__}; "
        f"glm54={glm54.__file__}; "
        f"glm54_a={glm54_a.__file__}"
    )


def _probe_registration():
    from afd_plugin import register_afd

    register_afd()
    return "register_afd completed"


def _probe_config_map():
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from afd_plugin.compat.patches.npu.glm54_config import (
        AFDGlm54ModelConfig,
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        GLM54_CAUSAL_LM_ARCHITECTURE,
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        GLM54_MEGA_FFN_ARCHITECTURE,
        GLM54_SYNC_FFN_ARCHITECTURE,
    )

    architectures = (
        GLM54_CAUSAL_LM_ARCHITECTURE,
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        GLM54_SYNC_FFN_ARCHITECTURE,
        GLM54_MEGA_FFN_ARCHITECTURE,
    )
    missing = [
        architecture
        for architecture in architectures
        if MODELS_CONFIG_MAP.get(architecture) is not AFDGlm54ModelConfig
    ]
    if missing:
        raise AssertionError(f"missing GLM config hooks: {missing}")
    return f"{len(architectures)} GLM config hooks installed"


def _probe_registry_classes():
    from vllm.model_executor.models import ModelRegistry

    from afd_plugin import _GLM54_MODEL_REGISTRATIONS

    resolved = {}
    for alias in sorted(_GLM54_MODEL_REGISTRATIONS):
        model = ModelRegistry.models.get(alias)
        if model is None:
            raise AssertionError(f"missing model registration: {alias}")
        model_cls = model.load_model_cls()
        resolved[alias] = f"{model_cls.__module__}.{model_cls.__qualname__}"
    return resolved


def _probe_admission_helper():
    from afd_plugin.compat.patches.npu.glm54_config import (
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        GLM54_MEGA_FFN_ARCHITECTURE,
        GLM54_SYNC_FFN_ARCHITECTURE,
    )
    from afd_plugin.model_executor.models.model_utils import (
        has_afd_model_registration,
    )

    def accepted(architecture: str) -> bool:
        return has_afd_model_registration(
            SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[architecture])
            )
        )

    if not accepted(GLM54_AFD_CAUSAL_LM_ARCHITECTURE):
        raise AssertionError("A alias is not admitted")
    if not accepted(GLM54_SYNC_FFN_ARCHITECTURE):
        raise AssertionError("F alias is not admitted")
    if accepted(GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE):
        raise AssertionError("unimplemented conditional alias is admitted")
    if accepted(GLM54_MEGA_FFN_ARCHITECTURE):
        raise AssertionError("unimplemented Mega alias is admitted")
    return "F/A admitted; conditional/Mega rejected"


def main() -> int:
    stages = (
        ("environment", _probe_environment),
        ("imports", _probe_imports),
        ("registration", _probe_registration),
        ("config_map", _probe_config_map),
        ("registry_classes", _probe_registry_classes),
        ("admission_helper", _probe_admission_helper),
    )
    for name, probe in stages:
        if not _stage(name, probe):
            print(
                "RESULT: "
                f"task=glm54-stage1-import-smoke "
                f"stage={name} status=FAIL"
            )
            return 1
    print(
        "RESULT: "
        f"task=glm54-stage1-import-smoke stage=all status=PASS"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

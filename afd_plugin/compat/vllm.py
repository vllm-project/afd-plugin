# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Version gates for the CUDA snapshot and the pinned Ascend runtime."""

from __future__ import annotations

import re
import warnings
from importlib.metadata import PackageNotFoundError, version
from typing import Final

TARGET_VLLM_VERSION: Final = "0.36.0rc1.dev564+gfc6955592"
ASCEND_VLLM_VERSION: Final = "0.34.0"
SUPPORTED_VLLM_VERSIONS: Final = (TARGET_VLLM_VERSION, ASCEND_VLLM_VERSION)


def get_installed_vllm_version() -> str | None:
    try:
        return version("vllm")
    except PackageNotFoundError:
        return None


def is_vllm_version_supported(
    installed_version: str | None = None, *, device_type: str = "cuda"
) -> bool:
    if installed_version is None:
        installed_version = get_installed_vllm_version()
    if installed_version is None:
        return False
    if device_type == "npu":
        # Ascend development builds retain the release prefix.
        return (
            re.match(rf"^{re.escape(ASCEND_VLLM_VERSION)}(?!\d)", installed_version)
            is not None
        )

    # CUDA wheels and source builds may append a platform suffix to the
    # setuptools-scm local version. A different main commit is not compatible.
    return (
        re.fullmatch(
            rf"{re.escape(TARGET_VLLM_VERSION)}(?:\.(?:cu\d+|cpu|precompiled))?",
            installed_version,
        )
        is not None
    )


def assert_vllm_version_supported(
    *, strict: bool = True, device_type: str = "cuda"
) -> None:
    installed_version = get_installed_vllm_version()
    if is_vllm_version_supported(installed_version, device_type=device_type):
        return

    target = ASCEND_VLLM_VERSION if device_type == "npu" else TARGET_VLLM_VERSION
    message = (
        f"AFD plugin currently supports exactly vLLM {target} on {device_type}; "
        f"installed vLLM version is {installed_version or 'not installed'}"
    )
    if strict:
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def is_ascend_vllm_version() -> bool:
    """Select the 0.34 API in shared model constructors and Ascend patches."""
    import vllm

    return is_vllm_version_supported(vllm.__version__, device_type="npu")


def is_target_vllm_compatible(*, allow_missing: bool = True) -> bool:
    """Allow shared patches only on the matching backend and vLLM revision."""
    try:
        import vllm

        version_value = vllm.__version__
    except (AttributeError, ImportError):
        return allow_missing

    from vllm.platforms import current_platform

    return is_vllm_version_supported(
        version_value, device_type=current_platform.device_type
    )


__all__ = [
    "ASCEND_VLLM_VERSION",
    "SUPPORTED_VLLM_VERSIONS",
    "TARGET_VLLM_VERSION",
    "assert_vllm_version_supported",
    "get_installed_vllm_version",
    "is_ascend_vllm_version",
    "is_target_vllm_compatible",
    "is_vllm_version_supported",
]

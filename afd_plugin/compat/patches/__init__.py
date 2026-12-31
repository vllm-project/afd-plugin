# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Isolated monkey-patch namespace.

Patches in this package must remain idempotent, version-aware, documented, and
covered by CPU-safe tests whenever possible.
"""

__all__: list[str] = []


def load_recovery_plugins_in_child() -> None:
    """Install the recovery constructor before the spawned EngineCore enters it.

    The pinned native constructor loads general plugins inside __init__. At
    that point replacing __init__ no longer affects this engine. vLLM's loader
    is process-local and idempotent, including on fork.
    """
    from vllm import envs

    if "afd_recovery" in (envs.VLLM_PLUGINS or ()):
        from vllm.plugins import load_general_plugins

        load_general_plugins()


def __getattr__(name: str):
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

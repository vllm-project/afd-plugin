# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Resolve CAMP2P model dimensions across text and multimodal configurations.

The connector needs three numbers from the model config: hidden size, routed
experts per token, and the routed-expert count. Checkpoint families name these
fields differently (DeepSeek uses ``n_routed_experts``; MiniMax-M3 uses
``num_local_experts``), and multimodal checkpoints keep the text fields on
``hf_text_config``. This module keeps that resolution in one place so the
connector does not require renamed checkpoint fields.
"""

from __future__ import annotations

from typing import Any


def text_config(model_config: Any) -> Any:
    """Return the text config carrying the model dimensions.

    Multimodal models expose ``hf_text_config``; text models expose the fields
    directly on ``hf_config``.
    """

    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is not None:
        return hf_text_config
    return model_config.hf_config


def required_int(config: Any, *names: str) -> int:
    """Return the first configured integer among ``names``.

    Raises ``ValueError`` listing every accepted field when none is present so a
    missing native field stays visible instead of falling back to zero.
    """

    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    joined = ", ".join(names)
    raise ValueError(
        f"CAMP2P requires one of {joined} on the model config; none is set",
    )

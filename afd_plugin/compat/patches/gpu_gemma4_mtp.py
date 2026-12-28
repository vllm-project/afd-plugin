# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Gemma 4 MTP assistant on an AFD Attention role.

vLLM's Gemma 4 speculator builds the assistant's config as a copy of the
target's. AFD roles always run with expert parallelism and the assistant has
no experts, so vLLM's config check rejects that copy. The binding is limited
to one speculator instance during AFD Attention's model loading and removed on
exit.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from types import MethodType

from vllm.config import VllmConfig, replace
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator


# Patch reason: the native method copies the target's parallel config, and
# vLLM rejects expert parallelism for a model without experts ("Number of
# experts in the model must be greater than 0").
# Patch functionality: the assistant's config gets the target's parallel config
# with expert parallelism off, as vLLM's own draft parallel config has it for
# dense drafts (SpeculativeConfig.create_draft_parallel_config).
# Signature: matches Gemma4Speculator._create_draft_vllm_config at the pinned
# commit.
# Upstream: vllm/v1/worker/gpu/spec_decode/gemma4/speculator.py,
# Gemma4Speculator._create_draft_vllm_config;
# 770a0d5eab903ce8c34f7fd24334cb190dabae94 (vLLM 0.36.0).
# Removal tracking: fixed upstream in vllm-project/vllm#56936 (merged
# 2026-12-18, but not in vLLM 0.36.0), which deletes this method; delete this
# module and its load_model hook when the pinned vLLM contains it.
def _create_draft_vllm_config(self) -> VllmConfig:
    """Preserve the target's forced TRITON_ATTN backend for draft layers.

    Gemma4 forces TRITON_ATTN due to heterogeneous head dimensions
    (head_dim=256 sliding, global_head_dim=512 full). The base class
    resets attention_config.backend to None for draft models, causing
    sliding layers to fall back to FLASH_ATTN which cannot handle
    KV-shared cache. Override to carry the target's backend through.
    """
    draft_model_config = self.speculative_config.draft_model_config
    draft_vllm_config = self.speculative_config.apply_draft_eplb_overrides(
        self.vllm_config
    )
    # ### PATCH START: the assistant has no experts.
    # A plain copy: vLLM's replace() would re-run the parallel config's own
    # setup, which re-derives the DP rank and takes a DP port.
    draft_parallel_config = copy(draft_vllm_config.parallel_config)
    draft_parallel_config.enable_expert_parallel = False
    draft_vllm_config = replace(
        draft_vllm_config,
        model_config=draft_model_config,
        parallel_config=draft_parallel_config,
    )
    # ### PATCH END: the assistant has no experts.
    target_backend = self.vllm_config.attention_config.backend
    if target_backend is not None:
        draft_vllm_config = replace(
            draft_vllm_config,
            attention_config=replace(
                draft_vllm_config.attention_config,
                backend=target_backend,
            ),
        )
    return draft_vllm_config


@contextmanager
def use_gemma4_assistant_config(speculator: Gemma4Speculator) -> Iterator[None]:
    """Scope the assistant's config to one AFD Attention model load."""
    speculator._create_draft_vllm_config = MethodType(
        _create_draft_vllm_config, speculator
    )
    try:
        yield
    finally:
        del speculator._create_draft_vllm_config


__all__ = ["use_gemma4_assistant_config"]

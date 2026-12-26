# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 DSpark drafter on an AFD Attention role.

vLLM's DSpark speculator loads V4.1's drafter (the ``mtp.*`` stages of the
target checkpoint) with the target's parallel settings. On an AFD Attention
rank that would shard the drafter's experts over the Attention DP group, and
vLLM's EP weight filter, which sizes every expert load by the target's 384
experts, would skip the drafter's own experts (128 per stage) on most ranks.
The binding is limited to one speculator instance during AFD Attention's model
loading and removed on exit.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from types import MethodType

import torch
from vllm.config import get_current_vllm_config, set_current_vllm_config
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

from afd_plugin.model_executor.models.deepseek_v41 import use_local_drafter_experts


# Patch reason: the native method loads V4.1's drafter with the target's
# expert parallelism and EP weight filter. On AFD Attention the drafter would
# exchange tokens with the other Attention ranks at every draft step, and the
# filter, which takes its expert count from the target's config (384), would
# skip the drafter experts (ids 0-127) that every rank but the first needs.
# Patch functionality: the drafter's experts are built whole on this rank, with
# tensor, data and context parallel sizes of 1 (use_local_drafter_experts), and
# its weights load with the EP weight filter off.
# Signature: matches DSparkSpeculator.load_draft_model at the pinned commit.
# Upstream: vllm/v1/worker/gpu/spec_decode/dspark/speculator.py,
# DSparkSpeculator.load_draft_model; 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
# (vLLM 0.34.0).
# Removal plan: remove both parts together, once vLLM can load a drafter
# without the target's expert parallelism; nothing upstream offers that yet.
# vllm#70841 reports the filter's wrong expert count, but its open fixes
# (vllm#66045, vllm#72728) would still keep only this rank's share of the
# drafter's experts, so the filter stays off here after they land.
def _load_draft_model(
    self,
    target_model: torch.nn.Module,
    target_attn_layer_names: set[str],
) -> torch.nn.Module:
    # ### PATCH START: the drafter's experts whole on this Attention rank.
    # vLLM's weight loader reads the current config, the target's. A plain
    # copy: vLLM's replace() would re-run the configs' own setup.
    loader_config = copy(get_current_vllm_config())
    loader_config.parallel_config = copy(loader_config.parallel_config)
    loader_config.parallel_config.enable_ep_weight_filter = False
    with use_local_drafter_experts(), set_current_vllm_config(loader_config):
        model = load_dspark_model(target_model, self.vllm_config)
    # ### PATCH END: the drafter's experts whole on this Attention rank.
    # Reduced draft vocab: probabilistic rejection sampling indexes draft
    # logits by target id, so precompute the draft->target column map and a
    # scratch buffer to scatter logits into target vocab before sampling.
    if self.use_draft_logits and model.draft_id_to_target_id is not None:
        d2t = model.draft_id_to_target_id
        self._d2t_scatter_index = torch.arange(d2t.shape[0], device=d2t.device) + d2t
        # -inf once; the per-step scatter overwrites the draft->target
        # columns. Kept separate from draft_logits to avoid aliasing.
        self._draft_scatter_buf = torch.full(
            (self.max_num_reqs, self.vocab_size),
            float("-inf"),
            dtype=self.draft_logits_spec(self.vllm_config)[0],
            device=self.device,
        )
    self.use_confidence_head = (
        self.enable_adaptive_verification and model.model.confidence_head is not None
    )
    if self.use_confidence_head:
        # The acceptance estimator is not needed when a trained confidence head
        # is available.
        self.use_acceptance_estimator = False
    return model


@contextmanager
def use_v41_dspark_drafter(speculator: DSparkSpeculator) -> Iterator[None]:
    """Scope the drafter's load to one AFD Attention model load."""
    speculator.load_draft_model = MethodType(_load_draft_model, speculator)
    try:
        yield
    finally:
        del speculator.load_draft_model


__all__ = ["use_v41_dspark_drafter"]

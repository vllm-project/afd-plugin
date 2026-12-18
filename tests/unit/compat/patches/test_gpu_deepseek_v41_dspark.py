# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1's DSpark drafter load on AFD Attention: whole experts, no EP filter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from torch import nn  # noqa: E402
from vllm.config import (  # noqa: E402
    LoadConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.layers import fused_moe  # noqa: E402
from vllm.model_executor.model_loader.default_loader import (  # noqa: E402
    DefaultModelLoader,
)

from afd_plugin.compat.patches import gpu_deepseek_v41_dspark as patch  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v41 as adapter  # noqa: E402
from tests.unit.fakes.vllm_config import attention_moe_vllm_config  # noqa: E402

# deepseek-ai/DeepSeek-V4.1-Flash: the drafter's model config reports the
# target's 384 routed experts; each drafter stage has its own 128 (ids 0-127).
TARGET_EXPERTS = 384
DRAFTER_EXPERTS = 128
# In rank 0's half of either count, so rank 1's filter skips it.
DRAFTER_EXPERT = 10


@pytest.fixture
def attention_rank_1(monkeypatch: pytest.MonkeyPatch):
    """AFD Attention's config on DP rank 1 of 2: expert parallelism and the EP
    weight filter on, as the V4.1 recipes run it."""
    monkeypatch.setattr(
        parallel_state, "_DP", SimpleNamespace(world_size=2, rank_in_group=1)
    )
    config = attention_moe_vllm_config()
    parallel = config.parallel_config
    parallel.data_parallel_size = 2
    parallel.enable_expert_parallel = True
    parallel.enable_ep_weight_filter = True
    return config


def _expert_ids_the_loader_keeps(
    counted_experts: int = TARGET_EXPERTS,
) -> set[int] | None:
    """The experts vLLM's weight loader reads for the drafter (None: all)."""
    loader = DefaultModelLoader(LoadConfig())
    loader._init_ep_weight_filter(
        nn.Module(),
        SimpleNamespace(is_moe=True, get_num_experts=lambda: counted_experts),
    )
    return loader.local_expert_ids


@pytest.mark.parametrize(
    "counted_experts",
    [TARGET_EXPERTS, DRAFTER_EXPERTS],
    ids=["target-count", "drafter-count"],
)
def test_ep_weight_filter_skips_experts_the_whole_drafter_needs(
    attention_rank_1, counted_experts
):
    """With the EP weight filter on, vLLM's loader keeps only rank 1's share of
    the experts it counts: the target's 384 in vLLM 0.34, or the drafter's own
    128 with the open fixes vllm#66045 and vllm#72728.

    Why: this is the upstream behavior the patch works around. Counting the
    drafter's experts does not end it, because the rank holds all of them.
    """
    with set_current_vllm_config(attention_rank_1):
        kept = _expert_ids_the_loader_keeps(counted_experts)

    assert kept is not None
    assert DRAFTER_EXPERT not in kept


def test_drafter_loads_whole_without_the_ep_weight_filter(
    attention_rank_1, monkeypatch: pytest.MonkeyPatch
):
    """Inside the patched load, vLLM's loader reads every expert and V4's
    factory builds local experts; the target's config and vLLM's factory are
    back afterwards.

    Why: every Attention rank runs the whole drafter, so it needs all of the
    drafter's experts, without sharding them over the Attention DP group.
    """
    seen: dict[str, object] = {}
    drafter = SimpleNamespace(
        draft_id_to_target_id=None, model=SimpleNamespace(confidence_head=None)
    )

    def load_dspark_model(target_model, vllm_config):
        seen["kept"] = _expert_ids_the_loader_keeps()
        seen["local"] = (
            adapter.v4_native.FusedMoEFactory is not fused_moe.FusedMoEFactory
        )
        return drafter

    monkeypatch.setattr(patch, "load_dspark_model", load_dspark_model)
    speculator = SimpleNamespace(
        vllm_config=attention_rank_1,
        use_draft_logits=False,
        enable_adaptive_verification=False,
    )

    with set_current_vllm_config(attention_rank_1):
        model = patch._load_draft_model(speculator, nn.Identity(), set())
        assert get_current_vllm_config() is attention_rank_1

    assert model is drafter
    assert seen == {"kept": None, "local": True}
    assert attention_rank_1.parallel_config.enable_ep_weight_filter
    assert adapter.v4_native.FusedMoEFactory is fused_moe.FusedMoEFactory

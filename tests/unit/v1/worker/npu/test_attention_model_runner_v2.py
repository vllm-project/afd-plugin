# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Target and draft contexts publish independent AFD transaction metadata."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from vllm.v1.worker.dp_utils import should_skip_dp_coordination  # noqa: E402
from vllm.v1.worker.ubatch_utils import UBatchSlice  # noqa: E402

from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (  # noqa: E402
    AFDNPUAttentionModelRunnerV2,
    NPUModelRunnerV2,
    _use_afd_fullgraph_replay_hook,
)
from tests.unit.fakes.vllm_config import npu_vllm_config  # noqa: E402


@pytest.fixture
def metadata_runner():
    runner = object.__new__(AFDNPUAttentionModelRunnerV2)
    runner.vllm_config = npu_vllm_config()
    runner.vllm_config.kv_transfer_config = None
    runner.connector = SimpleNamespace(control_plane=None)
    runner._afd_pending_metadata = None
    runner._afd_suppress_metadata_send = False
    runner._afd_transaction_counter = 0
    runner._is_warmup = runner._afd_is_profile = False
    return runner


@pytest.mark.parametrize(
    "model_type,method,initialized,expected",
    [
        ("deepseek_v41_text", "dspark", False, ["load", "release", "connect"]),
        ("deepseek_v41", "dspark", False, ["load", "release", "connect"]),
        ("deepseek_v41", None, False, ["load", "connect"]),
        ("deepseek_v4", "dspark", False, ["load", "connect"]),
        ("deepseek_v41", "dspark", True, ["load"]),
    ],
)
def test_release_draft_loading_cache_before_cam(
    metadata_runner, monkeypatch, model_type, method, initialized, expected
):
    import torch

    calls = []
    monkeypatch.setattr(NPUModelRunnerV2, "load_model", lambda *_: calls.append("load"))
    monkeypatch.setattr(torch.npu, "empty_cache", lambda: calls.append("release"))
    runner = metadata_runner
    runner.speculative_config = (
        SimpleNamespace(use_dspark=lambda: method == "dspark") if method else None
    )
    runner.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type=model_type)
    )
    runner.connector = SimpleNamespace(
        is_initialized=initialized, init_afd_connector=lambda: calls.append("connect")
    )
    runner.load_model()
    assert calls == expected


def _context(num_tokens):
    return SimpleNamespace(
        batch_descriptor=SimpleNamespace(num_tokens=num_tokens),
        attn_metadata={},
        additional_kwargs={},
        ubatch_slices=None,
    )


@pytest.mark.parametrize("fail_draft", [False, True])
def test_draft_uses_own_batch_and_restores_target_transaction(
    metadata_runner, fail_draft
):
    target = _context(12)
    metadata_runner.install_afd_metadata_on_forward_context(target)
    target_metadata = target.additional_kwargs["afd_metadata"]
    draft = _context(10)
    expected = (
        pytest.raises(RuntimeError, match="proposal failed")
        if fail_draft
        else nullcontext()
    )
    with expected, metadata_runner._afd_draft_context(False, False):
        assert should_skip_dp_coordination()
        metadata_runner.install_afd_metadata_on_forward_context(draft)
        if fail_draft:
            raise RuntimeError("proposal failed")
    draft_metadata = draft.additional_kwargs["afd_metadata"]
    assert not should_skip_dp_coordination()
    assert draft_metadata.tokens_lens == [10]
    assert target_metadata.tokens_lens == [12]
    assert draft_metadata.transaction_id != target_metadata.transaction_id
    following_target = _context(12)
    metadata_runner.install_afd_metadata_on_forward_context(following_target)
    assert (
        following_target.additional_kwargs["afd_metadata"].transaction_id
        == target_metadata.transaction_id
    )


@pytest.mark.parametrize(
    "unpadded_tokens,expected",
    [([4, 1], [4, 1]), ([3, 0], [3, 0])],
)
def test_fullgraph_replay_publishes_unpadded_cam_valid_tokens(
    unpadded_tokens, expected
):
    published = []
    replay_calls = []

    class GraphManager:
        def run_fullgraph(self, _desc):
            raise AssertionError("multi-ubatch replay must use the ubatch runner")

    class Session:
        def set_graph_valid_tokens_per_stage(self, counts):
            published.append(list(counts))

    class UBatchRunner:
        def run_fullgraph(self, _manager, desc):
            replay_calls.append(desc)
            return "replayed"

    runner = object.__new__(AFDNPUAttentionModelRunnerV2)
    runner.cudagraph_manager = GraphManager()
    runner.ubatch_runner = UBatchRunner()
    runner.ubatch_runner._prepared_state = SimpleNamespace(
        slices=[
            UBatchSlice(slice(0, 2), slice(0, 4)),
            UBatchSlice(slice(1, 3), slice(4, 8)),
        ]
    )
    runner._afd_pending_metadata = SimpleNamespace(
        tokens_unpadded_lens=unpadded_tokens
    )
    runner.connector = SimpleNamespace(_session=Session())
    desc = SimpleNamespace(num_ubatches=2, num_tokens=8)

    with _use_afd_fullgraph_replay_hook(runner, sum(unpadded_tokens)):
        assert runner.cudagraph_manager.run_fullgraph(desc) == "replayed"

    assert published == [expected]
    assert replay_calls == [desc]


def test_fullgraph_replay_rejects_missing_unpadded_cam_extent():
    class GraphManager:
        def run_fullgraph(self, _desc):
            raise AssertionError("missing metadata must fail before replay")

    class Session:
        def set_graph_valid_tokens_per_stage(self, _counts):
            raise AssertionError("missing metadata must not reuse padded slices")

    runner = object.__new__(AFDNPUAttentionModelRunnerV2)
    runner.cudagraph_manager = GraphManager()
    runner.ubatch_runner = SimpleNamespace(
        _prepared_state=SimpleNamespace(slices=[object(), object()])
    )
    runner._afd_pending_metadata = None
    runner.connector = SimpleNamespace(_session=Session())

    with (
        _use_afd_fullgraph_replay_hook(runner, 5),
        pytest.raises(RuntimeError, match="one unpadded token count"),
    ):
        runner.cudagraph_manager.run_fullgraph(
            SimpleNamespace(num_ubatches=2, num_tokens=8)
        )

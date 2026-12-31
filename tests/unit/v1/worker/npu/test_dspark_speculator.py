# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Draft graph scopes preserve independent AFD batches and native preparation."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.v1.worker.gpu.cudagraph_utils import (  # noqa: E402
    AttentionState,
    BatchExecutionDescriptor,
)
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils  # noqa: E402

from afd_plugin.connectors.npu.async_cam_runtime.async_cam_session import (  # noqa: E402
    CAMReceiverStoppedError,
    PushCAMSession,
)
from afd_plugin.v1.worker.npu import dspark_speculator  # noqa: E402
from tests.unit.fakes.npu_attention import (  # noqa: E402
    DraftGraphManager,
    forward_context,
    metadata_runner,
)


@pytest.mark.parametrize("match", [True, False])
def test_v41_draft_sharing_bounds_comparison_workspace(monkeypatch, match):
    spec = dspark_speculator.AFDDSparkSpeculator
    worker = spec.__new__(spec)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v41_text")
        )
    )
    target = SimpleNamespace(weight=torch.zeros(9, 4))
    draft = SimpleNamespace(weight=target.weight.clone())
    if not match:
        draft.weight[-1, -1] = 1
    owner = SimpleNamespace(has_own_embed_tokens=True)
    original = eagle_utils._should_share
    equal = torch.equal
    sizes = []

    def compare(a, b):
        sizes.append(a.numel())
        return equal(a, b)

    def load(self, model, names):
        check = eagle_utils._should_share
        assert check(owner, "has_own_embed_tokens", draft, target) is match
        assert not check(owner, "has_own_embed_tokens", None, target)
        assert check(owner, "has_own_lm_head", None, None)
        raise RuntimeError("load interrupted")

    monkeypatch.setattr(torch, "equal", compare)
    monkeypatch.setattr(dspark_speculator, "_COMPARE_BYTES", 64, raising=False)
    monkeypatch.setattr(
        dspark_speculator.AscendDSparkSpeculator, "load_draft_model", load
    )
    with pytest.raises(RuntimeError, match="load interrupted"):
        worker.load_draft_model(target, set())
    assert eagle_utils._should_share is original
    assert max(sizes) <= 16 and sum(sizes) == target.weight.numel()


def test_cancelled_draft_propagates_pending_output_copy_failure():
    runner = metadata_runner()

    def copy_failure():
        raise OSError("output copy failed")

    runner.output_copy_stream = SimpleNamespace(synchronize=copy_failure)
    with (
        pytest.raises(OSError, match="output copy failed"),
        runner._afd_draft_context(False, False),
    ):
        raise CAMReceiverStoppedError(PushCAMSession(torch.bfloat16, recovery=True))


@pytest.mark.parametrize("fail", [False, True])
def test_draft_replay_isolates_padding_and_restores_target_context(fail):
    runner = metadata_runner()
    target = forward_context(12)
    runner.install_afd_metadata_on_forward_context(target)
    target_metadata = target.additional_kwargs["afd_metadata"]
    manager = DraftGraphManager(runner, fail=fail)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=15, num_reqs=3)
    expected = (
        pytest.raises(RuntimeError, match="native replay failed")
        if fail
        else nullcontext()
    )
    with (
        expected,
        runner._afd_draft_context(False, False),
        dspark_speculator._use_afd_draft_replay(runner, manager, real_tokens=10),
    ):
        manager.run_fullgraph(desc)
    draft = manager.emitted[0]
    assert draft.tokens_lens == [15]
    assert draft.tokens_unpadded_lens == [10]
    assert draft.transaction_id != target_metadata.transaction_id
    following = forward_context(12)
    runner.install_afd_metadata_on_forward_context(following)
    assert following.additional_kwargs["afd_metadata"] is target_metadata
    manager.fail = False
    assert manager.run_fullgraph(desc) is target_metadata


@pytest.mark.parametrize("fail", [False, True])
def test_draft_capture_creates_distinct_batches_and_restores_native_prepare(
    monkeypatch, fail
):
    runner = metadata_runner()
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=10, num_reqs=2)
    manager = DraftGraphManager(runner, [desc])
    native_result = AttentionState({}, {})
    monkeypatch.setattr(
        dspark_speculator.dflash_cudagraph,
        "_prepare_dflash_inputs_to_capture",
        lambda *args, **kwargs: native_result,
    )
    emitted = []
    expected = (
        pytest.raises(RuntimeError, match="native capture failed")
        if fail
        else nullcontext()
    )
    with (
        expected,
        runner._afd_draft_context(True, False),
        dspark_speculator._use_afd_draft_capture(runner, manager),
    ):
        for _ in range(2):
            result = (
                dspark_speculator.dflash_cudagraph._prepare_dflash_inputs_to_capture(
                    2, 10, None, None, None, None, 4096, False, False
                )
            )
            assert result is native_result
            context = forward_context(10)
            runner.install_afd_metadata_on_forward_context(context)
            emitted.append(context.additional_kwargs["afd_metadata"])
        if fail:
            raise RuntimeError("native capture failed")
    assert [item.tokens_lens for item in emitted] == [[10], [10]]
    assert emitted[0].transaction_id != emitted[1].transaction_id
    assert (
        dspark_speculator.dflash_cudagraph._prepare_dflash_inputs_to_capture()
        is native_result
    )


def test_draft_full_rejects_missing_native_capture_descriptors():
    runner = metadata_runner()
    with (
        pytest.raises(RuntimeError, match="no native capture descriptors"),
        dspark_speculator._use_afd_draft_capture(runner, DraftGraphManager(runner)),
    ):
        pass

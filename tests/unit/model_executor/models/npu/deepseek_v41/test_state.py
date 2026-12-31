# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from tests.unit.fakes.deepseek_v41 import (  # noqa: E402
    GraphMode,
    config_for_role,
    load_replay,
    replay_inputs,
)


@pytest.fixture
def replay(monkeypatch):
    module = load_replay(monkeypatch)
    layers = SimpleNamespace(
        window=128, rows=None, context_factory=None, num_padded_rows=None
    )
    state = module.AFDDeepseekV41ReplayState(config_for_role(), layers, "cpu")
    return module, state, layers


@pytest.mark.parametrize("length", [256, 16384, 32768])
def test_async_dp_retains_tail_without_global_coordination(replay, length):
    _, state, layers = replay
    state.prepare(replay_inputs([length]), GraphMode.NONE)
    assert list(layers.rows) == list(range(length - 128, length))
    assert callable(layers.context_factory)


def test_full_prompt_logprobs_keep_all_rows(replay):
    _, state, layers = replay
    state.keeps_rows[0] = True
    state.prepare(replay_inputs([16384]), GraphMode.NONE)
    assert layers.rows is None
    assert layers.context_factory is None


def test_far_chunk_skips_decoder_even_on_the_stage_owning_the_last_row(replay):
    _, state, layers = replay
    parent = replay_inputs([512])
    parent.skip_all_local = True
    state.prepare(parent, GraphMode.NONE)
    assert layers.skip_decoder and state.num_tokens == 0

    state.parent_starts = state.stage_replay_starts(parent)
    for end in (256, 512):
        state.prepare(replay_inputs([256], seq_lens=[end]), GraphMode.NONE)
        assert layers.skip_decoder and state.num_tokens == 0

    tail = replay_inputs([512], seq_lens=[1024])
    state.parent_starts = state.stage_replay_starts(tail)
    state.prepare(replay_inputs([256], seq_lens=[1024]), GraphMode.NONE)
    assert not layers.skip_decoder and state.num_actual_tokens == layers.window


@pytest.mark.parametrize(
    "mode,capture",
    [(GraphMode.FULL, False), (GraphMode.NONE, True), (GraphMode.NONE, False)],
)
def test_capture_and_next_short_batch_do_not_reuse_previous_rows(replay, mode, capture):
    _, state, layers = replay
    state.prepare(replay_inputs([16384]), GraphMode.NONE)
    state.prepare(replay_inputs([16]), mode, for_capture=capture)
    assert layers.rows is None
    assert layers.context_factory is None


def test_floor_only_replay_keeps_all_rows_and_clears_on_next_step(replay):
    _, state, layers = replay
    inputs = replay_inputs([16])
    inputs.decoder_replay_floor = np.array([384], dtype=np.int32)
    state.prepare(inputs, GraphMode.NONE)
    assert layers.rows is None
    np.testing.assert_array_equal(layers.context_factory(), [384])
    state.prepare(replay_inputs([16]), GraphMode.NONE)
    assert layers.context_factory is None
    assert not layers.skip_decoder


def test_split_request_preserves_parent_floor_without_truncating_either_child(replay):
    _, state, layers = replay
    parent = replay_inputs([16], seq_lens=[432])
    parent.decoder_replay_floor = np.array([384], dtype=np.int32)
    state.parent_starts = state.stage_replay_starts(parent)
    for end in (424, 432):
        child = replay_inputs([8], seq_lens=[end])
        child.batch.num_tokens_after_padding = 16
        state.prepare(child, GraphMode.NONE)
        assert layers.rows is None and not layers.skip_decoder
        assert state.num_tokens == 16
        np.testing.assert_array_equal(layers.context_factory(), [384])


def test_model_state_constructs_local_replay_once_and_keeps_native_request_state(
    replay,
):
    module, _, layers = replay
    model = SimpleNamespace(decoder_replay_layers=layers, token_lookback_depth=0)
    state = module.AFDDeepseekV41ModelState(config_for_role(), model, None, "cpu")
    state.decoder_replay_state.prepare(replay_inputs([512]), GraphMode.NONE)
    assert list(layers.rows) == list(range(384, 512))


def test_split_request_replays_parent_suffix_and_preserves_full_output_requests(replay):
    _, state, _ = replay
    state.keeps_rows = np.array([False, False, True])

    def batch(slots, ends, counts):
        value = replay_inputs(counts, seq_lens=ends).batch
        value.idx_mapping_np = np.array(slots)
        return value

    parent = batch([2, 0], [256, 768], [256, 768])
    state.parent_starts = state.stage_replay_starts(
        SimpleNamespace(batch=parent, pcp_context=None)
    )
    np.testing.assert_array_equal(state.parent_starts, [640, 0, 0])
    for child, retained in [
        (batch([2, 0], [256, 256], [256, 256]), [256, 0]),
        (batch([0], [768], [512]), [128]),
    ]:
        plan = state._build_replay_plan(SimpleNamespace(batch=child, pcp_context=None))
        np.testing.assert_array_equal(plan.kept_lens, retained)
        assert plan.num_tokens == sum(retained)
        np.testing.assert_array_equal(
            plan.decoder_replay_floor, state.parent_starts[child.idx_mapping_np]
        )

    # An entire stage can precede the suffix. Both ranks skip compact metadata.
    prefix = batch([0], [384], [384])
    state.prepare(SimpleNamespace(batch=prefix, pcp_context=None), GraphMode.NONE)
    assert state.layers.skip_decoder and state.num_tokens == 0

    # CP2 zigzag ownership of the final 512 tokens. Only rank 0 owns the tail.
    suffix = batch([0], [768], [512])
    for ends, retained in [([384, 768], [0, 128]), ([512, 640], [0, 0])]:
        local = batch([0, 0], ends, [128, 128])
        plan = state._build_replay_plan(
            SimpleNamespace(
                batch=local, pcp_context=SimpleNamespace(global_batch=suffix)
            )
        )
        np.testing.assert_array_equal(plan.kept_lens, retained)
        assert plan.uses_pcp_replay and plan.num_tokens == 128
        np.testing.assert_array_equal(plan.decoder_replay_floor, [640, 640])

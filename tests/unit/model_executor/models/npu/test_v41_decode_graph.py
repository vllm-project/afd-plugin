# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side admission tests for the two one-token decode graphs."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.model_executor.models.npu.v41_decode_graph import (  # noqa: E402
    is_decode_pair,
)


@pytest.mark.parametrize(
    "overrides,eligible",
    [
        ({}, True),
        ({"seq_lens_np": [127, 129]}, True),
        ({"is_dummy": True}, False),
        ({"num_reqs": 1}, False),
        ({"num_reqs_after_padding": 4}, False),
        ({"num_tokens_after_padding": 4}, False),
        ({"num_tokens": 3}, False),
        ({"num_scheduled_tokens": [2, 0]}, False),
        ({"is_prefilling_np": [False, True]}, False),
        ({"seq_lens_np": [128, 1]}, False),
    ],
)
def test_only_unpadded_decode_pair_is_eligible(overrides, eligible):
    batch = dict(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=2,
        num_tokens_after_padding=2,
        is_dummy=False,
        num_scheduled_tokens=[1, 1],
        is_prefilling_np=[False, False],
        seq_lens_np=[2, 128],
    )
    assert is_decode_pair(SimpleNamespace(**(batch | overrides))) == eligible


@pytest.fixture
def decoder(monkeypatch):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import deepseek_v41 as model

    class Attention:
        def __init__(self):
            self.v41_impl = SimpleNamespace(forward=self.forward)

        def forward(self, attn, pos, x, out):
            return out.copy_(2 * x)

        def __call__(self, pos, x, scale):
            return 2 * x

    class Experts:
        def __init__(self):
            self.requests = []

        def route(self, x, ids):
            return x * 3, x + 1, ids

        def run_experts(self, x, logits, weights, ids):
            self.requests.append((x, logits, weights, ids))
            return x + logits * weights + ids

        def __call__(self, x, input_ids, already_sequence_parallel):
            return self.run_experts(x, *self.route(x, input_ids))

    class Decoder(model.AFDDeepseekV41DecoderLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.use_sequence_parallel = False
            self._use_decode_graphs = True
            self.self_attn = Attention()
            self.mlp = Experts()
            self.input_layernorm = self.post_attention_layernorm = torch.nn.Identity()
            self.hc_attn_fn = self.hc_attn_scale = self.hc_attn_base = 1
            self.hc_ffn_fn = self.hc_ffn_scale = self.hc_ffn_base = 2

        def hc_pre(self, x, fn, scale, base, mix):
            return x + mix, mix + scale, mix - base, mix * fn

        def hc_post(self, x, residual, post, comb):
            return x * post + residual * comb

    ctx = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(model, "dbo_current_ubatch_id", lambda: 0)
    return Decoder(), ctx


def test_prefix_preserves_native_router_handoff_and_delayed_mix(decoder):
    layer, ctx = decoder
    args = dict(
        positions=torch.tensor([42]),
        hidden_states=torch.tensor([3.0]),
        pre_mix=torch.tensor([2.0]),
        input_ids=torch.tensor([7]),
    )
    expected = layer(**args)
    ctx.additional_kwargs["afd_v41_decode_stage"] = SimpleNamespace(
        index=0, prefix=lambda layer, ctx, *inputs: layer.decode_prefix(*inputs)
    )
    torch.testing.assert_close(layer(**args), expected)
    eager, captured = layer.mlp.requests
    torch.testing.assert_close(captured, eager)


def test_prefix_error_never_retries_attention_or_sends_cam(decoder):
    layer, ctx = decoder

    def failed_prefix(*args):
        raise RuntimeError("after KV write")

    ctx.additional_kwargs["afd_v41_decode_stage"] = SimpleNamespace(
        index=0, prefix=failed_prefix
    )
    with pytest.raises(RuntimeError, match="after KV write"):
        layer(
            torch.tensor([42]),
            torch.tensor([3.0]),
            torch.tensor([2.0]),
            input_ids=torch.tensor([7]),
        )
    assert not layer.mlp.requests

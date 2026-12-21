# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 token-aligned C2 pooling across rank-local and PCP histories."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
compressor = pytest.importorskip("vllm_ascend.ops.triton.compressor.compressor_triton")


@pytest.mark.parametrize("width", [128, 512])
def test_pcp_residual_and_complete_pairs_share_a_launch(width, monkeypatch):
    from afd_plugin.compat.patches.npu.v41_pa_compressor import install_pa_compressor

    # Restore the original helper for the next test in this process.
    monkeypatch.setattr(compressor, "_pooled_blocked", compressor._pooled_blocked)
    install_pa_compressor()
    rng = torch.Generator().manual_seed(697)
    keys = torch.randn(8, width, generator=rng)
    scores = torch.randn(8, width, generator=rng)
    cache = torch.randn(5, 32, 2 * width, generator=rng)
    gathered = torch.randn(2, 2 * width, generator=rng)
    # The first segment starts just after ring wrap. Segments 1 and 4
    # consume different peers. Segment 3 is padding with no valid page.
    metadata = torch.tensor(
        [[33, 3, 0, 0, 7], [1, 3, 2, 0, 1], [0] * 5, [0, 1, 4, 6, 6], [1, 3, 2, 0, 4]],
        dtype=torch.int32,
    )
    expected = torch.zeros_like(keys)
    for row, history in ((0, cache[1, 0]), (1, gathered[1]), (6, gathered[0])):
        key, score = history.chunk(2)
        probs = torch.stack((score, scores[row])).softmax(0)
        expected[row] = probs[0] * key + probs[1] * keys[row]
    for row in (3, 5):
        pair = slice(row - 1, row + 1)
        expected[row] = (scores[pair].softmax(0) * keys[pair]).sum(0)
    output = compressor.compressor_from_projected(
        keys.npu(),
        scores.npu(),
        cache.npu(),
        metadata.npu(),
        torch.empty_like(keys, device="npu", dtype=torch.bfloat16),
        max_query_len=3,
        num_cores=64,
        prev_rows=gathered.npu(),
        prev_row_indices=torch.tensor([-1, 1, -1, -1, 0], device="npu"),
    )
    torch.testing.assert_close(output.cpu(), expected.bfloat16(), rtol=0.008, atol=1e-6)

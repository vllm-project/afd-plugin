# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: CPU-only Meta tests for the two afd_async_dispatch_* operators
# Create: 2026-11-04
# Note: exercises op registration, the pybind schema (including the mutation
#       aliases), and the Meta kernels' validation plus their identity return
#       of the caller-owned buffers. No NPU or HCCL is required.
# History: 2026-11-04 create file
#          2026-11-05 real dtype/shape cases, alias identity, negative cases
#

import importlib
import os

import pytest

if not os.environ.get("SOC_VERSION", "").lower().startswith(("950", "ascend950")):
    pytest.skip(
        "AFD_ASYNC registered-buffer Meta tests run on the 950 build",
        allow_module_level=True,
    )

torch = importlib.import_module("torch")

pytestmark = [pytest.mark.npu, pytest.mark.usefixtures("afd_async_meta_runtime")]

# Legacy AFDActive: 64-byte header and one entry, member and segment per lane
# for these two-lane, one-local-expert receive cases.
RECV_ACTIVE_BYTES = 64 + 2 * (32 + 32 + 32)


def meta_tensor(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def assert_aliases(out, ref):
    """The Meta kernel must return the caller's buffer, not a new allocation."""
    assert out is ref, (
        "Meta kernel returned a fresh tensor instead of the mutable input"
    )


def schema_of(op):
    # _get_schema wants the fully qualified name; the second argument is the
    # overload name, not the namespace.
    return str(torch._C._get_schema("afd_async_op_lib::" + op, ""))


class TestAfdAsyncDispatchMeta:
    def test_schema_marks_mutable_inputs(self):
        send = schema_of("afd_async_dispatch_send_arch35")
        # round_ledger / afd_workspace / control_buffer / send_status are written
        # in place, and the single output is the caller's status buffer.
        assert "Tensor(a!) control_buffer" in send
        assert "Tensor(b!) round_ledger" in send
        assert "Tensor(c!) afd_workspace" in send
        assert "Tensor(d!) send_status" in send
        assert "-> Tensor(d!)" in send

        recv = schema_of("afd_async_dispatch_recv_arch35")
        # The three preallocated receive buffers are both written and returned.
        assert "Tensor(a!) recv_x" in recv
        assert "Tensor(b!) recv_sf" in recv
        assert "Tensor(c!) recv_src_metadata" in recv
        assert "-> (Tensor(a!), Tensor(b!), Tensor(c!))" in recv
        # The receive path advances execution_state and the scratch workspace.
        assert "Tensor(d!) execution_state" in recv
        assert "Tensor(e!) afd_workspace" in recv

    def test_dispatch_send(self):
        x = meta_tensor([4, 128], torch.bfloat16)
        sf = meta_tensor([4, 1], torch.int16)
        topk_idx = meta_tensor([4, 2], torch.int64)
        topk_weights = meta_tensor([4, 2], torch.float32)
        token_mask = meta_tensor([4], torch.bool)
        task_info = meta_tensor([64], torch.uint8)
        context = meta_tensor([256], torch.uint8)
        control_buffer = meta_tensor([1024], torch.uint8)
        round_ledger = meta_tensor([256], torch.uint8)
        afd_workspace = meta_tensor([1024], torch.uint8)
        jetty_ptrs = meta_tensor([8], torch.int64)
        send_status = meta_tensor([16], torch.int32)

        out = torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
            x,
            sf,
            topk_idx,
            topk_weights,
            token_mask,
            task_info,
            context,
            control_buffer,
            round_ledger,
            afd_workspace,
            jetty_ptrs,
            send_status,
            "test_group",
            2,
            2,
            2,
            2,
            1,
            1,
            1,
            1000,
            16,
            1,
        )
        assert_aliases(out, send_status)

    def test_dispatch_send_accepts_dummy_sf_when_unpacked(self):
        # bf16 carries no scale factors: the harness passes a one-element int16
        # dummy and num_sf_packs = 0, so no packed layout may be required.
        x = meta_tensor([4, 128], torch.bfloat16)
        sf = meta_tensor([1], torch.int16)
        send_status = meta_tensor([8], torch.int32)
        out = torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
            x,
            sf,
            meta_tensor([4, 2], torch.int64),
            meta_tensor([4, 2], torch.float32),
            meta_tensor([4], torch.bool),
            meta_tensor([64], torch.uint8),
            meta_tensor([256], torch.uint8),
            meta_tensor([1024], torch.uint8),
            meta_tensor([256], torch.uint8),
            meta_tensor([1024], torch.uint8),
            meta_tensor([8], torch.int64),
            send_status,
            "test_group",
            2,
            2,
            2,
            2,
            0,
            0,
            0,
            1000,
            8,
            1,
        )
        assert_aliases(out, send_status)

    def test_dispatch_recv(self):
        payload = meta_tensor([1024], torch.uint8)
        context = meta_tensor([256], torch.uint8)
        active = meta_tensor([RECV_ACTIVE_BYTES], torch.uint8)
        execution_state = meta_tensor([16], torch.uint8)
        afd_workspace = meta_tensor([1024], torch.uint8)
        control_buffer = meta_tensor([1024], torch.uint8)
        recv_x = meta_tensor([8, 128], torch.bfloat16)
        recv_sf = meta_tensor([8, 1], torch.int16)
        recv_src_metadata = meta_tensor([8, 4], torch.int32)

        outs = torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
            payload,
            context,
            active,
            execution_state,
            afd_workspace,
            control_buffer,
            recv_x,
            recv_sf,
            recv_src_metadata,
            "test_group",
            2,
            2,
            2,
            2,
            1,
            8,
            8,
            1,
            4,
            0,
            1,
            1,
            1024,
            1024,
            256,
            128,
            1,
            1,
        )
        assert len(outs) == 3
        for out, ref in zip(outs, (recv_x, recv_sf, recv_src_metadata), strict=True):
            assert_aliases(out, ref)

    def test_dispatch_recv_bf16_empty_scale_factors(self):
        # The real bf16 receive buffer is [rows, 0] int16 (no scale factors).
        recv_x = meta_tensor([8, 128], torch.bfloat16)
        recv_sf = meta_tensor([8, 0], torch.int16)
        recv_src_metadata = meta_tensor([8, 4], torch.int32)
        outs = torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
            meta_tensor([1024], torch.uint8),
            meta_tensor([256], torch.uint8),
            meta_tensor([RECV_ACTIVE_BYTES], torch.uint8),
            meta_tensor([16], torch.uint8),
            meta_tensor([1024], torch.uint8),
            meta_tensor([1024], torch.uint8),
            recv_x,
            recv_sf,
            recv_src_metadata,
            "test_group",
            2,
            2,
            2,
            2,
            1,
            8,
            8,
            1,
            4,
            0,
            1,
            1,
            1024,
            1024,
            256,
            128,
            0,
            1,
        )
        for out, ref in zip(outs, (recv_x, recv_sf, recv_src_metadata), strict=True):
            assert_aliases(out, ref)


class TestAfdAsyncDispatchMetaRejects:
    """The Meta kernel must reject what TilingFunc would reject on device."""

    @staticmethod
    def send_args(**overrides):
        args = dict(
            x=meta_tensor([4, 128], torch.bfloat16),
            sf=meta_tensor([4, 1], torch.int16),
            topk_idx=meta_tensor([4, 2], torch.int64),
            topk_weights=meta_tensor([4, 2], torch.float32),
            token_mask=meta_tensor([4], torch.bool),
            task_info=meta_tensor([64], torch.uint8),
            context=meta_tensor([256], torch.uint8),
            control_buffer=meta_tensor([1024], torch.uint8),
            round_ledger=meta_tensor([256], torch.uint8),
            afd_workspace=meta_tensor([1024], torch.uint8),
            jetty_ptrs=meta_tensor([8], torch.int64),
            send_status=meta_tensor([16], torch.int32),
        )
        args.update(overrides)
        return [
            args["x"],
            args["sf"],
            args["topk_idx"],
            args["topk_weights"],
            args["token_mask"],
            args["task_info"],
            args["context"],
            args["control_buffer"],
            args["round_ledger"],
            args["afd_workspace"],
            args["jetty_ptrs"],
            args["send_status"],
            "test_group",
        ]

    def test_send_rejects_topk_idx_dtype(self):
        with pytest.raises(RuntimeError, match="topk_idx must have dtype"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
                *self.send_args(topk_idx=meta_tensor([4, 2], torch.int32)),
                2,
                2,
                2,
                2,
                1,
                1,
                1,
                1000,
                16,
                1,
            )

    def test_send_rejects_experts_not_divisible_by_ranks(self):
        with pytest.raises(RuntimeError, match="num_experts must divide by num_ranks"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
                *self.send_args(),
                2,
                3,
                2,
                2,
                1,
                1,
                1,
                1000,
                16,
                1,
            )

    def test_send_rejects_zero_timeout(self):
        with pytest.raises(RuntimeError, match="timeout_cycles must be positive"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
                *self.send_args(),
                2,
                2,
                2,
                2,
                1,
                1,
                1,
                0,
                16,
                1,
            )

    def test_send_rejects_negative_sf_stride(self):
        with pytest.raises(RuntimeError, match="sf strides must be nonnegative"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
                *self.send_args(),
                2,
                2,
                2,
                2,
                -1,
                1,
                1,
                1000,
                16,
                1,
            )

    def test_send_rejects_status_len_mismatch(self):
        with pytest.raises(RuntimeError, match="send_status must be"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_send_arch35(
                *self.send_args(send_status=meta_tensor([8], torch.int32)),
                2,
                2,
                2,
                2,
                1,
                1,
                1,
                1000,
                16,
                1,
            )

    @staticmethod
    def recv_args(**overrides):
        args = dict(
            payload=meta_tensor([1024], torch.uint8),
            context=meta_tensor([256], torch.uint8),
            active=meta_tensor([RECV_ACTIVE_BYTES], torch.uint8),
            execution_state=meta_tensor([16], torch.uint8),
            afd_workspace=meta_tensor([1024], torch.uint8),
            control_buffer=meta_tensor([1024], torch.uint8),
            recv_x=meta_tensor([8, 128], torch.bfloat16),
            recv_sf=meta_tensor([8, 1], torch.int16),
            recv_src_metadata=meta_tensor([8, 4], torch.int32),
        )
        args.update(overrides)
        return [
            args["payload"],
            args["context"],
            args["active"],
            args["execution_state"],
            args["afd_workspace"],
            args["control_buffer"],
            args["recv_x"],
            args["recv_sf"],
            args["recv_src_metadata"],
            "test_group",
        ]

    @pytest.mark.parametrize(
        "ranks, experts, error",
        [
            (0, 2, "num_ranks out of range"),
            (-1, 2, "num_ranks out of range"),
            (257, 2, "num_ranks out of range"),
            (2, 3, "num_experts must divide by num_ranks"),
        ],
    )
    def test_recv_rejects_invalid_expert_partition(self, ranks, experts, error):
        with pytest.raises(RuntimeError, match=error):
            torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
                *self.recv_args(),
                ranks,
                experts,
                2,
                2,
                1,
                8,
                8,
                1,
                4,
                0,
                1,
                1,
                1024,
                1024,
                256,
                128,
                1,
                1,
            )

    def test_recv_rejects_wrong_output_dtype(self):
        with pytest.raises(RuntimeError, match="recv_sf must have dtype"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
                *self.recv_args(recv_sf=meta_tensor([8, 1], torch.uint8)),
                2,
                2,
                2,
                2,
                1,
                8,
                8,
                1,
                4,
                0,
                1,
                1,
                1024,
                1024,
                256,
                128,
                1,
                1,
            )

    def test_recv_rejects_wrong_output_shape(self):
        with pytest.raises(RuntimeError, match="recv_sf must be"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
                *self.recv_args(recv_sf=meta_tensor([8, 8], torch.int16)),
                2,
                2,
                2,
                2,
                1,
                8,
                8,
                1,
                4,
                0,
                1,
                1,
                1024,
                1024,
                256,
                128,
                1,
                1,
            )

    def test_recv_rejects_bad_stage_count(self):
        with pytest.raises(RuntimeError, match="num_tokens_per_stage out of range"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
                *self.recv_args(),
                2,
                2,
                2,
                2,
                1,
                8,
                8,
                1,
                3,
                0,
                1,
                1,
                1024,
                1024,
                256,
                128,
                1,
                1,
            )

    def test_recv_rejects_padding_below_alignment(self):
        with pytest.raises(RuntimeError, match="one expert_alignment"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
                *self.recv_args(),
                2,
                2,
                2,
                2,
                1,
                8,
                8,
                128,
                4,
                0,
                1,
                1,
                1024,
                1024,
                256,
                128,
                1,
                1,
            )

    def test_recv_rejects_rank_index_out_of_range(self):
        with pytest.raises(RuntimeError, match="rank_idx out of range"):
            torch.ops.afd_async_op_lib.afd_async_dispatch_recv_arch35(
                *self.recv_args(),
                2,
                2,
                2,
                2,
                1,
                8,
                8,
                1,
                4,
                2,
                1,
                1,
                1024,
                1024,
                256,
                128,
                1,
                1,
            )

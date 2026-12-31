# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Check compact CAM registration by SoC and 910C Meta kernels.
# Create: 2026-09-21
# Note: Meta tensors exercise dispatcher schemas and inference-time validation.
# History: 2026-09-21 create
"""Check the compact CAM dispatcher boundary and the 910C Meta kernels.

Set SOC_VERSION to the target used to build the extension.
No HCCL group or device kernel is launched. These tests do not qualify NPU
communication, numerical correctness, synchronization, or the legacy connector.
"""

from __future__ import annotations

from types import ModuleType

import pytest

pytestmark = pytest.mark.npu

COMPACT_CAM_OPERATORS = (
    "afd_async_dispatch_send",
    "afd_async_dispatch_recv",
    "afd_async_combine_send",
    "afd_async_combine_recv",
)


def _dispatch_recv(torch: ModuleType, *, dynamic_quant: int = 0, moe_rank_id: int = 2):
    return torch.ops.afd_ascend.afd_async_dispatch_recv(
        torch.empty(1, device="meta", dtype=torch.bfloat16),
        torch.empty(1, device="meta", dtype=torch.float16),
        comm_id=0,
        max_seq_len=64,
        hidden_size=64,
        top_k=2,
        moe_rank_num=2,
        attn_rank_num=2,
        route_expert_num_per_moe=3,
        moe_rank_id=moe_rank_id,
        world_size=4,
        tp_size=2,
        dynamic_quant=dynamic_quant,
        group_name="meta_only",
    )


@pytest.mark.parametrize("name", COMPACT_CAM_OPERATORS)
def test_afd_async_dispatcher_registers_inference_and_meta_kernels(
    ascend_ops_runtime, name: str
):
    _assert_dispatch_keys(ascend_ops_runtime, name)
    schema = getattr(ascend_ops_runtime.ops.afd_ascend, name).default._schema
    assert {"comm_args", "group_name"} <= {arg.name for arg in schema.arguments}


@pytest.mark.parametrize("name", COMPACT_CAM_OPERATORS)
def test_950_extension_omits_compact_cam_operators(ascend950_ops_runtime, name: str):
    assert not hasattr(ascend950_ops_runtime.ops.afd_ascend, name)


@pytest.mark.parametrize("name", ("afd_mega_dispatch_send", "afd_mega_combine_recv"))
def test_mega_dispatcher_registers_inference_and_meta_kernels(
    ascend_ops_runtime, name: str
):
    _assert_dispatch_keys(ascend_ops_runtime, name)


def _assert_dispatch_keys(torch, name: str):
    for dispatch_key in ("PrivateUse1", "AutogradPrivateUse1", "Meta"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(
            f"afd_ascend::{name}", dispatch_key
        )
    schema = getattr(torch.ops.afd_ascend, name).default._schema
    assert all("shared" not in argument.name for argument in schema.arguments)


def _native_mega_inputs(torch, mode):
    packed = mode == 1

    def make(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    anchor = make((1,), torch.bfloat16)
    size = torch.ops.afd_ascend.afd_mega_moe_pull_workspace_size(16, 256, 256, 2, 1)
    return [
        anchor,
        make((4096,), torch.float16),
        make((6,), torch.int64),
        make((size,), torch.uint8),
        [make((2, 256, 64 if packed else 512), torch.int32 if packed else torch.int8)],
        [make((2, 256, 32 if packed else 256), torch.int32 if packed else torch.int8)],
        [make((2, 512), torch.int64 if packed else torch.float32)],
        [make((2, 256), torch.int64 if packed else torch.bfloat16)],
        [make((2, 512), torch.float32)] if packed else [],
        [make((2, 256), torch.float32)] if packed else [],
        [8, 256, 256, 2, 2, 1, 2, 1, 3, 1, 16, mode, 1, 1],
        "meta_only",
        1.0,
    ]


@pytest.mark.parametrize("mode", [1, 2])
def test_native_mega_meta_quantization_contract(ascend_ops_runtime, mode):
    torch = ascend_ops_runtime
    completion = torch.ops.afd_ascend.afd_mega_moe_pull_native(
        *_native_mega_inputs(torch, mode), swiglu_limit=10.0
    )
    assert completion.shape == (1,) and completion.dtype == torch.int64
    assert completion.device.type == "meta"


@pytest.mark.parametrize(
    "invalid", ["mode", "weight", "scale", "bias", "shape", "layers"]
)
def test_native_mega_meta_rejects_invalid_w8a8(ascend_ops_runtime, invalid):
    torch = ascend_ops_runtime
    inputs = _native_mega_inputs(torch, 2)
    if invalid == "mode":
        inputs[10][11] = 3
    elif invalid == "weight":
        inputs[4][0] = inputs[4][0].to(torch.int32)
    elif invalid == "scale":
        inputs[7][0] = inputs[7][0].to(torch.float32)
    elif invalid == "bias":
        inputs[9] = [torch.empty((2, 256), dtype=torch.int32, device="meta")]
    elif invalid == "shape":
        inputs[4][0] = inputs[4][0].reshape(2, 512, 256)
    else:
        inputs[10][13] = 2
    with pytest.raises(RuntimeError, match="native Mega"):
        torch.ops.afd_ascend.afd_mega_moe_pull_native(*inputs)


@pytest.mark.parametrize("inbox", [[], [12928]])
def test_mega_dispatch_meta_publishes_completion(ascend_ops_runtime, inbox):
    torch = ascend_ops_runtime
    state = torch.ops.afd_ascend.afd_mega_pull_init(
        torch.empty(1, dtype=torch.bfloat16, device="meta"),
        [8, 256, 2, 2, 1, 4, 0, 1, *inbox],
        [],
        1,
        "meta_only",
    )
    sent = torch.ops.afd_ascend.afd_mega_dispatch_send(
        torch.empty((3, 256), dtype=torch.bfloat16, device="meta"),
        torch.empty((3, 2), dtype=torch.int32, device="meta"),
        state,
        0x41464401,
        8,
        3,
        256,
        2,
        2,
        1,
        4,
        0,
        3,
        2,
        1,
        1,
        "meta_only",
    )
    assert sent.shape == (1,) and sent.dtype == torch.int64
    schema = torch.ops.afd_ascend.afd_mega_dispatch_send.default._schema
    comm_arg = next(arg for arg in schema.arguments if arg.name == "comm_args")
    assert comm_arg.alias_info.is_write


@pytest.mark.parametrize("tp,valid", [(2, True), (4, False)])
def test_pull_inboxes_validate_physical_shards(ascend_ops_runtime, tp, valid):
    torch = ascend_ops_runtime
    anchor = torch.empty(1, dtype=torch.bfloat16, device="meta")
    config = [8, 256, 2, 2, 4, 4, 4, tp, 12928]
    if valid:
        state = torch.ops.afd_ascend.afd_mega_pull_init(anchor, config, [0], 1, "meta")
        assert state.ndim == 1 and state.dtype == torch.float16
    else:
        with pytest.raises(RuntimeError, match="inbox stride or TP"):
            torch.ops.afd_ascend.afd_mega_pull_init(anchor, config, [0], 1, "meta")


def test_pull_init_rejects_overlapping_inbox_slots(ascend_ops_runtime):
    torch = ascend_ops_runtime
    with pytest.raises(RuntimeError, match="inbox stride"):
        torch.ops.afd_ascend.afd_mega_pull_init(
            torch.empty(1, dtype=torch.bfloat16, device="meta"),
            [8, 256, 2, 2, 2, 4, 2, 1, 12864],
            [0],
            1,
            "meta_only",
        )


def test_pull_empty_combine_preserves_logical_shape(ascend_ops_runtime):
    torch = ascend_ops_runtime
    anchor = torch.empty(1, dtype=torch.bfloat16, device="meta")
    state = torch.ops.afd_ascend.afd_mega_pull_init(
        anchor, [8, 256, 2, 2, 1, 4, 0, 1], [], 1, "meta_only"
    )
    output = torch.ops.afd_ascend.afd_mega_combine_recv(
        anchor,
        torch.empty((0, 2), dtype=torch.int32, device="meta"),
        torch.empty((0, 2), dtype=torch.float32, device="meta"),
        state,
        0x41464401,
        0,
        256,
        2,
        2,
        1,
        4,
        0,
        3,
        "meta_only",
        8,
        1,
    )
    assert output.shape == (0, 256) and output.dtype == torch.bfloat16


@pytest.mark.parametrize("layers", [(2, 2), (-1,), (65536,), (2**63 - 1,)])
def test_pull_init_rejects_invalid_layer_map(ascend_ops_runtime, layers):
    torch = ascend_ops_runtime
    with pytest.raises(RuntimeError, match="layer"):
        torch.ops.afd_ascend.afd_mega_pull_init(
            torch.empty(1, dtype=torch.bfloat16, device="meta"),
            [8, 256, 2, 2, 1, 4, 1, 1],
            list(layers),
            1,
            "meta_only",
        )


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("dynamic_quant", [0, 1])
@pytest.mark.parametrize("comm_args_size", [1, 2])
def test_afd_async_four_phase_meta_contracts(
    ascend_ops_runtime, monkeypatch, dtype_name, dynamic_quant, comm_args_size
):
    torch = ascend_ops_runtime
    monkeypatch.delenv("BATCH_SIZE_FACTOR", raising=False)
    dtype = getattr(torch, dtype_name)
    x = torch.empty((4, 64), device="meta", dtype=dtype)
    anchor = torch.empty(1, device="meta", dtype=dtype)
    expert_ids = torch.empty((4, 2), device="meta", dtype=torch.int32)
    expert_scales = torch.empty((4, 2), device="meta", dtype=torch.float32)
    comm_args = torch.empty(comm_args_size, device="meta", dtype=torch.float16)

    sent = torch.ops.afd_ascend.afd_async_dispatch_send(
        x,
        expert_ids,
        comm_args,
        0,
        64,
        4,
        64,
        2,
        2,
        2,
        3,
        0,
        4,
        0,
        2,
        dynamic_quant,
        "meta_only",
    )
    received = torch.ops.afd_ascend.afd_async_dispatch_recv(
        anchor,
        comm_args,
        0,
        64,
        64,
        2,
        2,
        2,
        3,
        2,
        4,
        2,
        dynamic_quant,
        "meta_only",
    )
    assert len(received) == 4
    expanded, scales, batch_info, counts = received
    assert tuple(expanded.shape) == (262144, 64)
    assert expanded.dtype == (torch.int8 if dynamic_quant else dtype)
    assert tuple(scales.shape) == ((262144,) if dynamic_quant else (1,))
    assert scales.dtype == torch.float32
    # compact_v2: [5 header fields][2 TP totals][3 x 2 expert/TP counts].
    assert tuple(batch_info.shape) == (13,)
    assert batch_info.dtype == torch.int64
    assert tuple(counts.shape) == (3,)
    assert counts.dtype == torch.int64

    combined = torch.ops.afd_ascend.afd_async_combine_send(
        expanded.to(dtype),
        comm_args,
        batch_info,
        0,
        64,
        64,
        2,
        2,
        2,
        3,
        2,
        4,
        2,
        "meta_only",
    )
    output = torch.ops.afd_ascend.afd_async_combine_recv(
        anchor,
        expert_ids,
        expert_scales,
        comm_args,
        0,
        4,
        64,
        2,
        2,
        2,
        3,
        0,
        4,
        "meta_only",
    )
    for completion in (sent, combined):
        assert tuple(completion.shape) == (1,)
        assert completion.dtype == torch.int8
    assert tuple(output.shape) == (4, 64)
    assert output.dtype == dtype
    assert all(t.device.type == "meta" for t in (sent, *received, combined, output))


@pytest.mark.parametrize(
    ("factor", "expected_capacity"),
    [("0.5", 131072), ("0.000003814697265625", 1), ("invalid", 262144)],
)
def test_afd_async_receive_capacity_environment_contract(
    ascend_ops_runtime, monkeypatch, factor: str, expected_capacity: int
):
    monkeypatch.setenv("BATCH_SIZE_FACTOR", factor)
    expanded, scales, _, _ = _dispatch_recv(ascend_ops_runtime, dynamic_quant=1)

    assert expanded.shape[0] == expected_capacity
    assert scales.shape[0] == expected_capacity


@pytest.mark.parametrize("factor", ["0", "-0.5", "1.5", "nan", "1e-20"])
def test_afd_async_receive_rejects_invalid_or_empty_capacity(
    ascend_ops_runtime, monkeypatch, factor
):
    monkeypatch.setenv("BATCH_SIZE_FACTOR", factor)
    with pytest.raises(RuntimeError, match="BATCH_SIZE_FACTOR"):
        _dispatch_recv(ascend_ops_runtime)


@pytest.mark.parametrize("op", ["dispatch_recv", "combine_recv"])
def test_push_recovery_rejects_misaligned_cancel_word(ascend_ops_runtime, op):
    torch = ascend_ops_runtime
    args = torch.empty(3, dtype=torch.float16, device="meta")[1:]
    anchor = torch.empty(1, dtype=torch.bfloat16, device="meta")
    common = dict(
        comm_args=args,
        comm_id=0,
        hidden_size=64,
        top_k=1,
        moe_rank_num=1,
        attn_rank_num=1,
        route_expert_num_per_moe=1,
        world_size=2,
        group_name="meta_only",
    )
    with pytest.raises(RuntimeError, match="aligned"):
        if op == "dispatch_recv":
            torch.ops.afd_ascend.afd_async_dispatch_recv(
                anchor,
                max_seq_len=1,
                moe_rank_id=1,
                tp_size=1,
                dynamic_quant=0,
                **common,
            )
        else:
            torch.ops.afd_ascend.afd_async_combine_recv(
                anchor,
                torch.empty((1, 1), device="meta", dtype=torch.int32),
                torch.empty((1, 1), device="meta", dtype=torch.float32),
                batch_size=1,
                attn_rank_id=0,
                **common,
            )


def test_afd_async_receive_rejects_local_moe_rank_id(ascend_ops_runtime):
    with pytest.raises(RuntimeError, match="global rank"):
        _dispatch_recv(ascend_ops_runtime, moe_rank_id=0)


def test_afd_async_combine_rejects_noncompact_batch_info_shape(ascend_ops_runtime):
    torch = ascend_ops_runtime
    with pytest.raises(RuntimeError, match="batch_info must be int64"):
        torch.ops.afd_ascend.afd_async_combine_send(
            torch.empty((8, 64), device="meta", dtype=torch.bfloat16),
            torch.empty(1, device="meta", dtype=torch.float16),
            torch.empty(7, device="meta", dtype=torch.int64),
            0,
            64,
            64,
            2,
            2,
            2,
            3,
            2,
            4,
            2,
            "meta_only",
        )


def test_afd_async_send_rejects_autograd_inputs(ascend_ops_runtime):
    torch = ascend_ops_runtime
    with pytest.raises(RuntimeError, match="inference only"):
        torch.ops.afd_ascend.afd_async_dispatch_send(
            torch.empty(
                (4, 64), device="meta", dtype=torch.bfloat16, requires_grad=True
            ),
            torch.empty((4, 2), device="meta", dtype=torch.int32),
            torch.empty(1, device="meta", dtype=torch.float16),
            0,
            64,
            4,
            64,
            2,
            2,
            2,
            3,
            0,
            4,
            0,
            2,
            0,
            "meta_only",
        )

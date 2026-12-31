# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A5 / Ascend 950 1A1F hardware sample for A2E and E2A.

This is a standalone mp.spawn script, not a default pytest case. The filename
avoids the ``test_*.py`` pattern so collection does not import torch_npu.

Run:

    AFD_TEST_DEVICES=2,3 python tests/npu/a2e_e2a_a5.py

Environment:
    AFD_TEST_DEVICES  physical NPU ids, default ``2,3``
    AFD_TEST_E        expert/FFN rank count, default 1
    AFD_TEST_A        attention rank count, default same as E
    AFD_TEST_WORLD    HCCL world size, default E + A
    AFD_TEST_PORT     MASTER_PORT, default 29601
    AFD_TEST_QUANT_MODE  0: BF16 A2E/E2A; 4: MXFP8 A2E byte transport only
"""

import os

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

# afd registers a2e/e2a in torch.ops.afd_ascend via this extension. Each
# mp.spawn child is a fresh interpreter, so import it in every process.
# ensure_cam_p2p_ops_available() also sets AFD_CUST_OPAPI_LIB_PATH and the
# vendor paths so the aclnnA2e/aclnnE2a symbols are resolvable at runtime.
from afd_plugin.compat.npu.ops import ensure_cam_p2p_ops_available

MAX_MXFP8_RANKS = 64

ensure_cam_p2p_ops_available()
import afd_plugin._C_ascend  # noqa: E402, F401


class A2eE2aModule(torch.nn.Module):
    def forward(
        self,
        x,
        expert_ids,
        scales,
        batch_size,
        hidden_size,
        topk,
        expert_rank_size,
        attention_rank_size,
        rank,
        group_ep,
        aiv_num,
        x_scale=None,
        quant_mode=0,
    ):
        is_attention_side = rank >= expert_rank_size

        if quant_mode == 4:
            return torch.ops.afd_ascend.a2e(
                x=x,
                expert_ids=expert_ids,
                scales=scales,
                batch_size=batch_size,
                hidden_size=hidden_size,
                topk=topk,
                expert_rank_size=expert_rank_size,
                attention_rank_size=attention_rank_size,
                rank=rank,
                group_ep=group_ep,
                aiv_num=aiv_num,
                compute_gate=1,
                x_scale=x_scale,
                quant_mode=quant_mode,
            )
        if quant_mode != 0:
            raise ValueError("AFD_TEST_QUANT_MODE must be 0 or 4")

        if is_attention_side:
            # Attention side: send data to MOE side via A2E.
            a2e_output = torch.ops.afd_ascend.a2e(
                x=x,
                expert_ids=expert_ids,
                scales=scales,
                batch_size=batch_size,
                hidden_size=hidden_size,
                topk=topk,
                expert_rank_size=expert_rank_size,
                attention_rank_size=attention_rank_size,
                rank=rank,
                group_ep=group_ep,
                aiv_num=aiv_num,
                compute_gate=1,
            )
            (
                expand_x,
                simulate_expert_ids,
                simulate_expert_scales,
                atten_batch_size,
                x_active_mask_out,
            ) = a2e_output

            # Attention side: receive data back from MOE side via E2A.
            e2a_output = torch.ops.afd_ascend.e2a(
                expand_x=x,
                atten_batch_size=atten_batch_size,
                batch_size=batch_size,
                hidden_size=hidden_size,
                topk=topk,
                expert_rank_size=expert_rank_size,
                attention_rank_size=attention_rank_size,
                rank=rank,
                group_ep=group_ep,
                aiv_num=aiv_num,
            )

            return (
                e2a_output,
                expand_x,
                simulate_expert_ids,
                simulate_expert_scales,
                atten_batch_size,
                x_active_mask_out,
            )

        dummy_x = torch.empty(0, hidden_size, dtype=x.dtype, device=x.device)
        dummy_expert_ids = torch.empty(0, topk, dtype=torch.int32, device=x.device)
        dummy_scales = torch.empty(0, topk, dtype=torch.float, device=x.device)

        a2e_output = torch.ops.afd_ascend.a2e(
            x=dummy_x,
            expert_ids=dummy_expert_ids,
            scales=dummy_scales,
            batch_size=batch_size,
            hidden_size=hidden_size,
            topk=topk,
            expert_rank_size=expert_rank_size,
            attention_rank_size=attention_rank_size,
            rank=rank,
            group_ep=group_ep,
            aiv_num=aiv_num,
            compute_gate=1,
        )
        (
            expand_x,
            simulate_expert_ids,
            simulate_expert_scales,
            atten_batch_size,
            x_active_mask_out,
        ) = a2e_output

        e2a_output = torch.ops.afd_ascend.e2a(
            expand_x=expand_x,
            atten_batch_size=atten_batch_size,
            batch_size=batch_size,
            hidden_size=hidden_size,
            topk=topk,
            expert_rank_size=expert_rank_size,
            attention_rank_size=attention_rank_size,
            rank=rank,
            group_ep=group_ep,
            aiv_num=aiv_num,
        )

        return (
            e2a_output,
            expand_x,
            simulate_expert_ids,
            simulate_expert_scales,
            atten_batch_size,
            x_active_mask_out,
        )


def gen_x(rank, batch_size, hidden_size):
    """Generate input tensor data."""
    return [
        rank * batch_size + i + 1 for i in range(batch_size) for _ in range(hidden_size)
    ]


def gen_expert_ids(rank, batch_size, topk, expert_rank_size):
    """Generate expert indices data."""
    arr = [0] * (batch_size * topk)
    for i in range(batch_size):
        for j in range(topk):
            arr[i * topk + j] = (rank + i + j) % expert_rank_size
    return arr


def gen_scales(batch_size, topk):
    """Generate scaling factors data."""
    return [1.0 / topk] * (batch_size * topk)


def run_once(local_rank_id, ep_world_size):
    """Single run test function (1A1F by default; scale via env)."""
    devices = [
        int(d) for d in os.environ.get("AFD_TEST_DEVICES", "2,3").split(",") if d != ""
    ]
    assert len(devices) >= ep_world_size, (
        f"Need at least {ep_world_size} devices via AFD_TEST_DEVICES, got {devices}"
    )
    physical_dev = devices[local_rank_id]

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("AFD_TEST_PORT", "29601")
    rank = local_rank_id
    world_size = ep_world_size

    torch.npu.set_device(physical_dev)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)

    # Test parameters. Default is 1A1F (expert_rank_size=1, attention_rank_size=1).
    batch_size = 16
    hidden_size = 512
    topk = 2
    expert_rank_size = int(os.environ.get("AFD_TEST_E", "1"))
    attention_rank_size = int(os.environ.get("AFD_TEST_A", expert_rank_size))
    aiv_num = 4
    data_type = torch.bfloat16

    is_attention_side = rank >= expert_rank_size

    # Communication domain: a single group of both ranks (1 EP + 1 Attn).
    ep_ranks_list = list(range(world_size))
    ep_group = dist.new_group(backend="hccl", ranks=ep_ranks_list)
    ep_hcomm_info = ep_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    torch.npu.synchronize()

    if is_attention_side:
        x_data = np.array(gen_x(rank, batch_size, hidden_size)).reshape(
            batch_size, hidden_size
        )
        x_tensor = torch.tensor(x_data, dtype=data_type, device="npu")

        expert_ids_data = np.array(
            gen_expert_ids(rank, batch_size, topk, expert_rank_size)
        ).reshape(batch_size, topk)
        expert_ids_tensor = torch.tensor(
            expert_ids_data, dtype=torch.int32, device="npu"
        )

        scales_data = np.array(gen_scales(batch_size, topk)).reshape(batch_size, topk)
        scales_tensor = torch.tensor(scales_data, dtype=torch.float, device="npu")
    else:
        x_tensor = torch.empty(0, hidden_size, dtype=data_type, device="npu")
        expert_ids_tensor = torch.empty(0, topk, dtype=torch.int32, device="npu")
        scales_tensor = torch.empty(0, topk, dtype=torch.float, device="npu")

    mod = A2eE2aModule().npu()

    quant_mode = int(os.environ.get("AFD_TEST_QUANT_MODE", "0"))
    if quant_mode == 4:
        assert (
            expert_rank_size > 0
            and attention_rank_size >= expert_rank_size
            and (attention_rank_size % expert_rank_size == 0)
        ), "MXFP8 requires Attention rank count to be a positive multiple of FFN ranks"
        assert attention_rank_size <= expert_rank_size * 6, (
            "MXFP8 supports at most 6 Attention ranks per FFN rank"
        )
        assert expert_rank_size + attention_rank_size <= MAX_MXFP8_RANKS, (
            f"MXFP8 supports at most {MAX_MXFP8_RANKS} total ranks"
        )
        assert world_size == expert_rank_size + attention_rank_size, (
            "MXFP8 requires WORLD to equal E + A"
        )
        scale_width = (hidden_size + 31) // 32
        rank_ratio = attention_rank_size // expert_rank_size
        # A receiver gathers one chunk per paired Attention rank; its operator
        # batch_size is the total row count (ratio x per-sender rows).
        if is_attention_side:
            sender_ranks = [rank]
            a2e_batch_size = batch_size
        else:
            sender_ranks = [
                rank + (index + 1) * expert_rank_size for index in range(rank_ratio)
            ]
            a2e_batch_size = batch_size * rank_ratio

        # This operator test only transports expert ids; no expert executes.
        # Declare a generous logical expert space so sender, row and slot all
        # map to unique legal ids regardless of the FFN rank count.
        logical_expert_count = max(256, world_size * batch_size * topk)

        def routing_ids(sender_rank):
            """Distinguishable legal ids for every sender row and slot."""
            return [
                ((sender_rank * batch_size + row) * topk + slot) % logical_expert_count
                for row in range(batch_size)
                for slot in range(topk)
            ]

        def routing_scales(sender_rank):
            """Distinguishable routing weights so row order is observable."""
            return [
                float(sender_rank + 1) + (row * topk + slot + 1) / 1000.0
                for row in range(batch_size)
                for slot in range(topk)
            ]

        # Expected FFN row order follows the kernel's strided mapping:
        # FFN rank f receives senders f + (i + 1) * ffn_size.
        expected_x = torch.cat(
            [
                ((torch.arange(batch_size * hidden_size) + sender_rank) % 127)
                .to(torch.uint8)
                .reshape(batch_size, hidden_size)
                for sender_rank in sender_ranks
            ]
        )
        expected_scale = torch.cat(
            [
                ((torch.arange(batch_size * scale_width) + sender_rank) % 32 + 112)
                .to(torch.uint8)
                .reshape(batch_size, scale_width)
                for sender_rank in sender_ranks
            ]
        )
        expected_ids_rows = [
            value for sender_rank in sender_ranks for value in routing_ids(sender_rank)
        ]
        expected_weight_rows = [
            value
            for sender_rank in sender_ranks
            for value in routing_scales(sender_rank)
        ]
        expected_ids = torch.tensor(expected_ids_rows, dtype=torch.int32).reshape(
            batch_size * len(sender_ranks), topk
        )
        expected_weights = torch.tensor(
            expected_weight_rows, dtype=torch.float32
        ).reshape(batch_size * len(sender_ranks), topk)
        if is_attention_side:
            sender_ids = torch.tensor(
                routing_ids(rank), dtype=torch.int32, device="npu"
            ).reshape(batch_size, topk)
            sender_scales = torch.tensor(
                routing_scales(rank), dtype=torch.float32, device="npu"
            ).reshape(batch_size, topk)
        atten_batch_size_out = None
        for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            if is_attention_side:
                x_tensor = expected_x.to("npu").view(fp8_dtype)
                x_scale = expected_scale.to("npu").view(torch.float8_e8m0fnu)
                # Keep the same call count on both roles; senders pass their
                # own scale for both iterations.
                scale_inputs = (x_scale, x_scale)
                expert_ids_arg = sender_ids
                scales_arg = sender_scales
            else:
                x_tensor = torch.empty((0, hidden_size), dtype=fp8_dtype, device="npu")
                x_scale = torch.empty(
                    (0, scale_width), dtype=torch.float8_e8m0fnu, device="npu"
                )
                # Cover the production path (x_scale omitted) and the empty
                # E8M0 receiver tensor.
                scale_inputs = (None, x_scale)
                expert_ids_arg = expert_ids_tensor
                scales_arg = scales_tensor
            for compute_gate in (0, 1):
                for x_scale_arg in scale_inputs:
                    output = torch.ops.afd_ascend.a2e(
                        x_tensor,
                        expert_ids_arg,
                        scales_arg,
                        a2e_batch_size,
                        hidden_size,
                        topk,
                        expert_rank_size,
                        attention_rank_size,
                        rank,
                        ep_hcomm_info,
                        aiv_num,
                        compute_gate,
                        x_scale=x_scale_arg,
                        quant_mode=4,
                    )
                    torch.npu.synchronize()
                    assert len(output) == 6
                    assert output[0].dtype == fp8_dtype
                    assert output[1].dtype == torch.int32
                    assert output[2].dtype == torch.float32
                    assert output[5].dtype == torch.float8_e8m0fnu
                    atten_batch_size_out = output[3]
                    if not is_attention_side:
                        assert torch.equal(
                            output[0].view(torch.uint8).cpu(), expected_x
                        )
                        assert torch.equal(
                            output[5].view(torch.uint8).cpu(), expected_scale
                        )
                        if compute_gate == 1:
                            assert tuple(output[1].shape) == (
                                batch_size * len(sender_ranks),
                                topk,
                            )
                            assert torch.equal(output[1].cpu(), expected_ids), (
                                f"Rank {rank} dev{physical_dev}: routing ids mismatch "
                                f"(compute_gate=1, ratio={rank_ratio})"
                            )
                            assert torch.equal(output[2].cpu(), expected_weights), (
                                f"Rank {rank} dev{physical_dev}: routing weights "
                                f"mismatch (compute_gate=1, ratio={rank_ratio})"
                            )
                    else:
                        assert tuple(output[0].shape) == (1, 1)
                        assert tuple(output[5].shape) == (1, 1)
                    dist.barrier()

        # E2A BF16 return: FFN sends one chunk per paired Attention rank. Row
        # columns carry the destination rank and row index so swaps are visible.
        def return_chunk(attention_rank):
            chunk = torch.zeros((batch_size, hidden_size), dtype=torch.bfloat16)
            for row in range(batch_size):
                chunk[row, 0] = float(attention_rank)
                chunk[row, 1] = float(row)
            return chunk

        if is_attention_side:
            expected_return = return_chunk(rank)
            e2a_output = torch.ops.afd_ascend.e2a(
                torch.empty(
                    (batch_size, hidden_size), dtype=torch.bfloat16, device="npu"
                ),
                atten_batch_size_out,
                batch_size,
                hidden_size,
                topk,
                expert_rank_size,
                attention_rank_size,
                rank,
                ep_hcomm_info,
                aiv_num,
            )
        else:
            return_rows = torch.cat(
                [
                    return_chunk(rank + (index + 1) * expert_rank_size)
                    for index in range(rank_ratio)
                ]
            ).to("npu")
            e2a_output = torch.ops.afd_ascend.e2a(
                return_rows,
                atten_batch_size_out,
                a2e_batch_size,
                hidden_size,
                topk,
                expert_rank_size,
                attention_rank_size,
                rank,
                ep_hcomm_info,
                aiv_num,
            )
        torch.npu.synchronize()
        assert e2a_output.dtype == torch.bfloat16
        if is_attention_side:
            assert tuple(e2a_output.shape) == (batch_size, hidden_size)
            assert torch.equal(e2a_output.cpu(), expected_return), (
                f"Rank {rank} dev{physical_dev}: E2A BF16 return mismatch "
                f"(ratio={rank_ratio})"
            )
        else:
            assert tuple(e2a_output.shape) == (1, 1)
        dist.barrier()
        print(
            f"Rank {rank} (dev{physical_dev}): MXFP8 A2E bytes/routing match "
            f"and E2A BF16 return match "
            f"(E4M3/E5M2, gate=0/1, ratio={rank_ratio}, x_scale=None covered on FFN)"
        )
        dist.destroy_process_group()
        return
    if quant_mode != 0:
        raise ValueError("AFD_TEST_QUANT_MODE must be 0 or 4")

    (
        e2a_output,
        expand_x,
        simulate_expert_ids,
        simulate_expert_scales,
        atten_batch_size,
        x_active_mask_out,
    ) = mod(
        x=x_tensor,
        expert_ids=expert_ids_tensor,
        scales=scales_tensor,
        batch_size=batch_size,
        hidden_size=hidden_size,
        topk=topk,
        expert_rank_size=expert_rank_size,
        attention_rank_size=attention_rank_size,
        rank=rank,
        group_ep=ep_hcomm_info,
        aiv_num=aiv_num,
    )

    torch.npu.synchronize()

    if is_attention_side:
        print(
            f"Attention Side Rank {rank} (dev{physical_dev}): "
            "A2E-E2A sample run completed!"
        )
        print(f"  Input shape: {x_tensor.shape}")
        print(f"  E2A output shape: {e2a_output.shape}")
        assert e2a_output.shape == x_tensor.shape, (
            f"E2A output shape mismatch: {e2a_output.shape} vs {x_tensor.shape}"
        )
        assert torch.allclose(e2a_output, x_tensor, atol=1e-3), (
            "E2A output does not match input x"
        )
        print("  Input and output are consistent!")
    else:
        print(
            f"MOE Side Rank {rank} (dev{physical_dev}): A2E-E2A sample run completed!"
        )
        print(f"  A2E expand_x shape: {expand_x.shape}")
        print(f"  A2E simulate_expert_ids shape: {simulate_expert_ids.shape}")
        print(f"  A2E simulate_expert_scales shape: {simulate_expert_scales.shape}")
        print(f"  A2E atten_batch_size shape: {atten_batch_size.shape}")
        print(f"  A2E x_active_mask_out shape: {x_active_mask_out.shape}")

    dist.destroy_process_group()


if __name__ == "__main__":
    e = int(os.environ.get("AFD_TEST_E", "1"))
    a = int(os.environ.get("AFD_TEST_A", e))
    ep_world_size = int(os.environ.get("AFD_TEST_WORLD", e + a))  # default 1A1F
    devices = os.environ.get("AFD_TEST_DEVICES", "2,3")
    if len([d for d in devices.split(",") if d]) < ep_world_size:
        print(
            f"Need >= {ep_world_size} devices for world_size={ep_world_size}; "
            "set AFD_TEST_DEVICES."
        )
        raise SystemExit(1)
    print("A2E-E2A A5 sample started!")
    print(f"Running with {ep_world_size} ranks (E={e}, A={a}), devices={devices}")
    mp.spawn(run_once, args=(ep_world_size,), nprocs=ep_world_size, join=True)
    print("A2E-E2A A5 sample completed successfully!")

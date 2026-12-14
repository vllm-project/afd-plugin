# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Run the pinned DeepEP-Ascend reference on a role-padded A/F workload."""

import argparse
import hashlib
import json
import os
from ctypes import CDLL, byref, c_int32, c_size_t, create_string_buffer
from datetime import timedelta
from pathlib import Path

import deep_ep
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from deep_ep.utils.math import per_token_cast_to_fp8
from deep_ep.utils.testing import _device_busy, flush_l2_cache

HIDDEN = 4096
TOPK = 6
ACTIVE_EXPERTS = 256
STORAGE_EXPERTS = 512
ALIGNMENT = 32
SHAPE_TOKENS = 2048
VERIFICATION_CHUNK = 512
LAYER = 1


def emit(event, rank, **fields):
    print(json.dumps({"event": event, "rank": rank, **fields}), flush=True)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def loaded_providers():
    prefixes = (
        "libhcomm.so",
        "libascendcl.so",
        "libtopoaddrinfo.so",
        "libascend_hal.so",
    )
    maps = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
    return sorted(
        {
            fields[-1]
            for line in maps
            if (fields := line.split(maxsplit=5))
            and fields[-1].startswith("/")
            and Path(fields[-1]).name.startswith(prefixes)
        }
    )


def layer1_topology():
    acl = CDLL("libascendcl.so")
    topo = CDLL("libtopoaddrinfo.so")
    user_id, physical = c_int32(), c_int32()
    size = c_size_t()
    if acl.aclrtGetDevice(byref(user_id)) or acl.aclrtGetPhyDevIdByUserDevId(
        user_id, byref(physical)
    ):
        raise RuntimeError("Cannot resolve the actual physical device")
    if topo.TopoAddrInfoGetSize(physical, byref(size)) or not size.value:
        raise RuntimeError("Cannot query the physical device topology")
    buf = create_string_buffer(size.value)
    if topo.TopoAddrInfoGet(physical, buf, byref(size)):
        raise RuntimeError("Cannot read the physical device topology")
    ranks = json.loads(buf.value)["rank_list"]
    rank = (
        ranks[0]
        if len(ranks) == 1
        else next(r for r in ranks if int(r.get("device_id", -1)) == physical.value)
    )
    layer = next(n for n in rank["level_list"] if int(n["net_layer"]) == LAYER)
    address = layer["rank_addr_list"][0]
    if (
        layer["net_type"] != "CLOS"
        or address["addr_type"] != "EID"
        or len(bytes.fromhex(address["addr"])) != 16
    ):
        raise RuntimeError("Numeric Layer 1 is not a valid CLOS EID")
    return {
        "physical_device": physical.value,
        "net_layer": LAYER,
        "plane": address["plane_id"],
        "instance": layer["net_instance_id"],
        "eid_sha256": hashlib.sha256(bytes.fromhex(address["addr"])).hexdigest(),
    }


def route_table(tokens, sources):
    k = torch.arange(TOPK, device=tokens.device)
    target = (tokens[:, None] + (k >= TOPK // 2)) % sources
    expert = (tokens[:, None] // ALIGNMENT + 17 * k) % (ACTIVE_EXPERTS // sources)
    return target, expert


def activation(tokens, source, hidden_axis):
    return (
        ((tokens[:, None] % 37) * 5 + 7 * source[:, None] + hidden_axis % 257 - 128)
        / 64
    ).bfloat16()


def preweighted(tokens, source, expert, route, hidden_axis):
    scalar = expert[:, None] % 5 + tokens[:, None] % 3 + source[:, None] + 1
    return ((scalar + hidden_axis % 2).float() * ((route[:, None] + 1) / 32)).bfloat16()


def pack_activation(x, fp8, col_major=False):
    if not fp8:
        return x
    values, sf = per_token_cast_to_fp8(x)
    sf = sf.view(torch.int16)
    if col_major:
        sf = sf.T.contiguous().T
    return values, sf


def build_dispatch_input(tokens, source, hidden_axis, fp8, sf_layout):
    """Materialize only the final input and a bounded activation scratch tile."""
    if tokens.numel() <= SHAPE_TOKENS:
        return pack_activation(
            activation(tokens, source, hidden_axis), fp8, sf_layout == "col"
        )
    shape = (tokens.numel(), hidden_axis.numel())
    features = torch.empty(
        shape,
        dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
        device=tokens.device,
    )
    scales = None
    for begin in range(0, tokens.numel(), VERIFICATION_CHUNK):
        tile = slice(begin, begin + VERIFICATION_CHUNK)
        chunk = pack_activation(
            activation(tokens[tile], source[tile], hidden_axis), fp8
        )
        if fp8:
            x, sf = chunk
            if scales is None:
                scales = sf.new_empty((tokens.numel(), sf.size(1)))
            features[tile].view(torch.uint8).copy_(x.view(torch.uint8))
            scales[tile].copy_(sf)
        else:
            features[tile].copy_(chunk)
    if fp8:
        assert scales is not None
        return features, scales.T.contiguous().T if sf_layout == "col" else scales
    return features


def verify_dispatch(result, rank, sources, tokens, hidden_axis, fp8, sf_layout):
    expanded, _, weights, handle = result
    rx, sf = expanded if fp8 else (expanded, None)
    pair_counts = [tokens if sources == 2 else tokens // 2] * sources + [0] * sources
    if rank < sources:
        pair_counts = [0] * (2 * sources)
    expected_prefix = torch.tensor(pair_counts).cumsum(0).tolist()
    if handle.psum_num_recv_tokens_per_rank.cpu().tolist() != expected_prefix:
        raise AssertionError(f"rank {rank}: wrong per-source deduplicated records")

    raw_counts = handle.num_unaligned_recv_tokens_per_expert.cpu().long()
    e_local = ACTIVE_EXPERTS // sources
    all_t = torch.arange(tokens)
    target, expert = route_table(all_t, sources)
    expected_counts = sources * torch.bincount(
        expert[target == rank - sources], minlength=e_local
    )
    aligned = (expected_counts + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    torch.testing.assert_close(raw_counts, expected_counts, rtol=0, atol=0)
    if rx.size(0) != int(aligned.sum()):
        raise AssertionError(f"rank {rank}: wrong physical DR rows")
    expected_rx_type = torch.float8_e4m3fn if fp8 else torch.bfloat16
    if rx.dtype != expected_rx_type:
        raise AssertionError(f"rank {rank}: wrong output activation dtype")
    if fp8:
        expected_stride = (
            (1, max(rx.size(0), 1)) if sf_layout == "col" else (sf.size(1), 1)
        )
        if sf.dtype != torch.int16 or (
            rx.size(0) > 0 and sf.stride() != expected_stride
        ):
            raise AssertionError(
                f"rank {rank}: wrong SF layout {sf.dtype}/{sf.stride()}"
            )

    metadata = handle.recv_src_metadata[: sum(pair_counts)].cpu().long()
    source_ids, token_ids = metadata[:, -2] // tokens, metadata[:, -2] % tokens
    wanted = torch.cat(
        [
            all_t[
                (all_t % sources == rank - sources)
                | ((all_t + 1) % sources == rank - sources)
            ]
            + src * tokens
            for src in range(sources)
        ]
    )
    torch.testing.assert_close(metadata[:, -2].sort().values, wanted, rtol=0, atol=0)
    token_targets, token_experts = route_table(token_ids, sources)
    slots = metadata[:, :TOPK]
    valid = token_targets == rank - sources
    torch.testing.assert_close(slots >= 0, valid, rtol=0, atol=0)
    last_k = (valid * (torch.arange(TOPK) + 1)).amax(-1) - 1
    torch.testing.assert_close(metadata[:, -1], last_k, rtol=0, atol=0)
    record, route = valid.nonzero(as_tuple=True)
    row = slots[record, route]
    chosen_expert = token_experts[record, route]
    start = aligned.cumsum(0) - aligned
    if not bool(
        (
            (row >= start[chosen_expert])
            & (row < (start + expected_counts)[chosen_expert])
        ).all()
    ):
        raise AssertionError(f"rank {rank}: a routed row missed its expert interval")
    if row.unique().numel() != row.numel() or row.numel() != int(expected_counts.sum()):
        raise AssertionError(f"rank {rank}: incorrect number of distinct routed rows")

    npu = rx.device
    output = torch.zeros(rx.shape, dtype=torch.bfloat16, device=npu)
    for offset in range(0, row.numel(), VERIFICATION_CHUNK):
        section = slice(offset, offset + VERIFICATION_CHUNK)
        rid, rr = record[section], route[section]
        src = source_ids[rid].to(npu)
        t = token_ids[rid].to(npu)
        dst = row[section].to(npu)
        reference = pack_activation(activation(t, src, hidden_axis), fp8)
        if fp8:
            ref_x, ref_sf = reference
            torch.testing.assert_close(
                rx.view(torch.uint8)[dst].cpu(),
                ref_x.view(torch.uint8).cpu(),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(sf[dst].cpu(), ref_sf.cpu(), rtol=0, atol=0)
        else:
            torch.testing.assert_close(rx[dst].cpu(), reference.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            weights[dst].cpu().reshape(-1), (rr + 1) / 32, rtol=0, atol=0
        )
        output[dst] = preweighted(
            t, src, chosen_expert[section].to(npu), rr.to(npu), hidden_axis
        )
    emit(
        "workload",
        rank,
        receive_records=pair_counts,
        valid_rows=int(expected_counts.sum()),
        physical_rows=rx.size(0),
        expert_counts=expected_counts.tolist(),
        sf_stride=None if sf is None else sf.stride(),
    )
    return output, weights, handle


def verify_combine(
    actual, actual_weights, weights, tokens, source, experts, hidden, is_a
):
    if tuple(actual.shape) != (tokens.numel(), hidden.numel()):
        raise AssertionError("Native CR returned the wrong output shape")
    for begin in range(0, tokens.numel(), VERIFICATION_CHUNK):
        tile = slice(begin, begin + VERIFICATION_CHUNK)
        want = torch.zeros_like(actual[tile], dtype=torch.float32)
        if is_a:
            for k in range(TOPK):
                want += preweighted(
                    tokens[tile],
                    source[tile],
                    experts[tile, k],
                    torch.full_like(tokens[tile], k),
                    hidden,
                ).float()
        torch.testing.assert_close(
            actual[tile].cpu(), want.bfloat16().cpu(), rtol=0, atol=0
        )
    if is_a:
        torch.testing.assert_close(actual_weights.cpu(), weights.cpu(), rtol=0, atol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bf16", "fp8"), required=True)
    parser.add_argument("--sf-layout", choices=("row", "col"), default="row")
    parser.add_argument("--rows", type=int, default=SHAPE_TOKENS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--aiv", type=int, choices=(32, 64), default=64)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cold-l2", action="store_true")
    args = parser.parse_args()
    fp8 = args.dtype == "fp8"
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if (
        world not in (4, 8)
        or args.rows < world // 2
        or args.rows % (world // 2)
        or args.warmup < 0
        or args.samples < 1
    ):
        raise ValueError(
            "Expected world 4/8, rows divisible by the source count, and valid sample "
            "counts"
        )
    sources = world // 2
    torch.npu.set_device(local)
    device = torch.device(f"npu:{local}")
    info = layer1_topology()
    aiv = deep_ep._C.get_num_vec_cores()
    aic = deep_ep._C.get_num_ai_cores()
    if aiv % aic or args.aiv > aiv or args.aiv % (aiv // aic):
        raise ValueError(
            f"Cannot map {args.aiv} AIVs to this device's {aiv}/{aic} cores"
        )
    sms = args.aiv // (aiv // aic)
    emit(
        "identity",
        rank,
        world=world,
        dtype=args.dtype,
        rows=args.rows,
        hidden=HIDDEN,
        topk=TOPK,
        expert_alignment=ALIGNMENT,
        aiv=args.aiv,
        sms=sms,
        sf_layout=args.sf_layout,
        extension=deep_ep._C.__file__,
        extension_sha256=file_sha256(deep_ep._C.__file__),
        runner_sha256=file_sha256(__file__),
        cold_l2=args.cold_l2,
        providers=loaded_providers(),
        **info,
    )
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    cols = torch.arange(HIDDEN, device=device)
    is_a = rank < sources
    t = torch.arange(args.rows if is_a else 1, device=device)
    src = torch.full_like(t, rank)
    targets, experts = route_table(t, sources)
    if is_a:
        indices = ACTIVE_EXPERTS + (ACTIVE_EXPERTS // sources) * targets + experts
        weights = (
            ((torch.arange(TOPK, device=device) + 1) / 32)
            .expand(t.numel(), -1)
            .contiguous()
        )
        operands = build_dispatch_input(t, src, cols, fp8, args.sf_layout)
    else:
        indices = torch.full((1, TOPK), -1, device=device, dtype=torch.int64)
        weights = torch.zeros((1, TOPK), device=device)
        zero = torch.zeros((1, HIDDEN), device=device, dtype=torch.bfloat16)
        operands = pack_activation(zero, fp8, args.sf_layout == "col")
    buffer = deep_ep.EPBuffer(
        dist.group.WORLD,
        num_max_tokens_per_rank=args.rows,
        hidden=HIDDEN,
        num_topk=TOPK,
        use_fp8_dispatch=fp8,
        allow_hybrid_mode=False,
        explicitly_destroy=True,
    )
    previous = deep_ep._C.set_barrier_in_prologue(True)
    try:

        def dispatch():
            event = buffer.dispatch(
                x=operands,
                topk_idx=indices,
                topk_weights=weights,
                num_experts=STORAGE_EXPERTS,
                num_max_tokens_per_rank=args.rows,
                num_sms=sms,
                expert_alignment=ALIGNMENT,
                do_cpu_sync=True,
                do_expand=True,
                do_zero_padding=True,
                defer_epilogue=True,
                async_with_compute_stream=True,
                do_handle_copy=False,
                use_tma_aligned_col_major_sf=args.sf_layout == "col",
            )
            if args.cold_l2:
                flush_l2_cache()
            return event.current_stream_wait(release_handle=True)

        first = dispatch()
        torch.npu.synchronize()
        raw, recv_weights, handle = verify_dispatch(
            first, rank, sources, args.rows, cols, fp8, args.sf_layout
        )
        del first

        def combine():
            event = buffer.combine(
                x=raw,
                handle=handle,
                topk_weights=recv_weights,
                num_sms=sms,
                async_with_compute_stream=True,
                defer_epilogue=True,
            )
            if args.cold_l2:
                flush_l2_cache()
            return event.current_stream_wait(release_handle=True)

        actual, actual_weights = combine()
        torch.npu.synchronize()
        verify_combine(actual, actual_weights, weights, t, src, experts, cols, is_a)
        del actual, actual_weights
        if not args.verify_only:
            for phase, fn in (("dispatch", dispatch), ("combine", combine)):
                for _ in range(args.warmup):
                    fn()
                torch.npu.synchronize()
                buffer.barrier()
                for _ in range(args.samples):
                    if args.cold_l2:
                        flush_l2_cache()
                    _device_busy()
                    buffer.barrier()
                    fn()
                torch.npu.synchronize()
                emit(
                    "profile",
                    rank,
                    phase=phase,
                    preflight=1,
                    warmup=args.warmup,
                    samples=args.samples,
                    barrier_in_prologue=True,
                )
    finally:
        deep_ep._C.set_barrier_in_prologue(previous)
        buffer.destroy()
        dist.destroy_process_group()
    emit("complete", rank, status="PASS")


if __name__ == "__main__":
    main()

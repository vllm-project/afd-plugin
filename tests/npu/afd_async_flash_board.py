# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Isolate the 950 Flash Attention dependencies and HCCL before model serving."""

import argparse
import ctypes
import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace


def dsa_builder(device, ratio, *, indexer=False):
    """Instantiate the pinned builder with one layer and a BF16 paged KV cache."""
    import torch
    import vllm_ascend.ops  # noqa: F401 -- same import order as the worker
    from transformers import DeepseekV4Config
    from vllm.config import CUDAGraphMode
    from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
    from vllm_ascend.attention.dsa_v1 import (
        AscendDSAAttentionMetadataBuilder,
        AscendDSAIndexerMetadataBuilder,
        AscendDSASWAMetadataBuilder,
    )
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

    layer = "model.layers.0.self_attn"
    hf = DeepseekV4Config()
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, get_head_size=lambda: hf.head_dim),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=4),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            static_forward_context={layer: torch.nn.Module()},
        ),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        speculative_config=None,
    )
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        tokens_per_state=ratio,
    )
    if not get_dsa_attn_kv_plan(cfg, ratio).uses_sparse_flash_mla:
        raise RuntimeError("This A5 BF16 test requires the SparseFlashMla cache plan")
    cls = (
        AscendDSAIndexerMetadataBuilder
        if indexer
        else (
            AscendDSASWAMetadataBuilder
            if ratio == 1
            else AscendDSAAttentionMetadataBuilder
        )
    )
    return cls(spec, [layer], cfg, device)


def cached_sas(builder, published, starts, lengths):
    # A sibling group can publish first. Exercise the native builder write and
    # consume its returned tensor, including the variant used by the eager path.
    layer = builder.cache_group_key
    cache = {("sas", layer, 127, 0, False): published}
    return builder._build_sas_metadata(
        cache, layer, starts, lengths, 4, 4, None, None, 127, 0, False
    )


def check_dsa_buffers():
    """Check installed builders and both generations of a cached payload on CPU."""
    import torch

    device = torch.device("cpu")
    starts = torch.tensor([0, 4], dtype=torch.int32)
    lengths = starts[1:]
    # Word counts observed on the device; independent of native Python constants.
    qli = torch.arange(1024, dtype=torch.int32)
    for ratio in (1, 4, 128):
        builder = dsa_builder(device, ratio)
        for deferred in (False, True):
            if deferred:
                builder.enable_device_metadata()
            for words in (1024, 2048):
                sas = torch.arange(words, dtype=torch.int32)
                first = cached_sas(builder, sas, starts, lengths)
                torch.testing.assert_close(first, sas, rtol=0, atol=0)
                updated = cached_sas(builder, sas + words, starts, lengths)
                torch.testing.assert_close(updated, sas + words, rtol=0, atol=0)
                if first.data_ptr() != updated.data_ptr():
                    raise RuntimeError("Repeated SAS publication changed its address")
        print(f"BF16 KV ratio={ratio} SAS=1024/2048 int32 checked", flush=True)
    builder = dsa_builder(device, 4, indexer=True)
    for published in (qli, qli + 1024):
        result = builder._build_qli_metadata({"qli": published}, starts, lengths, 4, 4)
        torch.testing.assert_close(result, published, rtol=0, atol=0)
    print(f"{type(builder).__name__} QLI={result.numel()} int32", flush=True)


def capabilities():
    import torch
    from vllm_ascend.utils import enable_custom_op

    from afd_plugin.compat.npu.afd_async_mxfp_stack import (
        afd_async_worker_environment,
        check_afd_async_mxfp_stack,
        load_afd_async_attention_extension,
        load_afd_async_ffn_extension,
    )

    print(json.dumps(check_afd_async_mxfp_stack()), flush=True)
    if os.environ.get("AFD_CHECK_MOUNTED_URMA") == "1":
        for library in (
            "/usr/lib64/liburma.so",
            "/usr/lib64/liburma_common.so",
            "/usr/lib64/urma/liburma-udma.so",
            "/usr/lib64/urma/liburma_ubagg.so",
        ):
            ctypes.CDLL(library)
            print(f"Mounted URMA library loaded: {library}", flush=True)
    vendors = afd_async_worker_environment()
    symbols = (
        "aclnnHcPre",
        "aclnnHcPost",
        "aclnnQuantLightningIndexerV2",
        "aclnnVllmAscendQuantLightningIndexerV2Metadata",
        "aclnnSparseFlashMlaMetadata",
        "aclnnSparseAttnSharedkvMetadata",
        "aclnnKvQuantSparseAttnSharedkvMetadata",
        "aclnnRmsNormCast",
    )
    libs = ["libopapi.so"]
    for path in vendors["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep):
        libs.extend(
            str(lib) for lib in sorted((Path(path) / "op_api/lib").glob("*.so"))
        )
    for lib in dict.fromkeys(libs):
        try:
            dll = ctypes.CDLL(lib)
        except OSError as exc:
            print(json.dumps({"library": lib, "load_error": str(exc)}), flush=True)
            continue
        pairs = {
            s: [hasattr(dll, s + suffix) for suffix in ("", "GetWorkspaceSize")]
            for s in symbols
        }
        print(
            json.dumps({"library": lib, "execution_and_workspace": pairs}), flush=True
        )
    extension = load_afd_async_attention_extension(indexed=True)
    load_afd_async_ffn_extension()
    check_dsa_buffers()
    print(
        json.dumps(
            {
                "extension": extension,
                "enable_custom_op": enable_custom_op(),
                "torch": torch.__version__,
            }
        ),
        flush=True,
    )


def attention():
    import torch
    import torch_npu  # noqa: F401
    import vllm_ascend.ops  # noqa: F401 -- initialize native ops in worker import order
    from vllm_ascend.attention import sparse_flash_mla
    from vllm_ascend.device.device_op import DeviceOperator

    from afd_plugin.compat.npu.afd_async_mxfp_stack import (
        load_afd_async_attention_extension,
    )

    torch.npu.set_device(0)
    load_afd_async_attention_extension(indexed=True)
    mult, hidden = 4, 4096
    mix = mult * (mult + 2)
    residual = torch.zeros((1, mult, hidden), dtype=torch.bfloat16, device="npu")
    reduced, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(
        residual,
        torch.zeros((mix, mult * hidden), dtype=torch.float32, device="npu"),
        torch.ones(3, dtype=torch.float32, device="npu"),
        torch.zeros(mix, dtype=torch.float32, device="npu"),
        mult,
        20,
        1e-6,
        1e-6,
    )
    torch.npu.synchronize()
    result = torch.ops._C_ascend.npu_hc_post(
        reduced.unsqueeze(0),
        residual.unsqueeze(0),
        post.unsqueeze(0),
        comb.unsqueeze(0),
    ).squeeze(0)
    torch.npu.synchronize()
    torch.testing.assert_close(result, residual, rtol=0, atol=0)
    print("HcPre/HcPost zero-input roundtrip passed", flush=True)
    tokens, dim, block = 4, 512, 128
    starts = torch.tensor([0, tokens], device="npu", dtype=torch.int32)
    lengths = starts[1:].contiguous()
    kv = torch.ones((1, block, 1, dim), device="npu", dtype=torch.bfloat16)
    table = torch.zeros((1, 1), device="npu", dtype=torch.int32)
    builder = dsa_builder(starts.device, 1)
    for heads in (1, 2, 4, 8):
        common = dict(
            cu_seqlens_q=starts,
            seqused_kv=lengths,
            cmp_ratio=1,
            ori_mask_mode=4,
            ori_win_left=block - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
        )
        inputs = dict(
            **common,
            num_heads_q=heads,
            num_heads_kv=1,
            head_dim=dim,
            batch_size=1,
            max_seqlen_q=tokens,
            max_seqlen_kv=tokens,
            has_ori_kv=True,
            has_cmp_kv=False,
            cmp_mask_mode=3,
        )
        raw = sparse_flash_mla.sparse_flash_mla_metadata(**inputs)
        torch.npu.synchronize()
        print(f"heads={heads} SAS producer={tuple(raw.shape)} {raw.dtype}", flush=True)
        # The producer sizes its output from the die core counts and takes no
        # size argument, so the length is a per-SKU constant: 1024 on a 32
        # cube / 64 vector die, 2048 on a larger one. Require the contract that
        # actually holds everywhere -- int32 and a whole number of 1024-word
        # blocks -- and report the observed length instead of pinning it.
        if (
            raw.ndim != 1
            or raw.dtype != torch.int32
            or not raw.numel()
            or raw.numel() % 1024
        ):
            raise RuntimeError(
                f"SparseFlashMla producer {tuple(raw.shape)}/{raw.dtype}, "
                "expected INT32 with a length that is a multiple of 1024"
            )
        if builder.sas_metadata_buffer.numel() != raw.numel():
            raise RuntimeError(
                "The native builder did not allocate the producer's device width"
            )
        metadata = cached_sas(builder, raw, starts, lengths)
        torch.testing.assert_close(metadata, raw, rtol=0, atol=0)
        print(f"heads={heads} SAS consumer={tuple(metadata.shape)}", flush=True)
        query = torch.zeros((tokens, heads, dim), dtype=torch.bfloat16, device="npu")
        output, _ = sparse_flash_mla.sparse_flash_mla(
            query,
            **common,
            ori_kv=kv,
            ori_block_table=table,
            metadata=metadata,
            sinks=torch.zeros(heads, dtype=torch.float32, device="npu"),
            softmax_scale=dim**-0.5,
        )
        torch.npu.synchronize()
        # Zero logits, unit KV and one zero-valued sink. Causal row i sees i+1 KV rows.
        visible = torch.arange(1, tokens + 1, dtype=torch.float32)
        expected = (
            (visible / (visible + 1)).view(tokens, 1, 1).expand(tokens, heads, dim)
        )
        torch.testing.assert_close(
            output.cpu().float(), expected, rtol=0, atol=torch.finfo(torch.bfloat16).eps
        )
    qli = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        num_heads_q=64,
        num_heads_k=1,
        head_dim=128,
        topk=512,
        quant_mode=DeviceOperator.get_dsa_indexer_quant_mode(),
        cu_seqlens_q=starts,
        seqused_k=lengths // 4,
        cmp_residual_k=lengths % 4,
        batch_size=1,
        max_seqlen_q=tokens,
        max_seqlen_k=tokens // 4,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=4,
        device=str(starts.device),
    )
    torch.npu.synchronize()
    print(f"QLI producer={tuple(qli.shape)} {qli.dtype}", flush=True)
    if qli.shape != (1024,) or qli.dtype != torch.int32:
        raise RuntimeError(
            "QLI metadata does not match the pinned builder's own buffer"
        )
    indexer = dsa_builder(starts.device, 4, indexer=True)
    result = indexer._build_qli_metadata({"qli": qli}, starts, lengths, tokens, tokens)
    torch.testing.assert_close(result, qli, rtol=0, atol=0)


def hccl():
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("hccl", timeout=timedelta(minutes=3))
    try:
        world = dist.get_world_size()
        for dtype in (torch.int32, torch.bfloat16):
            value = torch.tensor(
                [dist.get_rank() + 1], device=f"npu:{local}", dtype=dtype
            )
            dist.all_reduce(value)
            torch.npu.synchronize()
            if value.item() != world * (world + 1) // 2:
                raise AssertionError(
                    f"Incorrect {dtype} HcclAllreduce result on rank {local}"
                )
        print(f"HcclAllreduce passed local_rank={local} world_size={world}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capabilities", "attention", "hccl"))
    stage = parser.parse_args().stage
    {"capabilities": capabilities, "attention": attention, "hccl": hccl}[stage]()

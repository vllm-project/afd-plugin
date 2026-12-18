#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage exact Native EP headers for the experimental A5 registered kernels."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

NATIVE_REVISION = "f5ea3045ba7f5c181b10f804f1eabd572db7b431"
INCLUDE_ROOT = "deep_ep/include/"
DR_HEADER = "deep_ep/impls/ep/dispatch_copy_epilogue.hpp"
DR_BLOB = "8f2e3d37d82c94d3d0b7f57b2d4b47400731326d"
NATIVE_INCLUDE = re.compile(rb"^\s*#include\s*<((?:deep_ep/)[^>]+)>", re.M)
NATIVE_ENTRY = b"__global__ __vector__ void dispatch_copy_epilogue_impl("
AOT_ENTRY = b"__aicore__ __forceinline__ void dispatch_copy_epilogue_impl("
NATIVE_INIT = b"    AscendC::InitSocState();\n\n"
NATIVE_TEMPLATE_END = b"          int64_t kNumTimeoutCycles, bool kDoBarrier = true>\n"
AOT_TEMPLATE_END = (
    b"          int64_t kNumTimeoutCycles, bool kDoBarrier = true, bool kAfdSliced = "
    b"false, bool kAfdDualDa = false>\n"
)
NATIVE_ARG_END = b"    const int recv_sf_hidden_stride\n) {\n"
AOT_ARG_END = (
    b"    const int recv_sf_hidden_stride,\n"
    b"    const __gm__ int* afd_source_begins = nullptr, const uint64_t "
    b"afd_da_window_stride = 0, const unsigned afd_role_mask = 0\n"
    b") {\n"
)
AFD_READ_RECORD = b"""    // AFD prefixes index the compact piece. Only input addresses include the source begin.
    int source_begins[kAfdSliced ? kNumRanks / 2 : 1] = {};
    if constexpr (kAfdSliced) {
        EP_STATIC_ASSERT((kNumRanks >= 4 and kNumRanks <= AfdNativeCapacity::kMaxMembers) and not kDoBarrier and not kCachedMode);
        EP_DEVICE_ASSERT(afd_source_begins != nullptr);
        #pragma unroll
        for (int source = 0; source < kNumRanks / 2; ++source) {
            source_begins[source] =
                AscendC::ReadGmByPassDCache(const_cast<__gm__ int*>(afd_source_begins + source));
        }
    }
    const auto source_record_idx = [&](int rank, int piece_record_idx) __aicore__ {
        if constexpr (kAfdSliced) {
            return source_begins[rank] + piece_record_idx;
        } else {
            return piece_record_idx;
        }
    };

"""  # noqa: E501


def transform_dr(original: bytes) -> bytes:
    blob = hashlib.sha1(
        f"blob {len(original)}\x00".encode("ascii") + original
    ).hexdigest()
    if blob != DR_BLOB:
        raise RuntimeError(f"{DR_HEADER}: expected pinned blob {DR_BLOB}, got {blob}")

    buffer_anchor = (
        b"    const auto num_recv_tokens = psum_num_recv_tokens_per_rank[kNumRanks - "
        b"1];\n"
    )
    source_buffer = b"""    const auto source_rank_buffer = [&](int member) __aicore__ {
        if constexpr (kAfdDualDa) {
            EP_STATIC_ASSERT(not kAfdSliced and not kDoBarrier and not kCachedMode);
            const auto view = layout::BufferLayout(token_layout, kNumRanks, kNumMaxTokensPerRank,
                math::advance_ptr<void>(buffer, (member / (kNumRanks / 2)) * afd_da_window_stride));
            return view.get_rank_buffer(afd::role_source_ordinal(afd_role_mask, member % (kNumRanks / 2)));
        } else {
            return recv_buffer.get_rank_buffer(afd::role_source_ordinal(afd_role_mask, member));
        }
    };
"""  # noqa: E501
    rank_block = (
        b"    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());\n"
    )
    edits = (
        (NATIVE_ENTRY, AOT_ENTRY),
        (
            (
                b"template <int kNumRanks, int kNumExperts, int kNumTopk, int "
                b"kExpertAlignment,"
            ),
            (
                b"template <int kNumRanks, int kFfnRanks, int kNumExperts, int "
                b"kNumTopk, int kExpertAlignment,"
            ),
        ),
        # rank_idx remains the physical owner. Both the vector histogram and
        # per-token gather must subtract the same logical FFN expert base.
        (
            b"EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0);",
            b"EP_STATIC_ASSERT(kNumExperts % kFfnRanks == 0);",
        ),
        (
            b"static constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;",
            b"static constexpr int kNumExpertsPerRank = kNumExperts / kFfnRanks;",
        ),
        (
            b"static_cast<int16_t>(rank_idx * kNumExpertsPerRank)",
            (b"static_cast<int16_t>((rank_idx - kNumRanks / 2) * kNumExpertsPerRank)"),
        ),
        (
            b"dst_expert_idx - rank_idx * kNumExpertsPerRank;",
            (b"dst_expert_idx - (rank_idx - kNumRanks / 2) * kNumExpertsPerRank;"),
        ),
        (
            b"#include <deep_ep/common/math.hpp>\n",
            (
                b"#include <deep_ep/common/math.hpp>\n"
                b'#include "cam_v2_role_layout_device.hpp"\n'
            ),
        ),
        (NATIVE_INIT + rank_block, AFD_READ_RECORD + rank_block),
        (NATIVE_TEMPLATE_END, AOT_TEMPLATE_END),
        (NATIVE_ARG_END, AOT_ARG_END),
        (buffer_anchor, source_buffer + buffer_anchor),
        (
            b"recv_buffer\n            .get_rank_buffer(issue_iter.rank_idx)",
            b"source_rank_buffer(issue_iter.rank_idx)",
        ),
        (
            b"recv_buffer\n                .get_rank_buffer(topk_iter.rank_idx)",
            b"source_rank_buffer(topk_iter.rank_idx)",
        ),
        (
            b".get_token_buffer(issue_iter.get_local_idx())",
            (
                b".get_token_buffer(source_record_idx(issue_iter.rank_idx, "
                b"issue_iter.get_local_idx()))"
            ),
        ),
        (
            b".get_token_buffer(topk_iter.get_local_idx())",
            (
                b".get_token_buffer(source_record_idx(topk_iter.rank_idx, "
                b"topk_iter.get_local_idx()))"
            ),
        ),
    )
    staged = original
    for old, new in edits:
        if staged.count(old) != 1:
            raise RuntimeError(f"{DR_HEADER}: AFD seam did not match uniquely: {old!r}")
        staged = staged.replace(old, new)

    restored = staged
    for old, new in reversed(edits):
        if restored.count(new) != 1:
            raise RuntimeError(
                f"{DR_HEADER}: AFD seam did not reverse uniquely: {new!r}"
            )
        restored = restored.replace(new, old)
    if restored != original:
        raise RuntimeError(
            f"{DR_HEADER}: reversing AFD seams changed the pinned Native bytes"
        )
    return staged


def stage_headers(source: Path, output: Path) -> None:
    todo = [DR_HEADER]
    contents = {}
    while todo:
        name = todo.pop()
        if name in contents:
            continue
        original = subprocess.check_output(
            [
                "git",
                "-C",
                str(source),
                "show",
                f"{NATIVE_REVISION}:{INCLUDE_ROOT}{name}",
            ]
        )
        contents[name] = original
        todo.extend(match.decode("ascii") for match in NATIVE_INCLUDE.findall(original))

    if (output / "deep_ep").exists():
        raise FileExistsError(
            "Native headers must be staged into a fresh generated project"
        )

    staged_dr = transform_dr(contents[DR_HEADER])
    manifest = {}
    for name, original in sorted(contents.items()):
        staged = staged_dr if name == DR_HEADER else original
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(staged)
        manifest[name] = {
            "original": hashlib.sha256(original).hexdigest(),
            "staged": hashlib.sha256(staged).hexdigest(),
        }
    (output / "native_ep_sources.json").write_text(
        json.dumps({"revision": NATIVE_REVISION, "headers": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    stage_headers(options.source, options.output)

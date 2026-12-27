# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Exercise the shared 17/22-value Mega pair-plan parser on a host compiler.
# Create: 2026-12-24
# Note: Host-only validation of the production header; device execution is not covered.
"""Compile and run the production pair-plan contract without CANN or an NPU."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SUPPORT = Path(__file__).resolve().parents[4] / "csrc/npu/ascend_kernels/mega_utils"


class MegaPairPlanContractTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires a host C++ compiler")
    def test_legacy_and_explicit_plans(self):  # long-test: inline C++ contract source
        source = r"""
#include "mega_pair_plan_contract.h"
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
using MegaPairPlan::Error;
using MegaPairPlan::Parse;
using MegaPairPlan::Plan;

static std::array<int64_t, 22> base()
{
    return {2, 2, 8, 32, 1024, 512, 2, 4, 0, 0, 1 << 20, 1, 0, 32, 1, 0, 0,
            1, 0, 1, -1, 0};
}

static void expect_error(const std::array<int64_t, 22> &values,
                         std::size_t size, Error error)
{
    Plan plan;
    assert(Parse(values.data(), size, plan) == error);
}

int main()
{
    auto legacy = base();
    Plan plan;
    assert(Parse(legacy.data(), 17, plan) == Error::None);
    assert(!plan.explicit_plan);
    assert(plan.source_count == 0U);
    assert(plan.batch_sources == 1U);
    assert(plan.sources[0].dp == MegaPairPlan::kInvalidDp);
    assert(plan.sources[0].sequence == MegaPairPlan::kInvalidSequence);
    assert(plan.dp_count == 2U);
    assert(plan.local_experts == 4U);
    assert(plan.max_output == 64U);
    assert(plan.attention_ranks == 2U && plan.dp_width == 1U);
    assert(MegaPairPlan::CheckExecution(plan) == Error::None);

    auto single = base();
    single[17] = 1;
    single[18] = 1;
    single[19] = 7;
    assert(Parse(single.data(), 22, plan) == Error::None);
    assert(plan.explicit_plan);
    assert(plan.source_count == 1U && plan.batch_sources == 1U);
    assert(plan.sources[0].dp == 1 && plan.sources[0].sequence == 7);
    assert(plan.sources[1].dp == MegaPairPlan::kInvalidDp);
    assert(plan.sources[1].sequence == MegaPairPlan::kInvalidSequence);
    assert(plan.max_output == 64U);
    assert(MegaPairPlan::MemberBegin(plan, 0U) == 1U);
    assert(MegaPairPlan::MemberCount(plan) == 1U);
    assert(MegaPairPlan::CheckExecution(plan) == Error::ExplicitPlanUnsupported);

    auto pair = base();
    pair[17] = 2;
    pair[18] = 0;
    pair[19] = 7;
    pair[20] = 1;
    pair[21] = 19;
    assert(Parse(pair.data(), 22, plan) == Error::None);
    assert(plan.explicit_plan);
    assert(plan.source_count == 2U && plan.batch_sources == 2U);
    assert(plan.sources[0].dp == 0 && plan.sources[0].sequence == 7);
    assert(plan.sources[1].dp == 1 && plan.sources[1].sequence == 19);
    assert(plan.max_output == 128U);
    assert(MegaPairPlan::MemberBegin(plan, 0U) == 0U);
    assert(MegaPairPlan::MemberBegin(plan, 1U) == 1U);
    assert(MegaPairPlan::CheckExecution(plan) == Error::ExplicitPlanUnsupported);

    expect_error(base(), 16, Error::ConfigSize);
    expect_error(base(), 18, Error::ConfigSize);
    expect_error(base(), 23, Error::ConfigSize);

    auto bad_count = base();
    bad_count[17] = 0;
    expect_error(bad_count, 22, Error::SourceCount);
    bad_count[17] = 3;
    expect_error(bad_count, 22, Error::SourceCount);

    auto bad_dp = pair;
    bad_dp[18] = 2;
    expect_error(bad_dp, 22, Error::DpIndex);
    bad_dp = pair;
    bad_dp[20] = -1;
    expect_error(bad_dp, 22, Error::DpIndex);

    auto duplicate = pair;
    duplicate[20] = 0;
    expect_error(duplicate, 22, Error::DuplicateDp);

    auto bad_seq = pair;
    bad_seq[19] = 0;
    expect_error(bad_seq, 22, Error::Sequence);
    bad_seq = pair;
    bad_seq[21] = 33;
    expect_error(bad_seq, 22, Error::Sequence);

    auto bad_tail = single;
    bad_tail[20] = 0;
    expect_error(bad_tail, 22, Error::UnusedSource);
    bad_tail = single;
    bad_tail[21] = 9;
    expect_error(bad_tail, 22, Error::UnusedSource);

    auto overflow = base();
    overflow[0] = 32;
    overflow[1] = 1;
    overflow[2] = 32;
    overflow[3] = (int64_t{1} << 24) - 1;
    overflow[6] = 32;
    overflow[11] = 32;
    overflow[13] = overflow[3];
    overflow[17] = 1;
    overflow[18] = 0;
    overflow[19] = 1;
    overflow[20] = -1;
    overflow[21] = 0;
    expect_error(overflow, 22, Error::CapacityOverflow);

    Plan null_plan;
    assert(Parse(nullptr, 17, null_plan) == Error::ConfigSize);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "mega_pair_plan_contract"
            subprocess.run(
                [
                    "c++",
                    "-std=c++11",
                    "-I",
                    str(SUPPORT),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(exe),
                ],
                input=source,
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)

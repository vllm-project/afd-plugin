# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Offline communication checks. No device libraries or distributed launch."""

import argparse
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import cam_v2_route_oracle as oracle
import native_afd_two_executions as queues
import numpy as np
import stage4_slice_runner as slices
from pa_dual_slot_cases import plan_dual_slot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UNIT = (
    "tests/unit/package/test_afd_async_build.py",
    "tests/unit/package/test_ascend_build_files.py",
    "tests/unit/connectors/npu/test_async_cam_startup.py",
    "tests/unit/connectors/npu/test_async_cam_startup_wiring.py",
    "tests/unit/connectors/npu/async_cam_runtime/test_cam_v2_a5_session.py",
    "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_dbo.py",
    "tests/unit/connectors/npu/async_cam_runtime/test_async_cam_layered.py",
    "tests/unit/distributed/test_topology.py",
    "tests/unit/config/test_validation.py",
)
NPU = "tests/npu/test_gmm_layered_a5_quant.py"


def check_layout():
    with tempfile.TemporaryDirectory(prefix="cam-v2-layout-") as work:
        for name in ("cam_v2_layout", "cam_v2_peer_plan"):
            binary = Path(work) / name
            subprocess.run(
                [
                    os.environ.get("CXX", "g++"),
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    ROOT / "csrc/npu/ascend_kernels/utils/op_kernel",
                    "-I",
                    ROOT / "csrc/npu/ascend_kernels",
                    "-I",
                    ROOT / "csrc/npu/pybind/cam_v2_owner",
                    HERE / f"{name}.cpp",
                    "-o",
                    binary,
                ],
                check=True,
            )
            subprocess.run([binary], check=True)


def check_queues():
    # Same columns and verifier as the device audit. Inputs here are synthetic.
    records = np.arange(1, 2 * queues.QUEUES + 1, dtype=np.uint64)
    data = np.zeros((records.size, queues.SNAPSHOT_WORDS), dtype=np.uint64)
    for col in queues.QUEUE_ID_COLUMNS:
        data[:, col] = (records << 26) + (col << 22)
    data[:, 10:13] = (64, 64, 128)
    pa, da = np.split(data, 2)
    queues.verify_disjoint((pa, da))
    for column, offset in ((1, 64), (2, 4), (5, 64), (7, 0)):
        bad = da.copy()
        bad[0, column] = pa[-1, column] + offset
        with np.testing.assert_raises(AssertionError):
            queues.verify_disjoint((pa, bad))


def check_geometry():
    for ranks in (4, 8):
        plans = plan_dual_slot(ranks)
        assert [item.phase.generation for item in plans] == [1, 4294967297, 8589934593]
        for case in slices.SUPPORTED_CASES:
            fixture = slices.fixture_for(ranks, case)
            assert fixture.geometry.q_alloc == 235936
            slices.self_check(fixture)
    # The first token must either fit completely or be rejected.
    geo = slices.geometry_for(8)
    ids = np.array([0, 1], dtype=np.int64)
    fixture = slices.Fixture(
        "hot", geo, (2, 0, 0, 0), ids, slices.route_matrix("hot", ids, geo)
    )
    local = slices.peer_local_routes(fixture, ids, 0)
    piece = slices.piece_layout(local, ids, 0, 1, geo)
    assert (piece.valid, piece.physical) == (5, 160)
    tight = replace(fixture, geometry=replace(geo, q_alloc=128))
    with np.testing.assert_raises(RuntimeError):
        slices.pieces_for(tight, 0, ids)
    assert (
        len(
            slices.pieces_for(
                replace(fixture, geometry=replace(geo, q_alloc=160)), 0, ids
            )
        )
        == 1
    )
    assert slices.HIDDEN == 4096 and slices.TOP_K == 6


def check_payload():
    # Construct an independent row mapping in reverse token order. The checker
    # must accept that permutation, yet reject collisions and a changed weight.
    for ranks in (4, 8):
        n = ranks // 2
        for peer in range(n):
            width = 256 // n
            records = []
            hist = np.zeros(width, dtype=np.int64)
            ends = []
            for source in range(n):
                x, ids, weights = oracle.route_inputs(ranks, source)
                for token in reversed(range(oracle.TOKENS)):
                    keys = np.flatnonzero(ids[token] // width == peer)
                    if not keys.size:
                        continue
                    hist[ids[token, keys] % width] += 1
                    records.append(
                        (source, token, keys, x[token], ids[token], weights[token])
                    )
                ends.append(len(records))
            groups = (hist + 31) // 32 * 32
            starts = groups.cumsum() - groups
            offsets = starts.copy()
            meta = np.full((len(records), 8), -1, dtype=np.int32)
            landed = np.zeros((groups.sum(), oracle.HIDDEN), dtype=np.float32)
            w = np.zeros(groups.sum(), dtype=np.float32)
            for index, (src, token, keys, values, routes, weights) in enumerate(
                records
            ):
                meta[index, 6:] = (src * 32768 + token, keys[-1])
                for k in keys:
                    expert = routes[k] % width
                    row = offsets[expert]
                    offsets[expert] += 1
                    meta[index, k] = row
                    landed[row] = values
                    w[row] = weights[k]
            args = (
                peer + n,
                ranks,
                (1 << n) - 1,
                ends + [len(records)] * n,
                offsets,
                groups,
            )
            assert oracle.check_dr(*args, meta, landed, w) == groups.sum()
            bad = meta.copy()
            bad[0, -1] = -1
            with np.testing.assert_raises(AssertionError):
                oracle.check_dr(*args, bad, landed, w)
            collision = meta.copy()
            collision[len(records) // n, meta[0, -1]] = meta[0, meta[0, -1]]
            with np.testing.assert_raises(AssertionError):
                oracle.check_dr(*args, collision, landed, w)
            w.view(np.uint32)[meta[0, meta[0, -1]]] ^= 1
            with np.testing.assert_raises(AssertionError):
                oracle.check_dr(*args, meta, landed, w)


def check_legacy():
    cases = [("cam_v2_role_windows.py",)]
    for size in ("4", "8"):
        cases.extend(
            ("native_afd_da_groups.py", "--ranks", size, "--case", case)
            for case in ("ready", "capacity", "empty")
        )
        cases.extend(
            (name, "--physical-ranks", size)
            for name in ("native_afd_pa_comm_rounds.py", "native_afd_dispatch_round.py")
        )
    for name in ("native_afd_pa_compute_slices.py", "native_afd_pa_window_reuse.py"):
        subprocess.run(
            [sys.executable, "-B", HERE / name, "--help"],
            check=True,
            stdout=subprocess.DEVNULL,
            cwd=ROOT,
            timeout=30,
        )
    for size in ("4", "8"):
        # Ordinary registered-buffer fixtures only. Compact FP8 is separate.
        for runner, options in (
            ("native_afd_dispatch_round.py", ["--cpu-check", "--dtype", "fp8"]),
            ("native_afd_dispatch_recv.py", ["--verify-only", "--dtype", "both"]),
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    HERE / runner,
                    "--physical-ranks",
                    size,
                    *options,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                cwd=ROOT,
                timeout=90,
            )
    for name, *arguments in cases:
        subprocess.run(
            [sys.executable, "-B", HERE / name, "--cpu-check", *arguments],
            check=True,
            stdout=subprocess.DEVNULL,
            cwd=ROOT,
            timeout=90,
        )
    print(
        f"{len(cases)} CPU cases, 4 ordinary-window probes and both CLI imports passed"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("unit", "communication", "layout"))
    parser.add_argument(
        "--allow-skips",
        action="store_true",
        help="Diagnostic run only. Does not qualify for acceptance.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions required")
    if args.only in (None, "communication"):
        subprocess.run(
            [
                sys.executable,
                "-B",
                HERE / "cam_v2_device_plan.py",
                "--session",
                "host-only",
                "--extension",
                "not-loaded.so",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        check_legacy()
        check_geometry()
        check_queues()
        check_payload()
        print("Host PA cuts, queue audit and route mapping witnesses passed")
    if args.only in (None, "layout"):
        check_layout()
    if args.only in (None, "unit"):
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-q",
            "-rs",
        ]
        subprocess.run([sys.executable, "-B", HERE / "cam_v2_schemas.py"], check=True)
        with tempfile.TemporaryDirectory(prefix="cam-v2-pytest-") as tmp:
            report = Path(tmp) / "host.xml"
            subprocess.run([*cmd, *UNIT, "--junitxml", report], cwd=ROOT, check=True)
            skipped = ElementTree.parse(report).findall(".//testcase/skipped")
        # Collection only. A passing device case requires its own runtime receipt.
        result = subprocess.run(
            [*cmd, "--collect-only", NPU],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        expected = set()
        for variant in ("mxa8w4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2"):
            expected.add(f"{NPU}::test_a5_quantized_layered_graph_replay[{variant}]")
            for stage in ("w2", "w13"):
                expected.add(f"{NPU}::test_a5_mx_layer_selection[{stage}-{variant}]")
        for precision in ("bf16", "mxfp8"):
            expected.add(f"{NPU}::test_a5_fixed_capacity_route_prefix[{precision}]")
        for case in ("empty", "partial", "full", "last-of-96", "last-of-192"):
            expected.add(f"{NPU}::test_a5_cam_v2_preweight_skips_unused_rows[{case}]")
        if {
            line for line in result.stdout.splitlines() if line.startswith(NPU + "::")
        } != expected:
            raise ValueError(result.stdout)
        print(f"Collected {len(expected)} layered test IDs. None executed on device.")
        if skipped:
            print(f"INCOMPLETE: {len(skipped)} skips (including modules)")
            if not args.allow_skips:
                raise SystemExit(2)
    print("Host run only. Skips are pending and must be reported separately.")


if __name__ == "__main__":
    main()

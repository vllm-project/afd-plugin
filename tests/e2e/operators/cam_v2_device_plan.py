# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Prepare compact-window commands and exercise their actual CLI parser on CPU."""

import argparse
import contextlib
import io
import shlex

from cam_v2_role_windows import parse_args

FIXED = (
    ("mixed-three", "mixed", 3, ()),
    ("da-one", "da", 1, ()),
    ("da-two", "da", 2, ()),
    ("da-zero", "da", 2, ("--zero-route",)),
    ("pa", "pa", 2, ()),
)


def cases(ranks):
    if ranks == 4:
        yield "mixed", ["--mode", "mixed", "--da-windows", "2"]
    for name, mode, slots, extra in FIXED:
        yield name, ["--mode", mode, "--da-windows", str(slots), "--fixed-da", *extra]
    yield "weighted", ["--mode", "pa", "--weighted-pa"]
    yield (
        "independent",
        [
            "--mode",
            "pa" if ranks == 4 else "mixed",
            "--independent-pa",
            "--pa-tokens",
            "129",
            "--pa-late-tokens",
            "93",
            "--pa-round",
            "128",
            "--pa-qalloc",
            "1024",
        ],
    )


def compact_cases(ranks):
    direct = ["--fixed-da", "--direct-da-groups"]
    for tokens in (0, 1, 31 * ranks // 2, 32 * ranks // 2, 33 * ranks // 2, 511, 512):
        yield f"groups{tokens}", ["--mode", "da", *direct, "--da-tokens", str(tokens)]
    for fp8 in (False, True):
        dtype = ["--dispatch-fp8"] if fp8 else []
        prefix = "fp8" if fp8 else "bf"
        for mode in ("pa", "da", "mixed"):
            extra = direct if mode != "pa" else ["--fixed-da"]
            yield (
                prefix + "tail" + mode,
                [
                    "--mode",
                    mode,
                    "--guard-tail",
                    "--da-tokens",
                    "511",
                    "--da-windows",
                    "3",
                    "--pa-tokens",
                    "129",
                    *extra,
                    *dtype,
                ],
            )
        yield (
            prefix + "hi",
            [
                "--mode",
                "da",
                "--da-windows",
                "2",
                "--direct-da-groups",
                "--same-low-generation",
                *dtype,
            ],
        )
        yield (
            prefix + "empty",
            ["--mode", "pa", "--pa-tokens", "0", "--pa-reuse-tokens", "17", *dtype],
        )
        yield (
            prefix + "max",
            [
                "--mode",
                "pa",
                "--pa-tokens",
                "32768",
                "--pa-round",
                "32768",
                "--pa-qalloc",
                "235936",
                "--pa-reuse-tokens",
                "1",
                *dtype,
            ],
        )
    for layout in ("row", "col"):
        flags = ["--dispatch-fp8", "--sf-layout", layout]
        yield "wt" + layout, ["--mode", "pa", "--weighted-pa", *flags]
        yield "pa" + layout, ["--mode", "pa", "--pa-tokens", "257", *flags]
        yield "mix" + layout, ["--mode", "mixed", "--da-windows", "3", *direct, *flags]
        yield "da" + layout, ["--mode", "da", "--direct-da-groups", *flags]
    yield (
        "da3zero",
        [
            "--mode",
            "da",
            "--da-windows",
            "3",
            "--zero-route",
            *direct,
            "--dispatch-fp8",
        ],
    )


def check_invalid():
    base = ["--reference-scheduler", "--extension", "unused.so", "--session", "host"]
    for options in (
        ["--zero-route"],
        ["--pa-tokens", "32769"],
        ["--pa-round", "0"],
        ["--pa-round", "32769"],
        ["--pa-qalloc", "160"],
        ["--pa-qalloc", "193"],
        ["--da-windows", "4"],
        ["--fixed-da", "--da-tokens", "513"],
        ["--fixed-da", "--da-tokens", "-1"],
        ["--guard-tail", "--mode", "pa", "--pa-tokens", "32768"],
        ["--guard-tail", "--mode", "da", "--fixed-da"],
        ["--same-low-generation", "--mode", "pa"],
        ["--same-low-generation", "--da-windows", "3"],
        ["--same-low-generation", "--fixed-da"],
        ["--mode", "pa", "--direct-da-groups"],
        ["--weighted-pa"],
        ["--pa-late-tokens", "93"],
    ):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parse_args(base + options)
        except SystemExit as error:
            if error.code == 2:
                continue
            raise
        raise AssertionError(f"invalid fixture silently accepted: {options}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Additional group list and compact FP8 cases",
    )
    args = parser.parse_args()
    check_invalid()
    for ranks in (4, 8):
        for name, case in compact_cases(ranks) if args.compact else cases(ranks):
            argv = [
                "--ranks",
                str(ranks),
                "--reference-scheduler",
                "--extension",
                args.extension,
                "--session",
                f"{args.session}-{ranks}-{name}",
                *case,
            ]
            parse_args(argv)
            print(
                shlex.join(
                    [
                        "python3",
                        "-B",
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        f"--nproc-per-node={ranks}",
                        "tests/e2e/operators/cam_v2_role_windows.py",
                        *argv,
                    ]
                )
            )


if __name__ == "__main__":
    main()

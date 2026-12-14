#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Resolve the final AFD operator list to compile for a given SOC
#              generation.
# Create: 2026-09-20
# Note: The selected SoC determines which source directory implements a public
#       operator.
# History: 2026-09-20 create
"""Resolve the final AFD operator list to compile for a given SOC generation.

Reads operator_registry.json, validates the user selection, applies the SHMEM
availability filter, then prints the selected operator directory names (one
per line).

Notes:
  - A source directory may add _arch35 before the optional _v2 suffix.
  - "utils" is a shared header directory, always copied by the build script
    and therefore never emitted here.
"""

import argparse
import json
import os
import sys


def die(msg):
    sys.stderr.write("ERROR: " + msg + "\n")
    sys.exit(1)


def load_registry(path):
    if not os.path.isfile(path):
        die(f"registry file not found: {path}")
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        die(f"registry JSON parse error: {path}: {e}")


def get_soc_list(registry, soc):
    soc_versions = registry.get("soc_versions", {})
    if soc not in soc_versions:
        supported = ", ".join(soc_versions.keys()) if soc_versions else "(none)"
        die(f"SOC '{soc}' not registered; supported: [{supported}]")
    mx_source = os.environ.get("AFD_CANN_MX_SRC")
    return [
        op
        for op in soc_versions[soc]
        if mx_source or not get_meta(registry, op).get("requires_cann_mx_source", False)
    ]


def get_meta(registry, op):
    return registry.get("operator_meta", {}).get(op, {})


def requires_shmem(registry, op):
    return bool(get_meta(registry, op).get("requires_shmem", False))


def split_ops(raw):
    """Split the selection list ('a;b;c') and validate no empty entries."""
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(";")]
    if any(p == "" for p in parts):
        die("operator list contains empty entry")
    return parts


def validate_user_ops(ops, soc_list):
    """Every selected entry must be in the SOC support list."""
    for op in ops:
        if op not in soc_list:
            valid = ", ".join(soc_list)
            die(f"operator '{op}' not in SOC support list; valid: [{valid}]")


def resolve(registry, soc_list, shmem, user_ops):
    """Return the final ordered list of operator directory names to compile."""
    # 1. Determine the candidate set: full SOC list or explicit selection.
    candidates = list(soc_list) if user_ops is None else list(user_ops)

    # 2. SHMEM filter: drop requires_shmem operators when SHMEM is not installed.
    if not shmem:
        dropped = [o for o in candidates if requires_shmem(registry, o)]
        for o in dropped:
            sys.stderr.write(
                f"NOTE: dropping {o} (requires SHMEM, which is not installed)\n"
            )
        candidates = [o for o in candidates if not requires_shmem(registry, o)]

    # 3. Preserve registry order for determinism.
    ordered = [o for o in soc_list if o in candidates]
    return ordered


def operator_name(directory: str) -> str:
    """Return the CANN operator name that owns this source directory."""
    if directory.endswith("_arch35_v2"):
        return directory.removesuffix("_arch35_v2") + "_v2"
    return directory.removesuffix("_arch35")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Resolve the AFD Ascend operator list to compile for a SOC generation."
        )
    )
    parser.add_argument(
        "--registry", required=True, help="path to operator_registry.json"
    )
    parser.add_argument(
        "--soc", required=True, help="target SOC generation, e.g. ascend910_93"
    )
    parser.add_argument(
        "--shmem",
        choices=["1", "0"],
        required=True,
        help="whether SHMEM is installed (1/0)",
    )
    parser.add_argument(
        "--ops",
        default=None,
        help="semicolon-separated operator list; omit to compile the full SOC set",
    )
    parser.add_argument("--enable-experimental", action="store_true")
    args = parser.parse_args()

    registry = load_registry(args.registry)
    directories = get_soc_list(registry, args.soc)
    sources = {operator_name(name): name for name in directories}
    if len(sources) != len(directories):
        die(f"SOC '{args.soc}' lists multiple implementations of the same operator")
    soc_list = list(sources)
    user_ops = split_ops(args.ops)
    if user_ops is not None:
        user_ops = [
            operator_name(op) if op in directories else op for op in user_ops
        ]
        validate_user_ops(user_ops, soc_list)

    if not args.enable_experimental:
        experimental = {
            op
            for op in soc_list
            if registry["operator_meta"].get(op, {}).get("experimental")
        }
        if user_ops and experimental.intersection(user_ops):
            die("experimental operators require --enable-experimental")
        soc_list = [op for op in soc_list if op not in experimental]

    final_ops = resolve(registry, soc_list, args.shmem == "1", user_ops)

    if not final_ops:
        die(
            "no operators to compile after filtering "
            "(check SHMEM installation or operator selection)"
        )

    for op in final_ops:
        print(sources[op])


if __name__ == "__main__":
    main()

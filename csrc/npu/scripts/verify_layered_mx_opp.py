# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Match the Ascend 950 layered bindings to the OPP selected by the package."""

import argparse
import subprocess
import sys
from pathlib import Path

MX_SYMBOLS = frozenset(
    f"aclnnAfdMxGmm{op}{suffix}"
    for op in ("", "Swiglu")
    for suffix in ("", "GetWorkspaceSize")
)


def verify(lib_dir: Path, nm: str, requested: bool) -> None:
    # Match afd_plugin.compat.npu.ops.get_afd_cust_opapi_path without importing torch.
    for name in ("libafd_async_opapi.so", "libafd_cust_opapi.so"):
        library = lib_dir / name
        if library.is_file():
            break
    else:
        if requested:
            raise ValueError(f"Missing packaged MX op API under {lib_dir}")
        return

    output = subprocess.check_output(
        [nm, "-D", "--defined-only", str(library)], text=True
    )
    exported = {
        fields[-1].partition("@")[0]
        for line in output.splitlines()
        if len(fields := line.split()) >= 3 and fields[-2] in ("T", "W")
    }
    present = MX_SYMBOLS & exported
    expected = MX_SYMBOLS if requested else frozenset()
    if present != expected:
        raise ValueError(
            f"MX binding/OPP mismatch in {library}: expected {sorted(expected)}, "
            f"found {sorted(present)}. Rebuild the OPP and wheel with the same "
            "AFD_CANN_MX_SRC setting."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib_dir", type=Path)
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--enabled", action="store_true")
    args = parser.parse_args()
    try:
        verify(args.lib_dir, args.nm, args.enabled)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))

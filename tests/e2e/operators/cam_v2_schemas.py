# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Check the eight A5 registrations against the reviewed interface manifest."""

import json
import re
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
BINDINGS = HERE.parents[2] / "csrc/npu/pybind"
NAMESPACE = "afd_async_op_lib"
SCHEMAS = HERE / "cam_v2_schemas.json"


def declarations():
    found = {}
    for file in ("afd_async/registrations.cpp", "torch_binding_cam_v2.cpp"):
        text = (BINDINGS / file).read_text(encoding="utf8").replace("\\\n", "")
        fragment = text.split("TORCH_LIBRARY_FRAGMENT(" + NAMESPACE + ",", 1)[1]
        fragment = fragment.split("\n}", 1)[0]
        for body in re.findall(r'\.def\(("afd_async_[^;]+)\);', fragment):
            literal = "".join(re.findall(r'"([^"]*)"', body))
            schema = torch._C.parse_schema(literal)
            if schema.name in found:
                raise ValueError(f"duplicate schema: {schema.name}")
            found[schema.name] = str(schema)
    return found


def main():
    expected = json.loads(SCHEMAS.read_text(encoding="utf8"))
    names = {
        f"afd_async_{op}_arch35{version}"
        for op in ("dispatch_send", "dispatch_recv", "combine_send", "combine_recv")
        for version in ("", "_v2")
    }
    actual = declarations()
    if set(expected) != names or actual != expected:
        raise ValueError(
            {
                k: (expected.get(k), actual.get(k))
                for k in set(expected) | names | set(actual)
                if expected.get(k) != actual.get(k) or k not in names
            }
        )
    # Independent namespace. This validates schemas, not PrivateUse1 loading.
    lib = torch.library.Library("cam_v2_host_test", "DEF")
    for declaration in actual.values():
        lib.define(declaration)
    print("V1/V2 eight schemas including defaults and mutation aliases match")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage the fixed Native EP host primitives used by the A5 AFD owner."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from stage_cam_v2_ep_headers import INCLUDE_ROOT, NATIVE_INCLUDE, NATIVE_REVISION

PINNED_HOST_INPUTS = {
    "csrc/kernels/comm/hcomm.hpp": "ab1c94af090971f25ac23228667216864f3a2c6c",
    "csrc/kernels/comm/symmetric.hpp": "0bd276f7d9c6190cad4c49bc4e7b6e6e67084b58",
    "csrc/comm/topology.cpp": "a147828c04a002b8a2081ecedf6f54fe0a8bc669",
}


def read_native(source: Path, name: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(source), "show", f"{NATIVE_REVISION}:{name}"]
    )


def span(data: bytes, first: bytes, following: bytes) -> bytes:
    if data.count(first) != 1 or data.count(following) != 1:
        raise RuntimeError(f"Native owner slice has ambiguous anchors: {first!r}")
    start, end = data.index(first), data.index(following)
    if start >= end:
        raise RuntimeError(f"Native owner slice has reversed anchors: {first!r}")
    return data[start:end].rstrip() + b"\n"


def substitute(data: bytes, old: bytes, new: bytes) -> bytes:
    if data.count(old) != 1:
        raise RuntimeError(f"Native allocator seam has ambiguous anchor: {old!r}")
    return data.replace(old, new)


def adapt_allocator(data: bytes) -> bytes:
    return substitute(
        substitute(
            data,
            b"        ACL_CHECK(aclrtMemset(ptr, num_bytes, 0, num_bytes));\n",
            b"        const auto init_status = aclrtMemset(ptr, num_bytes, 0, "
            b"num_bytes);\n"
            b"        if (init_status != 0) {\n"
            b"            (void)aclrtFree(ptr);\n"
            b"            ptr = nullptr;\n"
            b"            ACL_CHECK(init_status);\n"
            b"        }\n",
        ),
        b"    ~SymmetricMemory() noexcept(false) {\n        free();\n    }\n",
        b"    ~SymmetricMemory() noexcept {\n"
        b"        if (ptr != nullptr)\n"
        b"            (void)aclrtFree(ptr);\n"
        b"    }\n",
    )


def adapt_scaleup_endpoints(data: bytes) -> bytes:
    # This owner has no scale-out channels. Reuse Native EP registration and
    # lifetime management without enumerating unrelated IP endpoints.
    create = span(
        data,
        b"    void create_scaleup_endpoints(",
        b"    // Cover every scale-out peer",
    )
    selection = span(
        create,
        b"        std::optional<EndpointDesc> desc;",
        b"        EP_HOST_ASSERT(math::max(num_scaleup_jetties,",
    )
    return substitute(
        create,
        selection,
        b"        const auto ctp = scaleup_endpoint(eid);\n"
        b"        const auto* desc = &ctp;\n",
    )


def adapt_remote_registration(data: bytes) -> bytes:
    registration = span(
        data, b"    uint64_t find_remote_registration(", b"    // One UBMEM channel"
    )
    registration = substitute(
        registration,
        b"    uint64_t find_remote_registration(ChannelHandle channel) const {\n",
        b"    uint64_t find_remote_registration(ChannelHandle channel, uint64_t "
        b"expected_bytes) const {\n",
    )
    return substitute(
        registration,
        b"remote_mems[mem_idx].size != static_cast<uint64_t>(num_bytes))",
        b"remote_mems[mem_idx].size != expected_bytes)",
    )


def adapt_topology(topology: bytes) -> bytes:
    # Preserve Native's Layer 1 selection and errors. Only an absent fabric
    # layer can fall back to the device's pairwise UB_MEM addresses.
    discovery = span(
        topology, b"LocalTopology read_local_topology()", b"int infer_scaleup_ranks("
    )
    discovery = substitute(
        discovery,
        b"LocalTopology read_local_topology()",
        b"LocalTopology read_local_topology(py::object& mesh)",
    )
    return substitute(
        discovery,
        b'    TORCH_CHECK(false, "the device reports no scale-up network layer 1");',
        b"""    mesh = py::module_::import("afd_plugin.distributed.cam_v2_pd").attr("cam_v2_mesh_links")(
        local_rank_info, parsed_topology["topo_file_path"]);
    return {mesh.attr("instance").cast<std::string>(), mesh.attr("plane").cast<std::string>(), {}};
""",  # noqa: E501
    )


def stage_owner(source: Path, output: Path) -> None:
    host = {}
    for name, expected_blob in PINNED_HOST_INPUTS.items():
        blob = (
            subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", f"{NATIVE_REVISION}:{name}"]
            )
            .decode("ascii")
            .strip()
        )
        if blob != expected_blob:
            raise RuntimeError(f"Unexpected Native owner input at {name}: {blob}")
        host[name] = read_native(source, name)

    hcomm = host["csrc/kernels/comm/hcomm.hpp"]
    topology = host["csrc/comm/topology.cpp"]
    generated = {
        "native_owner_hcomm_types.inc": span(
            hcomm, b"struct EndpointEntry {", b"struct HCommContext {"
        ),
        "native_owner_hcomm_members.inc": b"\n".join(
            (
                span(
                    hcomm,
                    b"    CommMem registration() const",
                    b"    EndpointEntry create_scaleout_endpoints()",
                ),
                adapt_scaleup_endpoints(hcomm),
                adapt_remote_registration(hcomm),
                span(
                    hcomm,
                    b"    void wait_for_channels(",
                    b"\n};\n\n}  // namespace deep_ep",
                ),
            )
        ),
        "native_owner_topology_external.inc": span(
            topology, b'extern "C" {', b"namespace deep_ep::comm {"
        ),
        "native_owner_topology.inc": span(
            topology, b"struct LocalTopology {", b"using WeakGroup"
        )
        + b"\n"
        + adapt_topology(topology),
        "native_owner_symmetric.hpp": adapt_allocator(
            host["csrc/kernels/comm/symmetric.hpp"]
        ),
    }
    todo = [
        "deep_ep/layout/common/context.hpp",
        "deep_ep/layout/ep/token.hpp",
        "deep_ep/layout/ep/workspace.hpp",
    ]
    while todo:
        name = todo.pop()
        if name not in generated:
            generated[name] = read_native(source, INCLUDE_ROOT + name)
            todo.extend(
                match.decode("ascii")
                for match in NATIVE_INCLUDE.findall(generated[name])
            )

    manifest = {
        "revision": NATIVE_REVISION,
        "host_inputs": PINNED_HOST_INPUTS,
        "generated_sha256": {
            name: hashlib.sha256(data).hexdigest()
            for name, data in sorted(generated.items())
        },
    }
    generated["native_owner_sources.json"] = (
        json.dumps(manifest, indent=2) + "\n"
    ).encode("utf-8")
    for name, data in generated.items():
        existing = output / name
        if existing.exists() and existing.read_bytes() != data:
            raise FileExistsError(
                f"Existing Native owner staging file differs: {existing}"
            )
    for name, data in generated.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    stage_owner(options.source, options.output)


if __name__ == "__main__":
    main()

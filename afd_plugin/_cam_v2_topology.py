# SPDX-License-Identifier: Apache-2.0
"""Resolve CAM V2 device mesh links from live CANN reports and local wiring."""

import json
import os
import re
from pathlib import Path


def network_layer() -> int:
    value = os.environ.get("EP_HCCL_NET_LAYER", "1")
    if value not in ("0", "1"):
        raise ValueError("EP_HCCL_NET_LAYER must be 0 (mesh) or 1 (CLOS)")
    return int(value)


def _one(items, label):
    values = list(items)
    if len(values) != 1:
        raise ValueError(f"Expected one {label}, found {len(values)}")
    return values[0]


def _node(report, device):
    rank = _one(
        (r for r in report["rank_list"] if int(r["device_id"]) == device),
        f"physical device {device}",
    )
    layer = _one(
        (l for l in rank["level_list"] if int(l["net_layer"]) == 0),
        "Layer 0",
    )
    if layer["net_type"] != "TOPO_FILE_DESC":
        raise ValueError("Layer 0 requires TOPO_FILE_DESC")
    return int(rank["local_id"]), layer


def _endpoint(layer, ports):
    addr = _one(
        (a for a in layer["rank_addr_list"] if set(ports).intersection(a["ports"])),
        f"mesh address for {ports}",
    )
    if addr["addr_type"] != "EID" or not re.fullmatch("[0-9a-fA-F]{32}", addr["addr"]):
        raise ValueError("Invalid mesh EID")
    return addr["plane_id"], addr["addr"].lower()


def mesh_routes(raw, device, peers):
    """Return routes in PeerStore order. Only open the local driver's file."""
    report = json.loads(raw)
    local, layer = _node(report, device)
    instance = layer["net_instance_id"]
    wiring = json.loads(Path(report["topo_file_path"]).read_text())
    routes = []
    seen = {local}
    for peer in peers:
        remote_device, remote_report = json.loads(peer)
        remote, other = _node(remote_report, remote_device)
        if remote in seen or other["net_instance_id"] != instance:
            raise ValueError(f"Duplicate or non-local mesh node {remote}")
        seen.add(remote)
        edge = _one(
            (
                e for e in wiring["edge_list"]
                if int(e["net_layer"]) == 0 and e["link_type"] == "PEER2PEER"
                and {int(e["local_a"]), int(e["local_b"])} == {local, remote}
                and {"UB_CTP", "UB_MEM"} <= set(e["protocols"])
                and e.get("position", "DEVICE") == "DEVICE"
            ),
            f"UB_CTP + UB_MEM edge {local}<->{remote}",
        )
        a, b = edge["local_a_ports"], edge["local_b_ports"]
        if int(edge["local_a"]) != local:
            a, b = b, a
        plane, src = _endpoint(layer, a)
        remote_plane, dst = _endpoint(other, b)
        if plane != remote_plane or src == dst:
            raise ValueError("Mesh endpoint mismatch")
        for field in (instance, plane):
            if not field or "\0" in field or len(field.encode()) >= 1024:
                raise ValueError("Invalid mesh instance or plane")
        routes.append((instance, plane, src, dst, remote_device))
    local_eids = {route[2] for route in routes}
    remote_eids = {route[3] for route in routes}
    if local_eids & remote_eids or len(remote_eids) != len(routes):
        raise ValueError("Mesh peer EIDs must be distinct and disjoint from local EIDs")
    return routes

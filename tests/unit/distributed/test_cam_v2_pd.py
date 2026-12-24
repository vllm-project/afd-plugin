# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Resolve UB_MEM neighbors from the two driver topology records."""

import json

import pytest

from afd_plugin.distributed.cam_v2_pd import cam_v2_mesh_links


@pytest.fixture
def mesh():
    rank = {
        "device_id": 0,
        "local_id": "2",
        "level_list": [
            {
                "net_layer": "0",
                "net_type": "TOPO_FILE_DESC",
                "net_instance_id": "node",
                "rank_addr_list": [
                    {
                        "addr_type": "EID",
                        "addr": str(port) * 32,
                        "plane_id": "plane_1",
                        "ports": [f"1/{port}"],
                    }
                    for port in (5, 3)
                ],
            }
        ],
    }
    edges = [
        {
            "net_layer": 0,
            "link_type": "PEER2PEER",
            "protocols": ["UB_CTP", "UB_MEM"],
            "local_a": a,
            "local_b": b,
            "local_a_ports": [f"1/{pa}"],
            "local_b_ports": [f"1/{pb}"],
        }
        for a, b, pa, pb in [(0, 2, 7, 3), (2, 4, 5, 6), (0, 4, 1, 2)]
    ]
    return rank, edges


def test_mesh_selects_local_endpoint_for_each_physical_neighbor(mesh, tmp_path):
    rank, edges = mesh
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps({"edge_list": edges}))
    links = cam_v2_mesh_links(rank, str(path))
    assert (links.local_id, links.instance, links.plane) == (2, "node", "plane_1")
    assert links.peer_eids == {0: "3" * 32, 4: "5" * 32}


@pytest.mark.parametrize("ports", [[], ["1/7"], ["1/3", "1/5"], ["1/5"]])
def test_mesh_rejects_missing_or_reused_endpoints(mesh, tmp_path, ports):
    rank, edges = mesh
    edges[0]["local_b_ports"] = ports
    path = tmp_path / "mesh.json"
    path.write_text(json.dumps({"edge_list": edges}))
    with pytest.raises(ValueError, match="mesh port|distinct UB_MEM"):
        cam_v2_mesh_links(rank, str(path))

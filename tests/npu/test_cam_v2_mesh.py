# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from afd_plugin._cam_v2_topology import mesh_routes, network_layer


def test_layer_selection(monkeypatch):
    monkeypatch.delenv("EP_HCCL_NET_LAYER", raising=False)
    assert network_layer() == 1
    for value in ("0", "1"):
        monkeypatch.setenv("EP_HCCL_NET_LAYER", value)
        assert network_layer() == int(value)
    monkeypatch.setenv("EP_HCCL_NET_LAYER", "2")
    with pytest.raises(ValueError):
        network_layer()


def report(device, node, port, eid, path):
    return {
        "topo_file_path": str(path),
        "rank_list": [{
            "device_id": str(device),
            "local_id": str(node),
            "level_list": [{
                "net_layer": "0",
                "net_instance_id": "srv5",
                "net_type": "TOPO_FILE_DESC",
                "rank_addr_list": [
                    {"addr_type": "EID", "ports": ["1/0"], "plane_id": "p", "addr": "c"*32},
                    {"addr_type": "EID", "ports": [port], "plane_id": "p", "addr": eid},
                ],
            }],
        }],
    }


def test_mesh_reverse_edge_and_fail_closed(tmp_path):
    path = tmp_path / "topo.json"
    a = report(3, 43, "0/7", "a"*32, path)
    b = report(0, 40, "0/8", "b"*32, "peer-path-must-not-be-opened")
    edge = dict(net_layer=0, link_type="PEER2PEER", local_a=40, local_b=43,
                local_a_ports=["0/8"], local_b_ports=["0/7"], protocols=["UB_CTP", "UB_MEM"])
    def resolve(edges):
        path.write_text(json.dumps({"edge_list": edges}))
        return mesh_routes(json.dumps(a), 3, [json.dumps([0, b])])
    assert resolve([edge]) == [("srv5", "p", "a"*32, "b"*32, 0)]
    for edges in ([], [edge, edge], [dict(edge, protocols=["UB_MEM"])],
                  [dict(edge, protocols=["UB_CTP"])], [dict(edge, local_b_ports=["2/7"])]):
        with pytest.raises(ValueError):
            resolve(edges)
    b["rank_list"][0]["level_list"][0]["net_instance_id"] = "srv6"
    with pytest.raises(ValueError):
        resolve([edge])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("collision", [False, True])
def test_mesh_eid_collision_is_order_independent(tmp_path, reverse, collision):
    path = tmp_path / "topo.json"
    local = report(0, 40, "0/1", "a" * 32, path)
    # report() also gives the local device EID c on port 1/0.
    first = report(1, 41, "0/2", ("c" if collision else "b") * 32, path)
    second = report(2, 42, "0/3", "d" * 32, path)
    peers = [json.dumps([1, first]), json.dumps([2, second])]
    if reverse:
        peers.reverse()
    edges = [
        dict(
            net_layer=0,
            link_type="PEER2PEER",
            local_a=40,
            local_b=node,
            local_a_ports=[src],
            local_b_ports=[dst],
            protocols=["UB_CTP", "UB_MEM"],
        )
        for node, src, dst in [(41, "0/1", "0/2"), (42, "1/0", "0/3")]
    ]
    path.write_text(json.dumps({"edge_list": edges}))
    if collision:
        with pytest.raises(ValueError, match="disjoint"):
            mesh_routes(json.dumps(local), 0, peers)
    else:
        routes = mesh_routes(json.dumps(local), 0, peers)
        expected = [("a" * 32, "b" * 32), ("c" * 32, "d" * 32)]
        assert [r[2:4] for r in routes] == (expected[::-1] if reverse else expected)

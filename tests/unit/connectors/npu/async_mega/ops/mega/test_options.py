# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host checks for AsyncMega transport selection and startup agreement."""

import importlib.util
import json
import os

import pytest


@pytest.fixture(scope="module")
def options(pytestconfig):
    # Import the standalone policy without executing the NPU extension loader.
    path = (
        pytestconfig.rootpath
        / "afd_plugin/connectors/npu/async_mega/ops/mega/options.py"
    )
    spec = importlib.util.spec_from_file_location("mega_options", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    for name in list(os.environ):
        if name.startswith("AFD_DG_"):
            monkeypatch.delenv(name)


def test_default_and_partial_splits_are_independent(options, monkeypatch):
    default = options.OperatorOptions.resolve(None, "urma")
    assert (default.dispatch, default.dispatch_mesh, default.dispatch_p1) == (
        "urma",
        10,
        6,
    )
    assert (default.combine_mesh, default.combine_p1) == (10, 6)
    assert default.bucket and default.early_reduce
    monkeypatch.setenv("AFD_DG_DISPATCH_MESH_AIVS", "8")
    routes = options.OperatorOptions.resolve(None, "urma")
    assert (routes.dispatch_mesh, routes.dispatch_p1) == (8, 0)
    assert (routes.combine_mesh, routes.combine_p1) == (10, 6)


@pytest.mark.parametrize("split,paired", [(None, False), ("0", True), ("32", True)])
def test_mte_mapping_does_not_need_rootinfo(options, monkeypatch, split, paired):
    monkeypatch.setenv("AFD_DG_ROOTINFO", "/missing")
    if split is not None:
        monkeypatch.setenv("AFD_DG_DISPATCH_MESH_AIVS", split)
    routes = options.OperatorOptions.resolve("mte", "mte")
    assert routes.paired_mte is paired
    assert options.switched_eids(routes, 8) == ([], [])


@pytest.mark.parametrize(
    "dispatch,combine,settings",
    [
        ("urma", "urma", {"DISPATCH_MESH_AIVS": "32", "DISPATCH_P1_AIVS": "1"}),
        ("urma", "urma", {"COMBINE_P1_AIVS": "33"}),
        ("urma", "urma", {"DISPATCH_MESH_AIVS": "-1"}),
        ("mte", "urma", {"DISPATCH_P1_AIVS": "1"}),
        ("urma", "mte", {"COMBINE_MESH_AIVS": "1"}),
        ("urma", "urma", {"EARLY_REDUCE": "yes"}),
        ("urma", "urma", {"SEND_BUCKET": "2"}),
    ],
)
def test_invalid_routes_are_rejected(options, monkeypatch, dispatch, combine, settings):
    for name, value in settings.items():
        monkeypatch.setenv(f"AFD_DG_{name}", value)
    with pytest.raises(ValueError):
        options.OperatorOptions.resolve(dispatch, combine)


@pytest.fixture
def inventory(monkeypatch, tmp_path):
    path = tmp_path / "rootinfo.json"
    monkeypatch.setenv("AFD_DG_ROOTINFO", str(path))
    cards = []
    for rank in range(8):
        ports = [
            {
                "addr_type": "EID",
                "plane_id": plane,
                "ports": group,
                "addr": f"{rank * 2 + plane:032x}",
            }
            for plane, group in [(1, "0,1"), (2, "2,3,4,5,6,7")]
        ]
        cards.append({"level_list": [{"net_layer": 1, "rank_addr_list": ports}]})
    return path, cards


def test_endpoint_order_is_irrelevant_but_membership_must_match(options, inventory):
    path, cards = inventory
    routes = options.OperatorOptions.resolve(None, "urma")

    def agreement():
        path.write_text(json.dumps({"rank_list": cards}))
        p2, p1 = options.switched_eids(routes, 8)
        assert len(p2) == len(p1) == 8
        assert bytes.fromhex("00" * 15 + "01") in p1
        return routes.agreement(p2, p1)

    config = agreement()
    assert len(config) == options.AGREEMENT_WORDS
    cards.reverse()
    options.check_agreement([config, agreement()], "endpoints")
    cards[0]["level_list"][0]["rank_addr_list"][0]["addr"] = "ff" * 16
    with pytest.raises(ValueError, match="endpoints"):
        options.check_agreement([config, agreement()], "endpoints")


@pytest.mark.parametrize("fault", ["duplicate", "missing", "overlap", "too few cards"])
def test_incomplete_or_ambiguous_rootinfo_is_rejected(options, inventory, fault):
    path, cards = inventory
    pairs = cards[-1]["level_list"][0]["rank_addr_list"]
    if fault == "duplicate":
        pairs[0]["addr"] = pairs[1]["addr"]
    elif fault == "missing":
        pairs.pop()
    elif fault == "overlap":
        pairs[0]["ports"] = "1,2"
    else:
        cards.pop()
    path.write_text(json.dumps({"rank_list": cards}))
    with pytest.raises(ValueError):
        options.switched_eids(options.OperatorOptions.resolve(None, "urma"), 8)


def test_different_rank_options_reject_the_collective(options, monkeypatch):
    default = options.OperatorOptions.resolve(None, "urma").agreement([], [])
    monkeypatch.setenv("AFD_DG_EARLY_REDUCE", "0")
    other = options.OperatorOptions.resolve(None, "urma").agreement([], [])
    with pytest.raises(ValueError, match="settings"):
        options.check_agreement([default] * 7 + [other], "settings")


@pytest.mark.parametrize("phase", ["links", "mapping"])
def test_local_failure_stops_every_rank_before_next_phase(options, phase):
    messages = []

    def publish(name, words, fields):
        messages.append((name, words))

    for rank in range(8):
        if rank == 4:
            with (
                pytest.raises(RuntimeError, match="missing link"),
                options.setup_phase(phase, publish),
            ):
                raise RuntimeError("missing link")
        else:
            with options.setup_phase(phase, publish):
                pass
    assert messages == [(phase, [int(i != 4)]) for i in range(8)]
    with pytest.raises(ValueError, match=phase):
        options.check_agreement([words for _, words in messages], phase)
    with pytest.raises(ValueError, match=phase):
        options.check_agreement([[0]] * 8, phase)


@pytest.mark.parametrize("plane", ["p2", "mesh/2", "p1"])
def test_registration_failure_rejects_all_pairs(options, plane):
    ports = [6000, 6001, 0, 6003]
    messages = []
    completed = []

    def exchange(port, key):
        messages.append((key, port))
        return ports

    def agree(name, words, fields):
        completed.append((name, words))

    for port in ports:
        with (
            pytest.raises(RuntimeError, match="registration|endpoint setup"),
            options.channel_setup(plane, exchange, agree) as publish,
        ):
            if not port:
                raise RuntimeError("registration failed")
            publish(port)
    assert messages == [(plane, port) for port in ports]
    assert completed == [(f"channels/{plane}", [0])] * len(ports)


def test_channel_failure_after_port_exchange_does_not_republish(options):
    ports = []
    results = []

    def exchange(port, plane):
        ports.append(port)
        return [port, 6001]

    def agree(name, words, fields):
        results.append(words)

    with (
        pytest.raises(RuntimeError, match="connect failed"),
        options.channel_setup("p1", exchange, agree) as publish,
    ):
        publish(6000)
        raise RuntimeError("connect failed")
    assert ports == [6000]
    assert results == [[0]]

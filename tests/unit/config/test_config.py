# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from afd_plugin.config import (
    AFDConfig,
    afd_config_from_mapping,
    connector_extra_config_from_mapping,
    has_afd_config,
    is_afd_active,
    is_afd_async_dp,
    parse_afd_config,
    parse_optional_afd_config,
)


def test_parse_empty_additional_config_is_inactive():
    assert parse_optional_afd_config({}) is None

    with pytest.raises(ValueError, match="requires additional_config"):
        parse_afd_config({})


def test_connector_extra_fields_participate_in_the_graph_hash():
    extra = {"ffn_mega_moe": True, "dynamicQuant": 1}
    raw = {
        "connector": "CAMAsyncAFDConnector",
        "role": "ffn",
        "connector_extra_config": extra,
    }
    first = afd_config_from_mapping(raw)
    extra["ffn_mega_moe"] = False
    second = afd_config_from_mapping(raw)
    assert first.compute_hash() != second.compute_hash()
    raw["connector_extra_config"] = {"dynamicQuant": 1, "ffn_mega_moe": False}
    assert second.compute_hash() == afd_config_from_mapping(raw).compute_hash()


def test_parse_canonical_additional_config_namespace():
    config = parse_afd_config(
        {
            "afd": {
                "role": "ffn",
                "connector": "P2pNcclAFDConnector",
                "num_attention_ranks": 2,
                "num_ffn_ranks": 2,
            },
        },
        expected_role="ffn",
    )

    assert config.role == "ffn"
    assert config.afd_role == "ffn"
    assert config.is_ffn_server


def test_parse_vllm_like_config_object():
    vllm_config = SimpleNamespace(
        additional_config={
            "afd": {
                "role": "attention",
                "connector": "P2pNcclAFDConnector",
            },
        },
    )

    config = parse_afd_config(vllm_config, expected_role="attention")

    assert config.is_attention_server


@pytest.mark.parametrize(
    "fields",
    [
        {"dp_rank_offset": 0, "connector_extra_config": {"cam_v2_pd_role": "pa"}},
        {
            "dp_rank_offset": 0,
            "ffn_compute_backend": "mega_ffn",
            "compute_gate_on_attention": True,
            "async_dp": True,
        },
        {"dp_rank_offset": True},
        {"dp_rank_offset": -1},
        {"dp_rank_offset": 1.5},
        {"dp_rank_offset": None},
        {"dp_rank_offset": "0"},
        {"ep_rank_offset": 0},
        {"role": "ffn", "dp_rank_offset": 0},
        {"dp_rank_offset": 0, "ep_rank_offset": 0},
        {"connector": "CAMP2pAFDConnector", "dp_rank_offset": 0},
    ],
)
def test_reject_invalid_service_offset(fields):
    with pytest.raises(ValueError, match="offset"):
        afd_config_from_mapping({"connector": "CAMAsyncAFDConnector", **fields})


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"control_timeout_s": 0}, "control_timeout_s must be positive"),
        ({"control_timeout_s": False}, "control_timeout_s must be an integer"),
        ({"control_timeout_s": 1.5}, "control_timeout_s must be an integer"),
        ({"change_id": "not-a-uuid"}, "change_id must be a UUID"),
        ({"change_id": 1}, "change_id must be a UUID"),
        (
            {"change_id": "4ff3de0f-c22f-495e-9470-432cf18bf696"},
            "requires Async CAM with a rank offset",
        ),
    ],
)
def test_reject_invalid_recovery_config(fields, message):
    with pytest.raises((ValueError, TypeError), match=message):
        afd_config_from_mapping(fields)


@pytest.mark.parametrize("mega", [False, True])
def test_recovery_metadata_does_not_change_model_graph(mega):
    raw = dict(connector="CAMAsyncAFDConnector", async_dp=True, dp_rank_offset=0)
    raw["connector_extra_config"] = {"ffn_mega_moe": mega, "dynamicQuant": 1}
    original = afd_config_from_mapping(raw)
    assert original.change_id is None and original.control_timeout_s == 30
    raw.update(change_id="4FF3DE0F-C22F-495E-9470-432CF18BF696", control_timeout_s="42")
    replacement = afd_config_from_mapping(raw)
    assert replacement.change_id == "4ff3de0f-c22f-495e-9470-432cf18bf696"
    assert replacement.control_timeout_s == 42
    assert replacement.compute_hash() == original.compute_hash()


def test_compute_gate_on_attention_is_common_config():
    config = parse_afd_config(
        {
            "afd": {
                "role": "ffn",
                "compute_gate_on_attention": "true",
            },
        },
        expected_role="ffn",
    )

    assert config.compute_gate_on_attention is True


def test_common_config_coerces_integer_bool_values():
    assert (
        afd_config_from_mapping(
            {"compute_gate_on_attention": 1}
        ).compute_gate_on_attention
        is True
    )
    assert (
        afd_config_from_mapping(
            {"compute_gate_on_attention": 0}
        ).compute_gate_on_attention
        is False
    )


def test_connector_extra_config_is_extracted_for_connector_parser():
    raw = {
        "connector": "CAMAsyncAFDConnector",
        "role": "attention",
        "connector_extra_config": {
            "dynamicQuant": "1",
        },
    }

    assert connector_extra_config_from_mapping(raw) == {
        "dynamicQuant": "1",
    }


def test_parse_async_dp_config_from_async_alias():
    config = parse_afd_config(
        {
            "afd": {
                "connector": "CAMAsyncAFDConnector",
                "role": "attention",
                "async": "true",
            },
        },
    )

    assert config.async_dp is True


def test_async_dp_requires_async_connector():
    with pytest.raises(ValueError, match="AFD async mode requires"):
        parse_afd_config(
            {
                "afd": {
                    "connector": "CAMP2pAFDConnector",
                    "role": "attention",
                    "async": True,
                },
            },
        )


def test_original_common_afd_field_aliases_are_supported():
    raw = {
        "afd_role": "ffn",
        "afd_connector": "P2pNcclAFDConnector",
        "afd_host": "localhost",
        "afd_port": 2345,
    }
    config = afd_config_from_mapping(raw)

    assert config.role == "ffn"
    assert config.connector == "P2pNcclAFDConnector"
    assert config.afd_host == "localhost"
    assert config.afd_port == 2345


def test_afd_process_group_timeout_s_defaults_and_is_configurable():
    assert afd_config_from_mapping({}).afd_process_group_timeout_s == 120

    config = afd_config_from_mapping({"afd_process_group_timeout_s": "300"})

    assert config.afd_process_group_timeout_s == 300


def test_afd_process_group_timeout_s_must_be_positive():
    with pytest.raises(
        ValueError, match="afd_process_group_timeout_s must be positive"
    ):
        afd_config_from_mapping({"afd_process_group_timeout_s": 0})


def test_has_afd_config_only_checks_presence():
    source = {"afd": {"role": "decode"}}

    assert has_afd_config(source) is True
    with pytest.raises(ValueError, match="AFD role must be one of"):
        is_afd_active(source)


def test_is_afd_active_requires_common_config_validity():
    assert is_afd_active({"afd": {"role": "attention"}}) is True
    assert is_afd_active({}) is False


@pytest.mark.parametrize(
    "connector,enabled,expected",
    [
        ("CAMAsyncAFDConnector", True, True),
        ("CAMAsyncAFDConnector", False, False),
        ("CAMP2pAFDConnector", False, False),
    ],
)
def test_is_afd_async_dp_is_selector_not_activation_validator(
    connector, enabled, expected
):
    source = {
        "afd": {
            "connector": connector,
            "async": enabled,
            "role": "decode",
        },
    }

    assert is_afd_async_dp(SimpleNamespace(additional_config=source)) is expected
    with pytest.raises(ValueError, match="AFD role must be one of"):
        is_afd_active(source)


def test_common_config_rejects_float_int_values():
    with pytest.raises(TypeError, match="num_attention_ranks must be an integer"):
        afd_config_from_mapping({"num_attention_ranks": 2.5})


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"role": "decode"}, "AFD role must be one of"),
        ({"connector": "tcp"}, "AFD connector must be one of"),
        ({"unknown": True}, "unknown AFD config field"),
    ],
)
def test_validation_errors_are_clear(raw, message):
    with pytest.raises((TypeError, ValueError), match=message):
        afd_config_from_mapping(raw)


def test_role_mismatch_fails_fast():
    with pytest.raises(ValueError, match="AFD role mismatch"):
        afd_config_from_mapping(
            {"role": "ffn"},
            expected_role="attention",
        )


def test_compute_hash_changes_for_graph_affecting_fields():
    attention = AFDConfig(role="attention")
    ffn = AFDConfig(role="ffn")

    assert attention.compute_hash() != ffn.compute_hash()


@pytest.mark.parametrize(
    "connector", ["CAMAsyncAFDConnector", "CAMAsyncMegaAFDConnector"]
)
def test_async_connectors_enable_independent_dp(connector):
    source = {"afd": {"connector": connector, "role": "attention", "async": True}}
    assert parse_afd_config(source).async_dp
    assert is_afd_async_dp(source)
    source["afd"]["async"] = False
    assert not is_afd_async_dp(source)


def test_default_afd_config_is_native_and_hash_is_stable():
    config = afd_config_from_mapping({})
    assert config.ffn_compute_backend == "native"
    assert config.mega_ffn_execution_mode == "persistent"
    assert config.compute_gate_on_attention is False
    assert config.compute_hash() == afd_config_from_mapping({}).compute_hash()


def test_gate_placement_changes_hash():
    config = afd_config_from_mapping({})
    gate_on_attention = afd_config_from_mapping({"compute_gate_on_attention": True})
    assert gate_on_attention.compute_hash() != config.compute_hash()


def test_mega_ffn_execution_mode_changes_hash():
    # Only persistent is currently valid; compare an unvalidated variant to
    # exercise the hash factor without admitting another execution mode.
    config = AFDConfig()
    changed = replace(config, mega_ffn_execution_mode="normal")
    assert changed.compute_hash() != config.compute_hash()


def test_compute_backend_is_explicit_and_hashed():
    native = AFDConfig(
        connector="CAMAsyncAFDConnector", async_dp=True, compute_gate_on_attention=True
    )
    mega = replace(native, ffn_compute_backend="mega_ffn")
    native.validate()
    mega.validate()
    assert native.compute_hash() != mega.compute_hash()
    assert mega.mega_ffn_execution_mode == "persistent"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ffn_compute_backend": "unknown"},
        {"mega_ffn_execution_mode": "normal"},
        {"ffn_compute_backend": "mega_ffn"},
    ],
)
def test_invalid_compute_backend_rejected(kwargs):
    from afd_plugin.config import AFDConfig

    with pytest.raises(ValueError):
        AFDConfig(**kwargs).validate()

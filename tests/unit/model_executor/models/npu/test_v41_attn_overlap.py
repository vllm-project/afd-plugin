# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU admission of the V4.1 DA attention-stage overlap; no Device stream runs."""

import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

import torch  # noqa: E402
from vllm.config import CUDAGraphMode  # noqa: E402
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl  # noqa: E402

from afd_plugin.model_executor.models.npu.v41_attn_overlap import (  # noqa: E402
    AFDV41AttnOverlapImpl,
    install_attn_overlap,
)
from tests.unit.fakes.vllm_config import npu_v41_dbo_config  # noqa: E402

MAX_NUM_SEQS = 8
EXTRA = "additional_config.afd.connector_extra_config"
GRAPH_MODE = "compilation_config.cudagraph_mode"
DECODE_THRESHOLD = "parallel_config.dbo_decode_token_threshold"
# Each path of _preprocess returns its own name instead of touching a Device.
UPSTREAM = "upstream"
OVERLAP = "overlap"
# DBO without rank-local Engram state, so only the decode split can refuse.
DECODE_DBO = (
    ("parallel_config.enable_dbo", True),
    ("engram_config.dp_shared_memory", True),
)
ADMITTED_WORKERS = [
    pytest.param((), id="no-dbo"),
    pytest.param(
        (*DECODE_DBO, (DECODE_THRESHOLD, MAX_NUM_SEQS + 1)),
        id="decode-dbo-never-splits",
    ),
]
REFUSED_WORKERS = [
    pytest.param(((EXTRA, {"dynamicQuant": 0}),), id="no-pd-role"),
    pytest.param(((f"{EXTRA}.cam_v2_pd_role", "pa"),), id="pa"),
    *[
        pytest.param(((GRAPH_MODE, CUDAGraphMode[mode]),), id=mode.lower())
        for mode in ("NONE", "FULL_DECODE_ONLY", "PIECEWISE", "FULL_AND_PIECEWISE")
    ],
    pytest.param((("parallel_config.tensor_parallel_size", 2),), id="tp"),
    pytest.param((("parallel_config.pipeline_parallel_size", 2),), id="pp"),
    pytest.param((("parallel_config.prefill_context_parallel_size", 2),), id="pcp"),
    pytest.param((("parallel_config.decode_context_parallel_size", 2),), id="dcp"),
    pytest.param(
        (("parallel_config.use_sequence_parallel_moe", True),), id="sp-moe"
    ),
    pytest.param((("lora_config", object()),), id="lora"),
    pytest.param((("speculative_config", object()),), id="speculative"),
    # Rank-local Engram attention state under DBO.
    pytest.param((("parallel_config.enable_dbo", True),), id="private-engram-dbo"),
    pytest.param(DECODE_DBO, id="decode-dbo-threshold-1"),
    pytest.param(
        (*DECODE_DBO, (DECODE_THRESHOLD, None)), id="decode-dbo-threshold-unset"
    ),
    pytest.param(
        (*DECODE_DBO, (DECODE_THRESHOLD, MAX_NUM_SEQS)),
        id="decode-dbo-threshold-reached",
    ),
]


@pytest.fixture
def da_config():
    """A DA worker the overlap admits: FULL graph, single instance, no DBO."""
    config = npu_v41_dbo_config()
    config.parallel_config.enable_dbo = False
    config.scheduler_config.max_num_seqs = MAX_NUM_SEQS
    config.lora_config = None
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    config.additional_config["afd"]["connector_extra_config"].update(
        cam_version="v2", cam_v2_pd_role="da", attention_topology="da"
    )
    return config


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setattr(AscendDSAV41Impl, "_preprocess", lambda *args: UPSTREAM)
    monkeypatch.setattr(
        AFDV41AttnOverlapImpl, "_overlap_preprocess", lambda *args: OVERLAP
    )


def _set(config, path, value):
    """Assign ``value`` at a dotted path through attributes and mappings."""
    *parents, leaf = path.split(".")
    owner = config
    for name in parents:
        owner = owner[name] if isinstance(owner, dict) else getattr(owner, name)
    if isinstance(owner, dict):
        owner[leaf] = value
    else:
        setattr(owner, leaf, value)


def _native_impl(multistream=False):
    """The plain upstream impl, without its Device constructor."""
    impl = object.__new__(AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = multistream
    return impl


def _layers(count):
    """``count`` native layers and their attention modules."""
    impls = [_native_impl() for _ in range(count)]
    return impls, [SimpleNamespace(v41_impl=impl) for impl in impls]


def _batch(*, tokens=2, replicated=False, swa_replicated=False):
    local = SimpleNamespace(
        swa=SimpleNamespace(
            num_actual_tokens=tokens,
            global_metadata=object() if swa_replicated else None,
        )
    )
    return torch.zeros(3, 2), local, object() if replicated else local


@pytest.mark.parametrize("changes", ADMITTED_WORKERS)
def test_admitted_da_moves_native_layers_in_place(da_config, changes):
    for path, value in changes:
        _set(da_config, path, value)
    impls, attentions = _layers(2)

    assert install_attn_overlap(da_config, attentions) == 2
    assert [attention.v41_impl for attention in attentions] == impls
    assert [type(impl) for impl in impls] == [AFDV41AttnOverlapImpl] * 2
    # A repeated install keeps each instance as it is.
    assert install_attn_overlap(da_config, attentions) == 2
    assert [attention.v41_impl for attention in attentions] == impls
    assert [type(impl) for impl in impls] == [AFDV41AttnOverlapImpl] * 2


@pytest.mark.parametrize("changes", REFUSED_WORKERS)
def test_other_workers_keep_every_layer_as_upstream_built_it(da_config, changes):
    for path, value in changes:
        _set(da_config, path, value)
    impls, attentions = _layers(2)

    assert install_attn_overlap(da_config, attentions) == 0
    assert [type(impl) for impl in impls] == [AscendDSAV41Impl] * 2


def test_layers_upstream_must_keep_are_left_alone(da_config):
    multistream = _native_impl(multistream=True)
    foreign = SimpleNamespace()
    eligible = _native_impl()
    kept_and_eligible = [
        SimpleNamespace(v41_impl=impl) for impl in (multistream, foreign, eligible)
    ]

    assert install_attn_overlap(da_config, kept_and_eligible) == 1
    assert type(multistream) is AscendDSAV41Impl
    assert type(foreign) is SimpleNamespace
    assert type(eligible) is AFDV41AttnOverlapImpl


def test_install_writes_no_log_line(da_config, capsys, caplog):
    caplog.set_level(logging.WARNING)
    _, admitted = _layers(1)
    assert install_attn_overlap(da_config, admitted) == 1
    da_config.parallel_config.tensor_parallel_size = 2
    _, refused = _layers(1)
    assert install_attn_overlap(da_config, refused) == 0

    assert capsys.readouterr() == ("", "")
    assert caplog.records == []


@pytest.mark.parametrize(
    "case,path",
    [
        pytest.param({}, OVERLAP, id="plain-batch"),
        pytest.param({"tokens": 0}, UPSTREAM, id="empty-batch"),
        pytest.param({"replicated": True}, UPSTREAM, id="replicated-cache"),
        pytest.param({"swa_replicated": True}, UPSTREAM, id="replicated-swa-cache"),
        pytest.param({"swa_on_main": True}, UPSTREAM, id="swa-write-on-main-stream"),
    ],
)
def test_batch_upstream_excludes_keeps_serial_path(
    da_config, monkeypatch, routes, case, path
):
    impls, attentions = _layers(1)
    impl = impls[0]
    install_attn_overlap(da_config, attentions)
    if case.get("swa_on_main"):
        monkeypatch.setattr(
            impl, "_write_swa_cache_on_main_stream", lambda *args: True
        )
    hidden, local, global_metadata = _batch(
        **{name: value for name, value in case.items() if name != "swa_on_main"}
    )

    assert impl._preprocess(None, hidden, local, global_metadata) == path


def test_uninstalled_impl_runs_upstream(routes):
    impl = object.__new__(AFDV41AttnOverlapImpl)
    hidden, local, _ = _batch()

    assert impl._preprocess(None, hidden, local, local) == UPSTREAM

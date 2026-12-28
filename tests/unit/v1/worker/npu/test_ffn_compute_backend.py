# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ownership and ordering when the pooled bank cannot coexist with the model."""

from collections import namedtuple
from types import SimpleNamespace

import pytest


@pytest.fixture
def staging(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        release_routed_expert_weights,
    )

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    bundles, routes = {}, {}
    for layer in (7, 2):
        values = [
            torch.full((2, 3), 10 * layer + i, dtype=torch.uint8) for i in range(4)
        ]
        a, b, c, d = values
        bundles[layer] = SimpleNamespace(
            w13=a, w13_scale=b, w2=c, w2_scale=d, num_local_experts=2
        )
        routes[layer] = SimpleNamespace(
            w13_weight=a,
            w13_weight_scale=b,
            w2_weight=c,
            w2_weight_scale=d,
        )

    def release(layers):
        release_routed_expert_weights(layers, routes)

    return SimpleNamespace(
        torch=torch,
        Bank=namedtuple("Bank", "group_keys hidden intermediate w13 s13 w2 s2"),
        bundles=bundles,
        routes=routes,
        model=SimpleNamespace(release_expert_weight_layers=release),
    )


def _pack(staging, fail_layer=None):
    def pack(args, matrices, rank_idx, scales):
        (layer,) = matrices
        assert staging.routes[7].w13_weight is staging.bundles[7].w13
        if fail_layer == layer:
            raise ValueError(f"bad layer {layer}")
        a, c = matrices[layer]
        b, d = scales[layer]
        keys = tuple((layer, rank_idx * 2 + i) for i in range(2))
        return staging.Bank(keys, 128, 64, a, b, c, d)

    return pack


@pytest.mark.parametrize("fail", [False, True])
def test_stage_bank_transfers_only_after_last_layer(staging, fail):
    from afd_plugin.v1.worker.npu.ffn_compute_backend import _stage_persistent_bank

    pack = _pack(staging, fail_layer=2 if fail else None)
    if fail:
        with pytest.raises(ValueError, match="bad layer 2"):
            _stage_persistent_bank(
                staging.model,
                staging.bundles,
                pack,
                None,
                3,
                staging.torch.device("cpu"),
            )
        for layer in (7, 2):
            assert staging.routes[layer].w13_weight is staging.bundles[layer].w13
            assert staging.routes[layer].w2_weight is staging.bundles[layer].w2
        return

    result = _stage_persistent_bank(
        staging.model,
        staging.bundles,
        pack,
        None,
        3,
        staging.torch.device("cpu"),
    )
    assert result.group_keys == ((7, 6), (7, 7), (2, 6), (2, 7))
    for i, tensor in enumerate(result[3:]):
        assert tensor[:, 0].tolist() == [70 + i, 70 + i, 20 + i, 20 + i]
    assert not staging.bundles
    assert all(
        getattr(routes, name) is None
        for routes in staging.routes.values()
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        )
    )


def test_staged_draft_keeps_target_stride_and_retires_each_loader(staging):
    from afd_plugin.v1.worker.npu.ffn_compute_backend import _stage_persistent_bank

    target, draft = staging.bundles
    small = staging.bundles[draft]
    small.num_local_experts = 1
    for name in ("w13", "w2", "w13_scale", "w2_scale"):
        setattr(small, name, getattr(small, name)[:1])

    released = []

    def owner(layer):
        def release(layers):
            assert layers == (layer,)
            staging.model.release_expert_weight_layers(layers)
            released.append(layer)

        return SimpleNamespace(
            get_experts_layer_indices=lambda: (layer,),
            release_expert_weight_layers=release,
        )

    result = _stage_persistent_bank(
        owner(target),
        staging.bundles,
        _pack(staging),
        None,
        3,
        staging.torch.device("cpu"),
        draft_model=owner(draft),
        stride=2,
    )
    assert released == [target, draft]
    assert result.group_keys == ((7, 6), (7, 7), (2, 6), (2, 7))
    for i, tensor in enumerate(result[3:]):
        assert tensor[:, 0].tolist() == [70 + i, 70 + i, 20 + i, 0]


def test_upload_failure_happens_after_irreversible_ownership_transfer(
    staging, monkeypatch
):
    import afd_plugin.v1.worker.npu.ffn_compute_backend as backend

    observed = {}

    def fail_upload(*_args):
        observed["retired"] = all(
            getattr(routes, name) is None
            for routes in staging.routes.values()
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            )
        )
        raise RuntimeError("device upload failed")

    monkeypatch.setattr(backend, "_upload_persistent_bank", fail_upload)
    with pytest.raises(RuntimeError, match="device upload failed"):
        backend._stage_persistent_bank(
            staging.model,
            staging.bundles,
            _pack(staging),
            None,
            3,
            staging.torch.device("cpu"),
        )

    assert observed["retired"]
    assert not staging.bundles
    with pytest.raises(RuntimeError, match="already retired"):
        staging.model.release_expert_weight_layers(tuple(staging.routes))


def test_stage_bank_holds_worker_lock_through_device_upload(staging, monkeypatch):
    import fcntl
    import tempfile
    from pathlib import Path

    import afd_plugin.v1.worker.npu.ffn_compute_backend as backend

    upload = backend._upload_persistent_bank

    def contended_upload(*args):
        with (
            (Path(tempfile.gettempdir()) / "afd-megaffn-pack.lock").open(
                "a"
            ) as other_worker,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(other_worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return upload(*args)

    monkeypatch.setattr(backend, "_upload_persistent_bank", contended_upload)
    result = backend._stage_persistent_bank(
        staging.model,
        staging.bundles,
        _pack(staging),
        None,
        3,
        staging.torch.device("cpu"),
    )

    assert result.group_keys == ((7, 6), (7, 7), (2, 6), (2, 7))


def _load_megakernel_packers():
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.find_spec("blockrt")
    locations = spec.submodule_search_locations if spec is not None else None
    if not locations:
        return pytest.skip("MegaKernel Python sources are unavailable")
    package = Path(locations[0])
    modules = {}
    for name, relative in (
        ("mega_ffn_args", "models/mega_ffn/ffn_args.py"),
        ("mega_ffn_weight_loader", "models/mega_ffn/weight_loader.py"),
    ):
        module_spec = importlib.util.spec_from_file_location(name, package / relative)
        assert module_spec is not None and module_spec.loader is not None
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
        modules[name] = module
    return modules["mega_ffn_args"], modules["mega_ffn_weight_loader"]


def test_layer_staging_matches_megakernel_whole_bank_exactly(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    args_module, weight_loader = _load_megakernel_packers()
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        release_routed_expert_weights,
    )
    from afd_plugin.v1.worker.npu.ffn_compute_backend import _stage_persistent_bank

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    args = args_module.MegaFfnArgs(
        hidden_size=64,
        moe_intermediate_size=64,
        n_routed_experts=2,
        num_experts_per_tok=1,
    )
    bundles, matrices, routes = {}, {}, {}
    for layer in (7, 2):
        w13 = (
            torch.linspace(-2.0 + layer / 10, 2.0 + layer / 10, 2 * 64 * 128)
            .reshape(2, 64, 128)
            .to(torch.bfloat16)
        )
        w2 = (
            torch.linspace(-1.0 + layer / 10, 1.0 + layer / 10, 2 * 64 * 64)
            .reshape(2, 64, 64)
            .to(torch.bfloat16)
        )
        matrices[layer] = (w13, w2)
        bundles[layer] = SimpleNamespace(
            w13=w13,
            w2=w2,
            w13_scale=None,
            w2_scale=None,
            num_local_experts=2,
        )
        routes[layer] = SimpleNamespace(w13_weight=w13, w2_weight=w2)
    model = SimpleNamespace(
        release_expert_weight_layers=lambda layers: release_routed_expert_weights(
            layers, routes
        )
    )

    whole = weight_loader.build_service_weights(args, matrices, rank_idx=1)
    staged = _stage_persistent_bank(
        model,
        bundles,
        weight_loader.build_service_weights,
        args,
        1,
        torch.device("cpu"),
    )

    assert staged.group_keys == whole.group_keys
    assert (staged.hidden, staged.intermediate) == (whole.hidden, whole.intermediate)
    for staged_tensor, whole_tensor in zip(staged[3:], whole[3:], strict=True):
        assert torch.equal(staged_tensor, whole_tensor)


def test_mxfp4_layer_staging_matches_megakernel_whole_bank_bytes(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    args_module, weight_loader = _load_megakernel_packers()
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        release_routed_expert_weights,
    )
    from afd_plugin.v1.worker.npu.ffn_compute_backend import _stage_persistent_bank

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    args = args_module.MegaFfnArgs(
        hidden_size=64,
        moe_intermediate_size=64,
        n_routed_experts=2,
        num_experts_per_tok=1,
    )
    generator = torch.Generator().manual_seed(17)
    bundles, matrices, scales, routes = {}, {}, {}, {}
    for layer in (7, 2):
        w13 = torch.randint(
            0, 256, (2, 128, 32), dtype=torch.uint8, generator=generator
        )
        w2 = torch.randint(0, 256, (2, 64, 32), dtype=torch.uint8, generator=generator)
        w13_scale = torch.randint(
            0, 256, (2, 128, 2), dtype=torch.uint8, generator=generator
        )
        w2_scale = torch.randint(
            0, 256, (2, 64, 2), dtype=torch.uint8, generator=generator
        )
        matrices[layer] = (w13, w2)
        scales[layer] = (w13_scale, w2_scale)
        bundles[layer] = SimpleNamespace(
            w13=w13,
            w2=w2,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            num_local_experts=2,
        )
        routes[layer] = SimpleNamespace(
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
        )
    model = SimpleNamespace(
        release_expert_weight_layers=lambda layers: release_routed_expert_weights(
            layers, routes
        )
    )

    whole = weight_loader.build_service_weights(
        args, matrices, rank_idx=1, scales=scales
    )
    staged = _stage_persistent_bank(
        model,
        bundles,
        weight_loader.build_service_weights,
        args,
        1,
        torch.device("cpu"),
    )

    assert staged.group_keys == whole.group_keys
    assert (staged.hidden, staged.intermediate) == (whole.hidden, whole.intermediate)
    for staged_tensor, whole_tensor in zip(staged[3:], whole[3:], strict=True):
        assert staged_tensor.dtype == whole_tensor.dtype
        assert torch.equal(
            staged_tensor.view(torch.uint8), whole_tensor.view(torch.uint8)
        )
    assert all(
        getattr(routes, name) is None
        for routes in routes.values()
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        )
    )

# SPDX-License-Identifier: Apache-2.0
"""Phase-3 real MegaFFN service peer over a CAM V2 A5 PD session.

``build_peer(session, device, rank, layers)`` must be called BEFORE
``session.initialize``; the returned peer's ``start()`` runs after it.
Topology: 2A2F mixed 1PA/1DA, TP=PCP=1, A-DP-F EP (ffn_size=2, 384 routed
experts, 192 local per F rank), hidden=5120, topk=6. Weights are real
DeepSeek V4.1 Flash 1214 packed MXFP4 with E8M0 scales.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from afd_plugin.model_executor.ffn.npu.expert_weights import expert_weight_bundle

HIDDEN = 5120
INTERMEDIATE = 2304
TOPK = 6
LOCAL_EXPERTS = 192
ROUTED_EXPERTS = 384  # EP=2 F ranks x 192 local experts
FFN_SIZE = ROUTED_EXPERTS // LOCAL_EXPERTS
ROUTED_SCALING_FACTOR = 1.5


def _checkpoint_model(layer_ids, device, ep):
    import json
    from pathlib import Path
    from safetensors import safe_open

    root = Path("/mnt/share/DeepSeek-V4.1-Flash-1214")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    bundles = {}
    for layer in layer_ids:
        prefix = f"layers.{layer}.ffn.experts."
        start = LOCAL_EXPERTS * ep
        shard = index[f"{prefix}{start}.w1.weight"]
        print("MXFP4", root, shard, layer, start, flush=True)
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            def load(parts, kind, rows, cols):
                result = torch.empty((LOCAL_EXPERTS, len(parts), rows, cols), dtype=torch.uint8)
                for i, dest in enumerate(result):
                    for part, target in zip(parts, dest, strict=True):
                        name = f"{prefix}{start+i}.{part}.{kind}"
                        src = f.get_tensor(name)
                        expected = torch.int8 if kind == "weight" else torch.float8_e8m0fnu
                        if src.dtype != expected or src.shape != target.shape:
                            raise ValueError(name)
                        target.copy_(src.view(torch.uint8))
                return result.flatten(1, 2).to(device)

            w13 = load(("w1", "w3"), "weight", INTERMEDIATE, HIDDEN // 2)
            w2 = load(("w2",), "weight", HIDDEN, INTERMEDIATE // 2)
            s13 = load(("w1", "w3"), "scale", INTERMEDIATE, HIDDEN // 32)
            s2 = load(("w2",), "scale", HIDDEN, INTERMEDIATE // 32)
        moe = SimpleNamespace(
            experts=SimpleNamespace(
                routed_experts=SimpleNamespace(
                    w13_weight=w13,
                    w2_weight=w2,
                    w13_weight_scale=s13,
                    w2_weight_scale=s2,
                    hidden_size=HIDDEN,
                    intermediate_size_per_partition=INTERMEDIATE,
                    dynamic_eplb=False,
                    activation=SimpleNamespace(value="silu"),
                ),
                _shared_experts=None,
                moe_config=SimpleNamespace(
                    swiglu_limit=10.0,
                    swiglu_alpha=1,
                    swiglu_beta=0,
                    activation_situ_beta=None,
                    activation_situ_linear_beta=None,
                ),
            )
        )
        bundles[layer] = expert_weight_bundle(
            layer, moe, routed_scaling_factor=ROUTED_SCALING_FACTOR
        )
    return SimpleNamespace(
        get_experts_layer_indices=lambda: layer_ids,
        get_ffn_layer_id_limit=lambda: max(layer_ids) + 1,
        get_expert_weight_bundles=lambda: bundles,
        release_expert_weight_layers=lambda layers: None,
    )


class _ConnectorAdapter:
    """Thin connector facade: session.prepare_megaffn_service and friends."""

    def __init__(self, session: Any, rank: int, layers: tuple[int, ...]) -> None:
        self._session = session
        self.topology = session.topology
        self.is_initialized = False
        self.topk = TOPK
        self.ffn_size = FFN_SIZE
        self.expert_per_rank = LOCAL_EXPERTS
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(num_hidden_layers=max(layers) + 1)
            )
        )
        startup = getattr(session, "startup", None)
        self.graph_startup = startup
        extra = getattr(startup, "extra_info", None)
        if extra is None:
            extra = SimpleNamespace(registration_timeout_s=600)
        self.extra_info = extra

    def ffn_session(self):
        return self._session

    def prepare_megaffn_service(
        self, layer_ids: tuple[int, ...], local_experts: int, device: torch.device
    ):
        return self._session.prepare_megaffn_service(layer_ids, local_experts, device)

    def release_megaffn_service(self) -> None:
        self._session.release_megaffn_service()


class Peer:
    """Handle over one live MegaFFN persistent service on this F rank."""

    def __init__(self, backend, connector: _ConnectorAdapter) -> None:
        self._backend = backend
        self._connector = connector

    def start(self) -> None:
        self._backend.start(self._connector)

    def serve(self, store):
        from time import monotonic

        deadline = monotonic() + 300
        epochs = 0
        while not store.check(["da_done"]):
            if monotonic() >= deadline:
                raise TimeoutError("waiting for DA completion")
            self._backend.execute_step()
            epochs += 1
        self._backend.request_service_stop()
        while not self._backend.service_stopped:
            if monotonic() >= deadline:
                raise TimeoutError("waiting for service drain")
            self._backend.execute_step()
        print("Persistent epochs", epochs, flush=True)

    def stop(self):
        self._backend.stop()


def build_peer(
    session: Any, device: torch.device, rank: int, layers: tuple[int, ...]
) -> Peer:
    """Build the real MegaFFN service for one FFN rank.

    Must be called before ``session.initialize``. ``layers`` is the tuple of
    dense (contiguous-from-zero) target MoE layer IDs owned by this rank.
    """
    from afd_plugin.v1.worker.npu.ffn_compute_backend import MegaFFNServiceBackend

    if not layers or tuple(layers) != tuple(range(len(layers))):
        raise ValueError("Persistent PD requires dense target layer IDs")
    afd_config = SimpleNamespace(compute_gate_on_attention=True)
    backend = MegaFFNServiceBackend(afd_config, device, requested_mode="eager")
    connector = _ConnectorAdapter(session, rank, layers)
    model = _checkpoint_model(tuple(layers), device, rank - 2)
    backend.build(model, None, connector, tuple(layers))
    return Peer(backend, connector)

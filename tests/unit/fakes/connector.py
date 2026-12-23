# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A recording ``AFDRoutedExpertsConnector`` for worker and runner tests.

Constructed without ``AFDConnectorBase.__init__`` (no vLLM config needed).
``events`` records the lifecycle and data-path calls in order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any

from afd_plugin.connectors import (
    AFDA2FTransferPayload,
    AFDRoutedExpertsConnector,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.base import FFNExecutionSession


class FakeFFNSession(FFNExecutionSession):
    """Configurable host lifecycle seam, with no device behavior."""

    supports_megaffn_service = True
    registered_work = None

    def __init__(
        self,
        *,
        serving: Iterable[bool] = (),
        requires_drain: bool = False,
        drain_error: Exception | None = None,
        finish_error: Exception | None = None,
        transactions: int = 0,
    ) -> None:
        self.requires_drain = requires_drain
        self.serving = iter(serving)
        self.drain_error = drain_error
        self.finish_error = finish_error
        self.transactions = transactions
        self.receiver_finished = False
        self.quiet_result = "quiet"

    def wait_for_source_quiet(self, timeout_seconds: float | None = None) -> str:
        return self.quiet_result

    def keep_serving(self, shutdown_requested: bool) -> bool:
        return next(self.serving, not shutdown_requested)

    def drain(self, run_one: Callable[[], None]) -> None:
        for _ in range(self.transactions):
            run_one()
        if self.drain_error is not None:
            raise self.drain_error

    def finish_receiver(self) -> None:
        if self.finish_error is not None:
            raise self.finish_error
        self.receiver_finished = True

    def validate_shutdown(self) -> None:
        if self.requires_drain and not self.receiver_finished:
            raise RuntimeError("receiver has not finished; retain resources")


class FakeRoutedConnector(AFDRoutedExpertsConnector):
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.control_updates: list[Any] = []
        self.init_kwargs: dict[str, Any] | None = None
        self.initialized = False
        self.control_plane = self  # type: ignore[assignment]

    @classmethod
    def parse_extra_config(cls, raw):
        return None

    @property
    def is_initialized(self) -> bool:
        return self.initialized

    def close(self) -> None:
        self.events.append(("close",))

    def init_afd_connector(self, *, moe_layer_indices=None, local_experts=None):
        self.init_kwargs = {
            "moe_layer_indices": moe_layer_indices,
            "local_experts": local_experts,
        }
        self.initialized = True

    # Control plane: the fake serves as its own.
    def update_state_from_dp_metadata(self, payload) -> None:
        self.control_updates.append(payload)

    def send_attn_output(self, hidden_states, context, **kwargs) -> None:
        self.events.append(("send_attn",))

    def recv_ffn_output(self, ref_tensor, ubatch_idx=0, **kwargs):
        return ref_tensor

    def recv_attn_output(self, ubatch_idx=0, **kwargs):
        assert not kwargs, "the routed path passes no P2P receive options"
        self.events.append(("recv", ubatch_idx))
        return AFDA2FTransferPayload(
            hidden_states=f"rows{ubatch_idx}",
            context=AFDTransferContext(
                metadata=AFDTransferMetadata.create_ffn_metadata(
                    layer_idx=0,
                    stage_idx=ubatch_idx,
                    seq_lens=[1],
                ),
            ),
        )

    def run_experts(self, payload, weights):
        self.events.append(("run", payload.hidden_states, weights))
        return f"out({payload.hidden_states})"

    def send_ffn_output(self, ffn_output, context, **kwargs) -> None:
        self.events.append(("send", ffn_output, context.metadata.stage_idx))

    def synchronize_lanes(self) -> None:
        self.events.append(("sync",))


class ProxyConnector:
    def __init__(self, events: list[tuple]) -> None:
        self.events = events

    def send_attn_output(self, hidden_states, context, **kwargs) -> None:
        self.events.append(("send", hidden_states, context, kwargs))

    def recv_ffn_output(self, *, ref_tensor, ubatch_idx, context=None):
        self.events.append(("recv", ref_tensor, ubatch_idx))
        return ref_tensor * 0.25


def install_proxy_context(monkeypatch, events, *, stage_idx=2, yield_module=None):
    connector = ProxyConnector(events)
    afd_metadata = SimpleNamespace(connector=connector, stage_idx=9)
    forward_context = SimpleNamespace(ubatch_idx=stage_idx)
    from afd_plugin.model_executor.ffn import remote

    def record_yield(hidden_states, *, role):
        events.append(("yield", hidden_states, role))
        # A DBO yield resumes in the other microbatch's context.
        forward_context.ubatch_idx = stage_idx + 1
        return hidden_states

    monkeypatch.setattr(
        remote, "get_afd_metadata_from_forward_context", lambda: afd_metadata
    )
    monkeypatch.setattr(remote, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(yield_module or remote, "maybe_apply_dbo_yield", record_yield)
    return afd_metadata

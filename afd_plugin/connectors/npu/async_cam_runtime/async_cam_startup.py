# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-only Async CAM graph startup protocol, before and after HCCL setup."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch.distributed import Store

GRAPH_STARTUP_TIMEOUT_SECONDS = 30.0
POLL_SECONDS = 0.02


@dataclass(frozen=True)
class FFNGraphPlan:
    requested: Literal["eager", "full"] = "eager"
    executor_error: str = ""
    signature: str = ""
    layer_ids: tuple[int, ...] = ()
    requires_service_start: bool = False


def resolve_ffn_mode(plans: list[FFNGraphPlan]) -> str:
    if not plans or len({plan.requested for plan in plans}) != 1:
        raise ValueError("All FFN ranks must request the same execution mode")
    errors = [plan.executor_error for plan in plans if plan.executor_error]
    if errors:
        raise ValueError(
            "Async FFN layered executor is unsupported: "
            + "; ".join(dict.fromkeys(errors))
        )
    mode = plans[0].requested
    if mode not in ("eager", "full"):
        raise ValueError("Unknown Async FFN execution mode")
    execution = "FULL" if mode == "full" else "eager"
    if len({plan.requires_service_start for plan in plans}) != 1:
        raise ValueError("Async FFN service startup requirements differ across ranks")
    if plans[0].requires_service_start and mode != "eager":
        raise ValueError("MegaFFN registered transport requires eager startup")
    if len({plan.signature for plan in plans}) > 1:
        raise ValueError(
            f"Async FFN {execution} is unsupported: "
            "FFN executor signatures differ across ranks"
        )
    if not plans[0].signature or not plans[0].layer_ids:
        raise ValueError(f"Async FFN {execution} requires a loaded executor signature")
    if len({plan.layer_ids for plan in plans}) != 1:
        raise ValueError("Async FFN layer tables differ across ranks")
    return mode


class AsyncCAMGraphStartup:
    """Own Store negotiation and barriers, never device or service resources."""

    def __init__(self, world_rank: int, attn_size: int, world_size: int) -> None:
        self.world_rank = world_rank
        self.attn_size = attn_size
        self.world_size = world_size
        self.plan = FFNGraphPlan()
        self.mode = "eager"
        self.warmup_layer_id: int | None = None
        self.layer_ids: tuple[int, ...] = ()
        self.session_epoch = 0
        self.requires_service_start = False
        self._store: Store | None = None
        self._prefix = ""
        self._shared_errors = False
        self.da_window_count: int | None = None
        self.pa_window_count = 1

    def initialize(
        self,
        store: Store,
        transport_signature: str,
        *,
        da_offer: tuple[int, int] | None = None,
        pa_offer: tuple[int, int] | None = None,
    ) -> None:
        self._store = store
        if self.world_rank == 0:
            store.set("ffn_graph/nonce", uuid.uuid4().hex)
        nonce = store.get("ffn_graph/nonce").decode()
        self.session_epoch = int(nonce[:15], 16) or 1
        self._prefix = f"ffn_graph/{nonce}/"
        self._negotiate(
            self.plan if self.world_rank >= self.attn_size else None,
            transport_signature,
            da_offer,
            pa_offer,
        )

    def _keys(self, stage: str, ranks: range) -> list[str]:
        return [f"{self._prefix}{stage}/{rank}" for rank in ranks]

    def _publish(self, stage: str, value: str = "ready") -> None:
        assert self._store is not None
        if stage == "error":
            # Publish the shared signal first so new peers still fail if the
            # compatibility publication below loses its Store connection.
            self._store.set(f"{self._prefix}error", value)
        self._store.set(f"{self._prefix}{stage}/{self.world_rank}", value)

    def check_failure(self) -> None:
        assert self._store is not None
        signal = f"{self._prefix}error"
        if self._store.check([signal]):
            raise RuntimeError(self._store.get(signal).decode())
        if self._shared_errors:
            return
        for key in self._keys("error", range(self.world_size)):
            if self._store.check([key]):
                raise RuntimeError(self._store.get(key).decode())

    def fail(self, error: Exception) -> None:
        if self._store is not None:
            self._publish("error", str(error))

    def _wait(
        self, keys: list[str], timeout_seconds: float = GRAPH_STARTUP_TIMEOUT_SECONDS
    ) -> None:
        assert self._store is not None
        deadline = time.monotonic() + timeout_seconds
        while True:
            self.check_failure()
            if self._store.check(keys):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Async FFN graph handshake timed out; retain resources"
                )
            time.sleep(POLL_SECONDS)

    def phase(
        self, stage: str, *, timeout_seconds: float = GRAPH_STARTUP_TIMEOUT_SECONDS
    ) -> None:
        self._publish(stage)
        self._wait(self._keys(stage, range(self.world_size)), timeout_seconds)

    def _negotiate(
        self,
        plan: FFNGraphPlan | None,
        transport_signature: str,
        da_offer: tuple[int, int] | None = None,
        pa_offer: tuple[int, int] | None = None,
    ) -> None:
        assert self._store is not None
        try:
            self._publish(
                "plan",
                json.dumps(
                    {
                        "transport": transport_signature,
                        "shared_errors": True,
                        "da_offer": da_offer,
                        "pa_lane_v1": pa_offer,
                        "ffn": asdict(plan) if plan else None,
                    }
                ),
            )
            keys = self._keys("plan", range(self.world_size))
            self._wait(keys)
            entries = [json.loads(self._store.get(key)) for key in keys]
            # Old peers publish only per-rank errors; keep their original check path.
            self._shared_errors = all(
                entry.get("shared_errors", False) for entry in entries
            )
            plans = []
            for entry in entries[self.attn_size :]:
                fields = entry["ffn"]
                fields["layer_ids"] = tuple(fields["layer_ids"])
                plans.append(FFNGraphPlan(**fields))
            self.mode = resolve_ffn_mode(plans)
            ffn_plan = plans[0]
            self.layer_ids = ffn_plan.layer_ids
            self.requires_service_start = ffn_plan.requires_service_start
            validate_transport = self.mode == "full" or any(
                entry["transport"].startswith(
                    ("pull_v1:", "afd_async_v2:", "native_a5_single_batch:")
                )
                for entry in entries
            )
            if (
                validate_transport
                and len({entry["transport"] for entry in entries}) != 1
            ):
                raise ValueError("Async CAM graph transport signatures differ")
            if da_offer is not None:
                from afd_plugin.distributed.cam_v2_pd import DA_MAX_WINDOWS

                source_mask, _ = da_offer
                widths = set()
                for rank, entry in enumerate(entries):
                    offer = entry.get("da_offer")
                    if offer is None or offer[0] != source_mask:
                        raise ValueError(
                            "Async CAM peers disagree on the DA owner layout"
                        )
                    count = offer[1]
                    if source_mask & (1 << rank):
                        if not 1 <= count <= DA_MAX_WINDOWS:
                            raise ValueError(
                                "CAM V2 DA source supplied an invalid window count"
                            )
                        widths.add(count)
                    elif count != 0:
                        raise ValueError(
                            "Only Attention DA ranks can supply a window count"
                        )
                if len(widths) != 1:
                    raise ValueError(
                        "CAM V2 DA sources must agree on their window count"
                    )
                (self.da_window_count,) = widths
            # Single PA retains the legacy plan. For dual PA, every rank
            # (including DA and F) must understand that D2 is now P1.
            pa_offers = [entry.get("pa_lane_v1") for entry in entries]
            if any(offer and offer[1] > 1 for offer in pa_offers):
                if not pa_offer or not da_offer or not pa_offer[0]:
                    raise ValueError("Dual PA windows require a mixed CAM V2 plan")
                mask = pa_offer[0]
                if any(
                    offer != [mask, 2 if mask & (1 << rank) else 0]
                    for rank, offer in enumerate(pa_offers)
                ):
                    raise ValueError("Peers disagree on the dual PA window protocol")
                if self.da_window_count not in (1, 2):
                    raise ValueError("PA window 1 and DA window 2 share one lane")
                self.pa_window_count = 2
            if self.mode == "full":
                self.warmup_layer_id = ffn_plan.layer_ids[0]
        except Exception as exc:
            self.fail(exc)
            raise

    def failed_before_service_ready(self) -> bool:
        """A failed barrier on a rank that never opened service admits no work.

        Attention gates every dispatch on every FFN "service" key (both the
        graph warmup rendezvous and the eager path), so a rank whose own
        service key is missing has launched no receiver: no A request could
        have reached it, and its owner is safe to retire with bounded local
        cleanup. Checking only the other ranks' keys would force this rank
        to retain owners for a receiver that never started.
        """
        store = self._store
        if store is None or not store.check([f"{self._prefix}error"]):
            return False
        return not store.check(
            self._keys("service", range(self.world_rank, self.world_rank + 1))
        )

    def service_ready(self) -> None:
        self.check_failure()
        self._publish("service")

    def wait_service_ready(
        self, *, timeout_seconds: float = GRAPH_STARTUP_TIMEOUT_SECONDS
    ) -> None:
        self._wait(
            self._keys("service", range(self.attn_size, self.world_size)),
            timeout_seconds,
        )

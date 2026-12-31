# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-only Async CAM graph startup protocol, before and after HCCL setup."""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from dataclasses import asdict, dataclass
from threading import Event, Lock
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch.distributed import Store

GRAPH_STARTUP_TIMEOUT_SECONDS = 30.0
POLL_SECONDS = 0.02
logger = logging.getLogger(__name__)


class CandidatePlanRejectedError(ValueError):
    """All ranks rejected the same complete plan before creating a PG."""


@dataclass(frozen=True)
class FFNGraphPlan:
    requested: Literal["eager", "full"] = "eager"
    executor_error: str = ""
    signature: str = ""
    layer_ids: tuple[int, ...] = ()
    requires_service_start: bool = False
    quantization: str | None = None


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


def remaining_seconds(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if not math.isfinite(remaining) or remaining <= 0:
        raise TimeoutError("Async CAM recovery deadline expired")
    return remaining


class AsyncCAMGraphStartup:
    """Own Store negotiation and barriers, never device or service resources."""

    def __init__(
        self,
        world_rank: int,
        attn_size: int,
        world_size: int,
        *,
        recovery: bool = False,
        graph_recovery: bool = False,
        deadline: float | None = None,
    ) -> None:
        self.recovery = recovery
        # Local ownership and group-wide coordination are distinct. The latter
        # is resolved from the existing plan exchange, before any CAM traffic.
        self.graph_recovery = graph_recovery
        self.uses_graph = graph_recovery
        self.online_capable = False
        self.pause: bool | None = None
        self.previous_epoch: int | None = None
        self.attention_tp = 1
        self.attention_features: tuple[str, ...] = ()
        self.draft_layers: tuple[int, ...] = ()
        self.deadline = deadline
        self.world_rank = world_rank
        self.attn_size = attn_size
        self.world_size = world_size
        self.plan = FFNGraphPlan()
        self.mode = "eager"
        self.warmup_layer_id: int | None = None
        self.session_epoch = 0
        self.layer_ids: tuple[int, ...] = ()
        self.requires_service_start = False
        self.da_window_count: int | None = None
        self._store: Store | None = None
        self._prefix = ""
        self._shared_errors = False
        self._failed = Event()
        self._failure_lock = Lock()
        self._failure: Exception | None = None

    def initialize(
        self,
        store: Store,
        transport_signature: str,
        *,
        da_offer: tuple[int, int] | None = None,
    ) -> None:
        self._store = store
        if self.world_rank == 0:
            store.set("ffn_graph/nonce", uuid.uuid4().hex)
        if self.deadline is not None:
            self._wait(["ffn_graph/nonce"], self.deadline)
        nonce = store.get("ffn_graph/nonce").decode()
        self.session_epoch = int(nonce[:15], 16) or 1
        self._prefix = f"ffn_graph/{nonce}/"
        self._negotiate(
            self.plan if self.world_rank >= self.attn_size else None,
            transport_signature,
            da_offer,
        )

    def _keys(self, stage: str, ranks: range) -> list[str]:
        return [f"{self._prefix}{stage}/{rank}" for rank in ranks]

    def _publish(self, stage: str, value: str = "ready") -> None:
        assert self._store is not None
        self._store.set(f"{self._prefix}{stage}/{self.world_rank}", value)

    def _latch(self, error: Exception) -> bool:
        with self._failure_lock:
            if self._failure is not None:
                return False
            self._failure = error
            self._failed.set()
            return True

    def check_deadline(self) -> None:
        if self.deadline is not None:
            remaining_seconds(self.deadline)

    def raise_if_failed(self) -> None:
        """Local only: also safe during the Worker's final admission check."""
        if self._failure is not None:
            raise self._failure

    def check_failure(self) -> None:
        self.raise_if_failed()
        try:
            self._check_store_failure()
        except Exception as exc:
            # A peer already published, or the Store is gone. Never echo the
            # failure back to that Store from the watcher or RPC exception path.
            self._latch(exc)
        self.raise_if_failed()

    def _check_store_failure(self) -> None:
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
        if isinstance(error, CandidatePlanRejectedError):
            # Never turn a deterministic plan decision into a racing Store error.
            return
        if not self._latch(error) or self._store is None:
            return
        # Wake local waiters before any potentially blocking Store operation.
        # Keep the first shared cause and the per-rank legacy signal.
        try:
            message = str(error) or type(error).__name__
            self._store.compare_set(f"{self._prefix}error", "", message)
            self._publish("error", message)
        except Exception:
            logger.exception(
                "Could not publish CAM failure for rank %d", self.world_rank
            )

    def _bounded_deadline(self, deadline: float | None) -> float | None:
        if self.deadline is None:
            return deadline
        return self.deadline if deadline is None else min(deadline, self.deadline)

    def _wait(
        self,
        keys: list[str],
        deadline: float | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        assert self._store is not None
        deadline = self._bounded_deadline(deadline)
        recovery = deadline is not None
        if deadline is None:
            # Cold registration has its own relative timeout. Recovery uses
            # a single absolute budget, including all phases of the handshake.
            if timeout_seconds is None:
                timeout_seconds = GRAPH_STARTUP_TIMEOUT_SECONDS
            deadline = time.monotonic() + timeout_seconds
        while True:
            self.raise_if_failed()
            if recovery:
                remaining_seconds(deadline)
            self.check_failure()
            try:
                ready = self._store.check(keys)
            except Exception as exc:
                self._latch(exc)
                self.raise_if_failed()
                raise
            self.raise_if_failed()
            if ready:
                if recovery:
                    remaining_seconds(deadline)
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Async FFN graph handshake timed out; retain resources"
                )
            delay = (
                min(POLL_SECONDS, remaining_seconds(deadline))
                if recovery
                else POLL_SECONDS
            )
            if self.uses_graph:
                self._failed.wait(delay)
            else:
                time.sleep(delay)

    def phase(
        self,
        stage: str,
        deadline: float | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        deadline = self._bounded_deadline(deadline)
        if deadline is not None:
            remaining_seconds(deadline)
        if stage == "probe" and self.uses_graph and self.world_rank >= self.attn_size:
            # F already serves traffic. Keep its vote outstanding until every
            # A has completed its round trip, using only the existing keys.
            self._wait(self._keys(stage, range(self.attn_size)), deadline)
        self.raise_if_failed()
        self._publish(stage)
        self._wait(
            self._keys(stage, range(self.world_size)),
            deadline,
            timeout_seconds=timeout_seconds,
        )
        if deadline is not None:
            self.check_failure()
            remaining_seconds(deadline)

    def confirm_retirement(self, previous_epoch: int | None, deadline: float) -> None:
        """Account for every potential writer before destroying any old window."""
        assert self._store is not None
        remaining_seconds(deadline)
        self._publish(
            "quiescent",
            "replacement" if previous_epoch is None else str(previous_epoch),
        )
        keys = self._keys("quiescent", range(self.world_size))
        self._wait(keys, deadline)
        epochs = {self._store.get(key) for key in keys} - {b"replacement"}
        if len(epochs) != 1 or b"0" in epochs:
            raise RuntimeError("CAM survivors disagree on the retired session")
        self.check_failure()
        remaining_seconds(deadline)

    def _negotiate(
        self,
        plan: FFNGraphPlan | None,
        transport_signature: str,
        da_offer: tuple[int, int] | None = None,
    ) -> None:
        assert self._store is not None
        try:
            local_plan = asdict(plan) if plan else None
            if local_plan and not self.recovery:
                # Preserve the original cold-start plan for non-recovery peers.
                del local_plan["quantization"]
            payload = {
                "transport": transport_signature,
                "shared_errors": True,
                "da_offer": da_offer,
                "ffn": local_plan,
            }
            if self.recovery:
                payload.update(
                    recovery=True,
                    graph_recovery=self.graph_recovery,
                    online_capable=self.online_capable,
                    pause=self.pause,
                    previous_epoch=self.previous_epoch,
                )
                if self.attention_features:
                    payload["attention_features"] = self.attention_features
            self._publish("plan", json.dumps(payload))
            keys = self._keys("plan", range(self.world_size))
            self._wait(keys, self.deadline)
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
            self.online_capable = all(
                entry.get("online_capable", False) for entry in entries
            )
            if self.recovery and self.deadline is not None:
                self._resolve_order(entries)
            if self.pause is not None and any(plan.executor_error for plan in plans):
                # No participant can reach PG creation or publish candidate.
                # Keep the Store owner alive until everyone has read the plan.
                self._publish("rejected")
                if self.world_rank == 0:
                    self._wait(self._keys("rejected", range(self.world_size)))
                raise CandidatePlanRejectedError(
                    "FFN rejected the candidate execution plan"
                )
            self.mode = resolve_ffn_mode(plans)
            ffn_plan = plans[0]
            self.layer_ids = ffn_plan.layer_ids
            self.requires_service_start = ffn_plan.requires_service_start
            if any(entry.get("recovery", False) != self.recovery for entry in entries):
                raise ValueError("Async CAM recovery settings differ across ranks")
            if self.recovery:
                modes = [entry["graph_recovery"] for entry in entries]
                if any(mode is not modes[0] for mode in modes[: self.attn_size]) or any(
                    mode is not (self.mode == "full")
                    for mode in modes[self.attn_size :]
                ):
                    raise ValueError(
                        "Async CAM recovery graph modes differ within role"
                    )
                self.uses_graph = any(modes)
                # A rejected executor may have no precision to report. Check
                # the loaded plans only after the pre-group rejection above.
                if {plan.quantization for plan in plans} not in ({"W4A8"}, {"W8A8"}):
                    raise ValueError("CAM recovery requires homogeneous W4A8 or W8A8")
                if transport_signature.startswith("pull_v1:"):
                    if self.uses_graph:
                        raise ValueError("Async CAM graph recovery requires AsyncPush")
                    if self.attention_tp > 1 and not self.online_capable:
                        raise ValueError(
                            "MegaPull TP2 recovery requires FFN inbox capacity "
                            "for every Attention rank"
                        )
                features = [
                    entry.get("attention_features", [])
                    for entry in entries[: self.attn_size]
                ]
                if any(peer != features[0] for peer in features):
                    raise ValueError("Async CAM recovery Attention features differ")
            validate_transport = (
                self.recovery
                or self.mode == "full"
                or any(
                    entry["transport"].startswith(
                        ("pull_v1:", "afd_async_v2:", "native_a5_single_batch:")
                    )
                    for entry in entries
                )
            )
            if (
                validate_transport
                and len({entry["transport"] for entry in entries}) != 1
            ):
                raise ValueError("Async CAM graph transport signatures differ")
            if not set(self.draft_layers).issubset(ffn_plan.layer_ids):
                raise ValueError("FFN plan missing DSpark expert layers")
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
            self.warmup_layer_id = ffn_plan.layer_ids[0]
        except CandidatePlanRejectedError:
            raise
        except Exception as exc:
            self.fail(exc)
            raise

    def _resolve_order(self, entries: list[dict]) -> None:
        # Replacements have no old execution and follow the survivors' order.
        survivors = [e for e in entries if e.get("previous_epoch") is not None]
        policies = {e["pause"] for e in survivors}
        if not policies or policies == {None}:
            return
        epochs = {e["previous_epoch"] for e in survivors}
        if (
            not self.online_capable
            or len(policies) != 1
            or len(epochs) != 1
            or any(not e["recovery"] for e in entries)
            or 0 in epochs
            or len({e["transport"] for e in entries}) != 1
        ):
            raise ValueError("Inconsistent online CAM recovery plan")
        self.pause = policies.pop()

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
        self.check_deadline()
        self.check_failure()
        self._publish("service")

    def wait_service_ready(
        self,
        deadline: float | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self._wait(
            self._keys("service", range(self.attn_size, self.world_size)),
            deadline,
            timeout_seconds=timeout_seconds,
        )

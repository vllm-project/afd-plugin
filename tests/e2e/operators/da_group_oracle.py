# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Independent CPU oracle for complete DA microbatch admission on one F."""

from collections import Counter
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass


@dataclass(frozen=True)
class Member:
    source: int
    slot: int
    generation: int
    counts: tuple[int, ...]

    @property
    def identity(self):
        return self.source, self.slot, self.generation


@dataclass(frozen=True)
class Batch:
    dp: int
    microbatch: int
    layer: int
    input_contract: str
    members: tuple[Member, ...]


def select_ready_batches(
    pending: Iterable[Batch],
    ready: Set[tuple[int, int, int]],
    row_budget: int,
    alignment: int = 32,
    *,
    layered: bool = False,
) -> tuple[list[Batch], list[Batch], list[Batch], Counter[tuple[int, int]]]:
    if row_budget < 1 or alignment < 1:
        raise ValueError("The compute budget and alignment must be positive")
    histogram: Counter[tuple[int, int]] = Counter()
    seen: set[tuple[int, int, int]] = set()
    chosen = []
    rejected = []
    deferred = []
    contract = None
    for batch in pending:
        member_ids = {member.identity for member in batch.members}
        if (
            not member_ids
            or len(member_ids) != len(batch.members)
            or any(
                min(member.source, member.slot) < 0
                or not 1 <= member.generation < 1 << 64
                or any(count < 0 for count in member.counts)
                for member in batch.members
            )
        ):
            raise ValueError("Invalid DA member identity or expert counts")
        if len({len(member.counts) for member in batch.members}) != 1:
            raise ValueError("The DA batch members disagree on local expert count")
        if not member_ids.issubset(ready) or member_ids & seen:
            deferred.append(batch)
            continue
        incoming: Counter[tuple[int, int]] = Counter()
        for member in batch.members:
            for expert, count in enumerate(member.counts):
                incoming[batch.layer, expert] += count
        if physical_rows(incoming, alignment) > row_budget:
            rejected.append(batch)
            continue
        signature = (batch.input_contract, None if layered else batch.layer)
        combined = histogram + incoming
        if (contract is not None and contract != signature) or physical_rows(
            combined, alignment
        ) > row_budget:
            deferred.append(batch)
            continue
        subject = [(member.source, member.slot) for member in batch.members]
        if len(set(subject)) != len(subject) or any(
            (a, slot) in {(s, v) for s, v, _ in seen} for a, slot in subject
        ):
            raise ValueError("Two live generations occupy the same window")
        contract = signature
        histogram = combined
        chosen.append(batch)
        seen.update(member_ids)
    return chosen, deferred, rejected, histogram


def physical_rows(counts: Mapping[tuple[int, int], int], alignment: int) -> int:
    return sum(
        (rows + alignment - 1) // alignment * alignment for rows in counts.values()
    )


def self_check() -> None:
    gen = (1 << 32) + 1
    a0 = Member(0, 0, gen, (16, 0, 0))
    a1 = Member(1, 0, gen + 2, (0, 3, 16))
    b0 = Member(0, 1, gen + 4, (16, 0, 0))
    late = Member(2, 0, gen + 6, (0, 13, 0))
    crowded = Member(3, 0, gen + 8, (33, 0, 17))
    over = Member(3, 1, gen + 10, (120, 0, 17))
    first = Batch(0, 0, 4, "bf16", (a0,))
    second = Batch(1, 1, 4, "bf16", (a1,))
    third = Batch(0, 2, 4, "bf16", (b0,))
    pending = Batch(2, 2, 4, "bf16", (late,))
    large = Batch(3, 0, 4, "bf16", (crowded,))
    oversized = Batch(3, 1, 4, "bf16", (over,))
    different_layer = Batch(2, 5, 7, "bf16", (late,))
    ready = {member.identity for member in (a0, a1, b0, crowded, over)} | {
        (late.source, late.slot, 7)
    }
    choices, delayed, rejected, counts = select_ready_batches(
        [first, pending, second, third, large, oversized],
        ready,
        96,
    )
    assert choices == [first, second, third]
    assert delayed == [pending, large] and rejected == [oversized]
    assert physical_rows(counts, 32) == 96 and sum(counts.values()) == 51
    peer_choices, _, _, _ = select_ready_batches([first, pending], {late.identity}, 96)
    assert peer_choices == [pending]
    ready.add(late.identity)
    blocked, wait, _, _ = select_ready_batches([first, different_layer], ready, 96)
    assert blocked == [first] and wait == [different_layer]
    layered, _, _, counts = select_ready_batches(
        [first, different_layer], ready, 96, layered=True
    )
    assert (
        layered == [first, different_layer]
        and counts[4, 0] == 16
        and counts[7, 1] == 13
    )
    try:
        conflict = Member(0, 0, gen + 4, (1, 0, 0))
        bad = Batch(0, 3, 4, "bf16", (conflict,))
        select_ready_batches([first, bad], ready | {conflict.identity}, 96)
    except ValueError:
        pass
    else:
        raise AssertionError("Two generations occupied the same slot")
    print("DA whole-microbatch CPU oracle passed")


if __name__ == "__main__":
    self_check()

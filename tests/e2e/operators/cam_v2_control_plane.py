# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Single-NPU control-plane replay. No communication owner is registered.

Only the real timestamp Poll and reference Scheduler run. The test builds a
private byte image for each role. No DR, CS, peer access or stale WQE can
occur on deliberately inconsistent snapshots. Run with Python assertions.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from native_afd_dispatch_round import import_extension

MIB = 1024**2
WORD_BYTES = 8
WORKSPACE_BYTES = 10 * MIB
CONTROL_BYTES = 9216
SOURCES_MAX = 4
SOURCE_BYTES = CONTROL_BYTES // SOURCES_MAX
EXPERT_OFFSET = 128
READY_OFFSET = 2176
ACTIVE_OFFSET = 9 * MIB
DIRECTORY_OFFSET = ACTIVE_OFFSET + 256
HISTORY_OFFSET = ACTIVE_OFFSET + 384
LAYOUT_OFFSET = ACTIVE_OFFSET + 32768
HANDOFF_OFFSET = ACTIVE_OFFSET + 65536
SLOT_STRIDE = 12 * MIB
DA_LIMIT = 512
MAX_SLOTS = 3
MAX_MEMBERS = 8
MODEL_LAYERS = 43
LAYER = 17
TICKET = (1 << 40) + 19
LATE_TICKET = TICKET + (1 << 32)
NEXT_PIECE = 6
BAD_SNAPSHOT = -2
CAPACITY = -3
IDLE = 0
WORK = 1
LAYOUT_MAGIC = 0x43414D563257494E
INDEPENDENT = 0x43414D5041445032
HANDOFF_MAGIC = 0x43414D56324D5131
ROW_WORDS = 14
ROW_START = 144
OBS_START = 16
DEPARTURE_WORDS = 7
COUNT_WORD = 16  # u32
TIMESTAMP_WORDS = 128
ALIGNMENT = 32


def words(tensor, start, count):
    return tensor[start : start + count * WORD_BYTES].view(torch.int64)


def put(tensor, offset, *items):
    words(tensor, offset, len(items)).copy_(torch.tensor(items, dtype=torch.int64))


class Controls:
    def __init__(self, ranks, slots=MAX_SLOTS):
        self.ranks = ranks
        self.sources = ranks // 2
        self.slots = slots
        self.pa = torch.zeros(SLOT_STRIDE, dtype=torch.uint8, device="npu")
        self.da = torch.zeros(SLOT_STRIDE * slots, dtype=torch.uint8, device="npu")
        self.latest = torch.zeros(TIMESTAMP_WORDS, dtype=torch.int64, device="npu")
        put(
            self.da,
            LAYOUT_OFFSET,
            LAYOUT_MAGIC,
            (1 << self.sources) - 1,
            SLOT_STRIDE,
            SLOT_STRIDE,
            slots,
            DA_LIMIT,
        )
        put(self.da, DIRECTORY_OFFSET, SLOT_STRIDE, slots, 0, 0, 0, *([2] * slots))
        self.ops = torch.ops.afd_ascend

    def publish(
        self, da, source, generation=TICKET, layer=LAYER, counts=(1,), slot=0, tokens=1
    ):
        assert 0 <= source < self.sources and 0 <= slot < (self.slots if da else 1)
        assert len(counts) <= 512 // self.ranks
        offset = slot * SLOT_STRIDE + WORKSPACE_BYTES + source * SOURCE_BYTES
        data = (self.da if da else self.pa)[offset : offset + SOURCE_BYTES]
        data.zero_()
        data[:4].view(torch.int32).fill_(tokens)
        if counts:
            data[EXPERT_OFFSET : EXPERT_OFFSET + 4 * len(counts)].view(
                torch.int32
            ).copy_(torch.tensor(counts, dtype=torch.int32))
        put(data, READY_OFFSET, generation, layer, generation, 0, tokens, 128)

    def poll(self, pa, da):
        return self.ops.cam_afd_ffn_poll_timestamp_v2(
            self.pa[WORKSPACE_BYTES : WORKSPACE_BYTES + CONTROL_BYTES],
            self.pa[:WORKSPACE_BYTES],
            self.da[WORKSPACE_BYTES : WORKSPACE_BYTES + CONTROL_BYTES],
            self.da[:WORKSPACE_BYTES],
            self.latest,
            self.ranks,
            pa,
            da,
            MODEL_LAYERS,
        )

    def check(
        self,
        snapshot,
        pa,
        da,
        expected,
        capacity=4096,
        generation=0,
        mask=0,
        layer=LAYER,
        role_da=False,
        layers=MODEL_LAYERS,
    ):
        prev = [words(ws, HANDOFF_OFFSET, 24).clone() for ws in (self.pa, self.da)]
        rows, pick = self.ops.cam_afd_ffn_reference_scheduler_v2(
            self.pa[:WORKSPACE_BYTES],
            self.da[:WORKSPACE_BYTES],
            snapshot,
            self.ranks,
            pa,
            da,
            layers,
            capacity,
        )
        actual = pick.tolist()
        assert actual[2] == expected, (actual, expected)
        n = int(rows[-1].item())
        if expected == WORK:
            assert actual == [generation, mask, WORK, layer, int(role_da)], actual
            ws = self.da if role_da else self.pa
            h = words(ws, HANDOFF_OFFSET, 24).tolist()
            assert h[1:4] == [generation, mask, layer] and h[16:19] == [
                HANDOFF_MAGIC,
                layers,
                capacity,
            ], h
            assert h[0] in (1, 2)
        else:
            assert n == 0
        for index, ws in enumerate((self.pa, self.da)):
            if expected != WORK or index != int(role_da):
                assert torch.equal(prev[index], words(ws, HANDOFF_OFFSET, 24))
        return rows[: n * DEPARTURE_WORDS].view(n, DEPARTURE_WORDS).tolist()


def generation_and_replay(ranks):
    state = Controls(ranks)
    for _ in range(16):
        state.check(state.poll(3, 0), 3, 0, IDLE)
    state.publish(False, 0, counts=(1, 0, 1))
    first = state.poll(3, 0)
    assert first[OBS_START + 1].item() > 0
    state.check(first, 3, 0, IDLE)
    state.publish(False, 1, LATE_TICKET)
    state.check(state.poll(3, 0), 3, 0, IDLE)
    state.publish(False, 1, layer=LAYER + 1)
    state.check(state.poll(3, 0), 3, 0, IDLE)
    state.publish(False, 1)
    live = state.poll(3, 0)
    assert live[OBS_START + 1].item() == first[OBS_START + 1].item()
    departures = state.check(live, 3, 0, WORK, generation=TICKET, mask=3)
    assert [(r[0], r[1] & 0xFFFF, r[2], r[6] & 0xFFFF) for r in departures] == [
        (TICKET, 0, 0, 1),
        (TICKET, 2, 0, 1),
        (TICKET, 0, 1, 2),
    ]
    assert state.check(live, 3, 0, WORK, generation=TICKET, mask=3) == departures
    for index, value in (
        (0, LATE_TICKET),
        (2, LAYER + 1),
        (3, 0),
        (5, 1),
        (11, 0),
        (11, MAX_MEMBERS * 3),
        (12, 2),
    ):
        bad = live.clone()
        bad[ROW_START + index] = value
        state.check(bad, 3, 0, BAD_SNAPSHOT)
    for index, value in ((0, 0), (1, 0), (2, 0), (3, 1), (9, 4), (COUNT_WORD, 1025)):
        bad = live.clone()
        bad.view(torch.int32)[index] = value
        state.check(bad, 3, 0, BAD_SNAPSHOT)
    put(state.pa, DIRECTORY_OFFSET + 16, TICKET)
    state.check(state.poll(3, 0), 3, 0, IDLE)
    state.publish(False, 0, LATE_TICKET)
    state.publish(False, 1, LATE_TICKET)
    second = state.poll(3, 0)
    assert second[OBS_START + 1].item() != live[OBS_START + 1].item()
    state.check(second, 3, 0, WORK, generation=LATE_TICKET, mask=3)
    put(state.pa, ACTIVE_OFFSET, LATE_TICKET, 3, NEXT_PIECE)
    put(state.pa, ACTIVE_OFFSET + 14 * 8, LAYER)
    assert not state.check(state.poll(3, 0), 3, 0, WORK, generation=LATE_TICKET, mask=3)
    assert words(state.pa, HANDOFF_OFFSET, 1).item() == 2


def membership(ranks):
    state = Controls(ranks)
    state.publish(False, 1)
    state.check(state.poll(3, 0), 3, 0, IDLE)
    put(state.pa, LAYOUT_OFFSET + 128, INDEPENDENT)
    state.check(state.poll(3, 0), 3, 0, WORK, generation=TICKET, mask=2)
    state.publish(True, 0, LATE_TICKET, slot=2)
    pending = 1 << (2 * state.sources)
    snap = state.poll(3, pending)
    state.check(snap, 3, pending, WORK, generation=LATE_TICKET, mask=1, role_da=True)
    assert words(state.da, HANDOFF_OFFSET, 13)[12].item() == 2
    put(state.da, HISTORY_OFFSET + 2 * SOURCES_MAX * 8, LATE_TICKET)
    state.check(state.poll(3, pending), 3, pending, WORK, generation=TICKET, mask=2)
    state.publish(True, 1, counts=(), tokens=0)
    assert not state.check(
        state.poll(0, 2), 0, 2, WORK, generation=TICKET, mask=2, role_da=True
    )
    for fields in (
        dict(tokens=513),
        dict(layer=MODEL_LAYERS),
        dict(counts=(2,)),
        dict(counts=(1,) * 7),
    ):
        state.publish(True, 1, **fields)
        state.check(state.poll(0, 2), 0, 2, BAD_SNAPSHOT)


def exact_capacity(ranks):
    state = Controls(ranks, 2)
    state.publish(True, 0, TICKET, counts=(1,), tokens=1)
    state.publish(True, 0, LATE_TICKET, counts=(32,), tokens=32, slot=1)
    lane = 1 << state.sources
    both = lane | 1
    snap = state.poll(0, both)
    state.check(snap, 0, both, CAPACITY, ALIGNMENT - 1)
    state.check(snap, 0, both, WORK, ALIGNMENT, LATE_TICKET, lane, role_da=True)
    out = state.check(
        snap, 0, both, WORK, 2 * ALIGNMENT, LATE_TICKET, both, role_da=True
    )
    assert [r[0] for r in out] == [TICKET, LATE_TICKET]
    h = words(state.da, HANDOFF_OFFSET, 13).tolist()
    assert h[4] == TICKET and h[4 + state.sources] == LATE_TICKET
    state.publish(True, 0, LATE_TICKET, layer=LAYER + 1, slot=1)
    state.check(
        state.poll(0, both),
        0,
        both,
        WORK,
        generation=LATE_TICKET,
        mask=lane,
        layer=LAYER + 1,
        role_da=True,
    )
    put(state.da, HISTORY_OFFSET + SOURCES_MAX * 8, LATE_TICKET)
    state.check(
        state.poll(0, both), 0, both, WORK, generation=TICKET, mask=1, role_da=True
    )


def conflicting_snapshot(ranks):
    state = Controls(ranks, 2)
    for source in (0, 1):
        state.publish(False, source)
        state.publish(True, source)
    pa = state.poll(3, 0)
    da = state.poll(0, 3)
    state.check(pa, 1, 0, BAD_SNAPSHOT)
    state.check(da, 0, 1, BAD_SNAPSHOT)
    state.check(pa, 3, 0, BAD_SNAPSHOT, layers=LAYER)
    state.check(da, 0, 3, BAD_SNAPSHOT, layers=LAYER)
    da[ROW_START + 3] = (1 << 32) + 1
    state.check(da, 0, 3, BAD_SNAPSHOT)
    put(state.pa, ACTIVE_OFFSET, LATE_TICKET, 3, NEXT_PIECE)
    put(state.pa, ACTIVE_OFFSET + 14 * WORD_BYTES, LAYER)
    suspended = state.poll(3, 0)
    put(state.pa, ACTIVE_OFFSET, TICKET)
    state.check(suspended, 3, 0, BAD_SNAPSHOT)
    # Retry a valid current snapshot after each rejected publication.
    state.check(state.poll(3, 0), 3, 0, WORK, generation=TICKET, mask=3)


def dense(ranks):
    state = Controls(ranks)
    experts = 512 // ranks
    sources = (1 << state.sources) - 1
    windows = (1 << (3 * state.sources)) - 1
    for source in range(state.sources):
        state.publish(False, source, counts=(1,) * experts, tokens=experts)
        for slot in range(MAX_SLOTS):
            state.publish(
                True, source, counts=(1,) * experts, tokens=experts, slot=slot
            )
    image = state.poll(sources, windows)
    assert image.view(torch.int32)[COUNT_WORD].item() == 1024
    assert (
        len(
            state.check(
                image,
                sources,
                windows,
                WORK,
                experts * ALIGNMENT,
                TICKET,
                sources,
                role_da=True,
            )
        )
        == 256
    )
    for slot in (1, 2, 0):
        assert words(state.da, HANDOFF_OFFSET, 13)[12].item() == slot
        for source in range(state.sources):
            put(state.da, HISTORY_OFFSET + (slot * SOURCES_MAX + source) * 8, TICKET)
        put(state.da, ACTIVE_OFFSET + 16384 + MAX_MEMBERS * 8, slot)
        if slot:
            state.check(
                state.poll(sources, windows),
                sources,
                windows,
                WORK,
                experts * ALIGNMENT,
                TICKET,
                sources,
                role_da=True,
            )
    state.check(
        state.poll(sources, windows),
        sources,
        windows,
        WORK,
        generation=TICKET,
        mask=sources,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    config = parser.parse_args()
    torch.npu.set_device(0)
    import_extension(str(config.extension))
    for group in (
        generation_and_replay,
        membership,
        exact_capacity,
        conflicting_snapshot,
        dense,
    ):
        for size in (4, 8):
            group(size)
            torch.npu.synchronize()
            print(
                json.dumps(
                    dict(
                        event="control_plane_checked",
                        group=group.__name__,
                        logical_ranks=size,
                    )
                ),
                flush=True,
            )

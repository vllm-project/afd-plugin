#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Pre-flight Host RAM checker before loading 40L real DeepSeek V4.1 weights on 128.
# Usage: check_40l_host_ram.sh [CHECKPOINT_DIR] [ENGRAM_GB=95] [HEADROOM_GB=64]

set -u

CHECKPOINT_DIR="${1:-}"
ENGRAM_GB="${2:-95}"
HEADROOM_GB="${3:-64}"

FAIL=0

hr() { printf '%.0s-' {1..72}; echo; }

echo "=== 40L Host RAM Pre-flight Check ==="
hr

echo "--- free -g ---"
free -g || { echo "ERROR: free failed"; FAIL=1; }
echo

echo "--- /proc/meminfo (key fields) ---"
MemAvailable_kB=0
Shmem_kB=0
Slab_kB=0
Unevictable_kB=0
if [[ -r /proc/meminfo ]]; then
    grep -E '^(MemTotal|MemAvailable|Shmem|Slab|Unevictable):' /proc/meminfo
    MemAvailable_kB=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    Shmem_kB=$(awk '/^Shmem:/{print $2}' /proc/meminfo)
    Slab_kB=$(awk '/^Slab:/{print $2}' /proc/meminfo)
    Unevictable_kB=$(awk '/^Unevictable:/{print $2}' /proc/meminfo)
else
    echo "ERROR: cannot read /proc/meminfo"; FAIL=1
fi
MemAvailable_GB=$(( MemAvailable_kB / 1024 / 1024 ))
Shmem_GB=$(( Shmem_kB / 1024 / 1024 ))
Slab_GB=$(( Slab_kB / 1024 / 1024 ))
Unevictable_GB=$(( Unevictable_kB / 1024 / 1024 ))
echo "MemAvailable=${MemAvailable_GB} GiB  Shmem=${Shmem_GB} GiB  Slab=${Slab_GB} GiB  Unevictable=${Unevictable_GB} GiB"
echo

echo "--- ulimit -l (memlock) ---"
MEMLIMIT="$(ulimit -l)"
echo "memlock = ${MEMLIMIT} KiB"
if [[ "$MEMLIMIT" != "unlimited" ]]; then
    if (( MEMLIMIT < 67108864 )); then   # < 64 GiB
        echo "WARNING: memlock limit (${MEMLIMIT} KiB) may be too low for pinning large weights"
    fi
fi
echo

Checkpoint_GB=0
if [[ -n "$CHECKPOINT_DIR" ]]; then
    echo "--- checkpoint dir size: ${CHECKPOINT_DIR} ---"
    if [[ -d "$CHECKPOINT_DIR" ]]; then
        du -sh "$CHECKPOINT_DIR" || FAIL=1
        Checkpoint_GB=$(du -sBG "$CHECKPOINT_DIR" | awk '{print $1}' | tr -d 'G')
        echo "Checkpoint size = ${Checkpoint_GB} GiB"
    else
        echo "ERROR: checkpoint dir not found: ${CHECKPOINT_DIR}"; FAIL=1
    fi
else
    echo "--- no checkpoint dir given; estimating 40L checkpoint at 80 GiB ---"
    Checkpoint_GB=80
fi
echo

ESTIMATED_PINNED_GB=$(( Checkpoint_GB + ENGRAM_GB + HEADROOM_GB ))
echo "--- estimated pinned RAM ---"
echo "checkpoint(${Checkpoint_GB}) + Engram offload(${ENGRAM_GB}) + headroom(${HEADROOM_GB}) = ${ESTIMATED_PINNED_GB} GiB"
echo

hr
if (( MemAvailable_GB >= ESTIMATED_PINNED_GB )); then
    echo "PASS: MemAvailable (${MemAvailable_GB} GiB) >= estimated pinned RAM (${ESTIMATED_PINNED_GB} GiB)"
else
    echo "FAIL: MemAvailable (${MemAvailable_GB} GiB) < estimated pinned RAM (${ESTIMATED_PINNED_GB} GiB) (short by $(( ESTIMATED_PINNED_GB - MemAvailable_GB )) GiB)"
    FAIL=1
fi
hr

if (( FAIL != 0 )); then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: PASS"
exit 0

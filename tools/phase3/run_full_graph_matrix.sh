#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Phase-3 full-graph hardware validation matrix runner (placeholder doc)."""
# Phase-3 full-graph hardware validation matrix runner.
#
# Defines the exact 7-stage hardware validation order, records reproducible
# metadata (git HEAD, .so SHA-256, exact CLI flags, expected mode) into a JSON
# file, and refuses to run when the NPU is busy with foreign jobs.
#
# Safety defaults:
#   - NO LD_PRELOAD (explicitly unset if inherited).
#   - Explicit ASCEND_RT_VISIBLE_DEVICES (default "0,1,2,3").
#   - npu-smi info is checked before any launch.
#   - Never kills foreign jobs; aborts instead.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/tools/phase3/results}"
META_JSON="${META_JSON:-${RESULTS_DIR}/matrix_metadata.json}"
SO_GLOB="${SO_GLOB:-afd_plugin/**/*.so}"
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export ASCEND_RT_VISIBLE_DEVICES

# Safe defaults: never inherit an LD_PRELOAD into real-card runs.
unset LD_PRELOAD || true

DRY_RUN=0
STAGE_FILTER=""
while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --stage) STAGE_FILTER="$2"; shift 2 ;;
        --devices) ASCEND_RT_VISIBLE_DEVICES="$2"; export ASCEND_RT_VISIBLE_DEVICES; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

log() { echo "[matrix] $*" >&2; }

# ---------------------------------------------------------------------------
# Stage definitions: id | name | expected mode | native vLLM CLI flags (string)
# ---------------------------------------------------------------------------
# 1. CAM V2 op-level regression & negative tests
STAGE1_FLAGS="python -m pytest tools/phase3/cam_v2_ops -k 'overflow or stale-gen or partial-f'"
# 2. Whole Batch: Eager vs FULL_DECODE_ONLY / FULL
STAGE2_FLAGS="vllm serve <model> --enforce-eager | vllm serve <model> --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' | vllm serve <model> --compilation-config '{"cudagraph_mode":"FULL"}'"
# 3. Serial microbatch
STAGE3_FLAGS="vllm serve <model> --enforce-eager --ubatch-size 2 --no-enable-dbo | vllm serve <model> --ubatch-size 2 --no-enable-dbo --compilation-config '{"cudagraph_mode":"FULL"}'"
# 4. DBO 1-window
STAGE4_FLAGS="vllm serve <model> --enforce-eager --enable-dbo --additional-config '{"dbo_window_count":1}' | vllm serve <model> --enable-dbo --additional-config '{"dbo_window_count":1}' --compilation-config '{"cudagraph_mode":"FULL"}'"
# 5. DBO 2-window
STAGE5_FLAGS="vllm serve <model> --enforce-eager --enable-dbo --additional-config '{"dbo_window_count":2}' | vllm serve <model> --enable-dbo --additional-config '{"dbo_window_count":2}' --compilation-config '{"cudagraph_mode":"FULL"}'"
# 6. Shared Engram + FULL
STAGE6_FLAGS="vllm serve <model> --enforce-eager --additional-config '{"shared_engram":true}' | vllm serve <model> --additional-config '{"shared_engram":true}' --compilation-config '{"cudagraph_mode":"FULL"}'"
# 7. Multi-A/F + mixed PA/DA (2PA+2DA+4F, 40L)
STAGE7_FLAGS="torchrun --nproc_per_node=8 tools/phase3/real_af.py --layers 40 --windows 2 --steps 4 --tokens 128"

STAGES=(
    "1|cam_v2_op_regression|op-level-eager|${STAGE1_FLAGS}"
    "2|whole_batch|FULL_DECODE_ONLY+FULL|${STAGE2_FLAGS}"
    "3|serial_microbatch_ub2|FULL|${STAGE3_FLAGS}"
    "4|dbo_1window|FULL|${STAGE4_FLAGS}"
    "5|dbo_2window|FULL|${STAGE5_FLAGS}"
    "6|shared_engram|FULL|${STAGE6_FLAGS}"
    "7|multi_af_mixed_pa_da_40L|REAL_NPU_PERSISTENT|${STAGE7_FLAGS}"
)

# ---------------------------------------------------------------------------
# Metadata collection
# ---------------------------------------------------------------------------
collect_so_sha256() {
    python3 - "$REPO_ROOT" <<'PY'
import hashlib, json, sys, pathlib
root = pathlib.Path(sys.argv[1])
out = {}
for so in sorted(root.glob("afd_plugin/**/*.so")):
    h = hashlib.sha256(so.read_bytes()).hexdigest()
    out[str(so.relative_to(root))] = h
print(json.dumps(out, indent=2, sort_keys=True))
PY
}

GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
SO_SHA_JSON="$(collect_so_sha256)"

write_metadata() {
    mkdir -p "$(dirname "$META_JSON")"
    python3 - "$META_JSON" "$GIT_HEAD" "$SO_SHA_JSON" "$ASCEND_RT_VISIBLE_DEVICES" "${STAGES[@]}" <<'PY'
import json, sys, time
meta_path, git_head, so_sha, devices, *stages = sys.argv[1:]
stage_list = []
for s in stages:
    sid, name, mode, flags = s.split("|", 3)
    stage_list.append({
        "stage": int(sid), "case": name, "expected_mode": mode,
        "cli_flags": flags.split(" | "), "status": "NOT_RUN",
    })
doc = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "git_head": git_head,
    "so_sha256": json.loads(so_sha),
    "ascend_rt_visible_devices": devices,
    "ld_preload": None,
    "stages": stage_list,
}
with open(meta_path, "w") as f:
    json.dump(doc, f, indent=2, sort_keys=True)
print(f"metadata written to {meta_path}")
PY
}

# ---------------------------------------------------------------------------
# Hardware gate: verify npu-smi works and no foreign processes occupy cards.
# ---------------------------------------------------------------------------
check_hardware() {
    if ! command -v npu-smi >/dev/null 2>&1; then
        log "ERROR: npu-smi not found; cannot verify NPU state. Aborting."
        exit 3
    fi
    npu-smi info
    # Refuse to run if any process is already using the NPUs; we never kill
    # foreign jobs.
    local busy
    busy="$(npu-smi info | grep -E '^\|\s+[0-9]+' | awk 'NR>0 {print}' | grep -cE 'python|vllm|torchrun' || true)"
    if ((busy > 0)); then
        log "ERROR: ${busy} foreign process(es) detected on NPU. Refusing to kill; aborting."
        exit 4
    fi
}

update_stage_status() {
    local stage_id="$1" status="$2"
    python3 - "$META_JSON" "$stage_id" "$status" <<'PY'
import json, sys
path, sid, status = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with open(path) as f:
    doc = json.load(f)
for s in doc["stages"]:
    if s["stage"] == sid:
        s["status"] = status
with open(path, "w") as f:
    json.dump(doc, f, indent=2, sort_keys=True)
PY
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
write_metadata

if ((DRY_RUN)); then
    log "DRY RUN — hardware check skipped; stages that would run:"
    for entry in "${STAGES[@]}"; do
        IFS='|' read -r sid name mode flags <<<"$entry"
        [[ -n "$STAGE_FILTER" && "$sid" != "$STAGE_FILTER" ]] && continue
        echo "  [stage ${sid}] ${name} (expected mode: ${mode})"
        echo "    flags: ${flags// | /$'\n          '} "
    done
    exit 0
fi

check_hardware
mkdir -p "$RESULTS_DIR"

overall=0
for entry in "${STAGES[@]}"; do
    IFS='|' read -r sid name mode flags <<<"$entry"
    [[ -n "$STAGE_FILTER" && "$sid" != "$STAGE_FILTER" ]] && continue
    log "=== Stage ${sid}: ${name} (expected mode: ${mode}) ==="
    update_stage_status "$sid" "RUNNING"
    run_ok=1
    while IFS= read -r cmd; do
        [[ -z "$cmd" ]] && continue
        log "  exec: $cmd"
        if ! (cd "$REPO_ROOT" && eval "AS CEND_X=1 $cmd") 2>&1 | tee "${RESULTS_DIR}/stage${sid}.log"; then
            run_ok=0
            break
        fi
    done <<< "${flags// | /$'\n'}"
    if ((run_ok)); then
        update_stage_status "$sid" "PASS"
        log "  stage ${sid} PASS"
    else
        update_stage_status "$sid" "FAIL"
        log "  stage ${sid} FAIL"
        overall=1
    fi
done

exit "$overall"

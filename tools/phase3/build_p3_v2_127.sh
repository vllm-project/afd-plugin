#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Phase 3 CAM V2 graph-replay: isolated dual build of libafd_async_opapi_v2.so.
#
#   legacy_116d6a80 : `git archive` export of commit 116d6a80 (frozen baseline)
#   candidate       : (cd "$REPO_ROOT" && tar --exclude='.git' --exclude='__pycache__' -cf - .) | (cd "$CANDIDATE_SRC" && tar -xf -)
#
# Both copies are built under /tmp/p3_cam_v2_127_<uid>/ with
#   AFD_CAM_V2_ONLY=1 bash csrc/npu/build_aclnn.sh <frozen_src_root> ascend950
# (build_aclnn.sh's first argument is the repo ROOT in which it installs
#  afd_plugin/_cann_ops_custom_v2; the shared worktree / site-packages are never
#  touched because the root is the isolated temp copy).
#
# Each libafd_async_opapi_v2.so is packaged into its own artifact dir with a
# manifest.json (commit, diff hash, toolchain versions, sha256, Build ID,
# exported-symbol check).
#
# Env overrides passed through from the caller:
#   AFD_CAM_V2_DEEPEP_SOURCE, SOC_VERSION, CMAKE_BUILD_TYPE, ASCEND_HOME_PATH,
#   ASCEND_CANN_PACKAGE_PATH, ASCEND_TOOLKIT_HOME, PATH (for cross compiler).
#
# Usage:
#   bash tools/phase3/build_p3_v2_127.sh --dry-run        # validate plan only
#   bash tools/phase3/build_p3_v2_127.sh --check-only     # alias of --dry-run
#   AFD_CAM_V2_DEEPEP_SOURCE=/path/to/native_ep \
#     bash tools/phase3/build_p3_v2_127.sh [--skip-legacy|--skip-candidate]
set -euo pipefail

LEGACY_COMMIT="${P3_V2_LEGACY_COMMIT:-116d6a80}"
SOC_VERSION="${SOC_VERSION:-ascend950}"
WORKTREE_ROOT="${P3_V2_WORKTREE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BASE_DIR="${P3_V2_BUILD_ROOT:-/tmp/p3_cam_v2_127_$(id -u)}"
LEGACY_SRC="${BASE_DIR}/legacy_${LEGACY_COMMIT}"
CANDIDATE_SRC="${BASE_DIR}/candidate"
ARTIFACT_ROOT="${P3_V2_ARTIFACT_ROOT:-${BASE_DIR}/artifacts}"
LIB_NAME="libafd_async_opapi_v2.so"

# Frozen V2 lowering sources: must be byte-identical between legacy and candidate.
FROZEN_OLD_V2_PATHS=(
  csrc/npu/ascend_kernels/afd_async_dispatch_send_arch35_v2
  csrc/npu/ascend_kernels/afd_async_combine_recv_arch35_v2
  csrc/npu/ascend_kernels/utils/op_kernel/afd_native_pa_device_round.hpp
  csrc/npu/ascend_kernels/utils/op_kernel/afd_native_return_protocol.hpp
  csrc/npu/ascend_kernels/utils/op_kernel/afd_native_pa_credit.hpp
)

OLD_V2_SYMBOLS=(
  aclnnAfdAsyncDispatchSendV2GetWorkspaceSize
  aclnnAfdAsyncDispatchSendV2
  aclnnAfdAsyncCombineRecvV2GetWorkspaceSize
  aclnnAfdAsyncCombineRecvV2
)
NEW_GRAPH_SYMBOLS=(
  aclnnAfdCamV2DispatchSendGraphGetWorkspaceSize
  aclnnAfdCamV2DispatchSendGraph
  aclnnAfdCamV2CombineRecvGraphGetWorkspaceSize
  aclnnAfdCamV2CombineRecvGraph
  afdCamV2GraphReplayAbiId
)
NEW_GRAPH_ABI_ID="0x43414d5632475231"  # "CAMV2GR1"

DRY_RUN=0
DO_LEGACY=1
DO_CANDIDATE=1
for arg in "$@"; do
  case "$arg" in
    --dry-run|--check-only) DRY_RUN=1 ;;
    --skip-legacy) DO_LEGACY=0 ;;
    --skip-candidate) DO_CANDIDATE=0 ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { echo "[build_p3_v2_127] $*"; }
die() { echo "[build_p3_v2_127] ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------- worktree ----
cd "${WORKTREE_ROOT}"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "${WORKTREE_ROOT} is not a git worktree"
git cat-file -e "${LEGACY_COMMIT}^{commit}" 2>/dev/null || die "commit ${LEGACY_COMMIT} not found in ${WORKTREE_ROOT}"
[[ "${WORKTREE_ROOT}" == /tmp/* ]] && die "refusing to run from a /tmp worktree copy"
HEAD_COMMIT="$(git rev-parse HEAD)"
CANDIDATE_COMMIT="$(git rev-parse "${LEGACY_COMMIT}")"

# Source diff hash: tracked modifications + untracked file list (content-addressed).
diff_hash() {
  {
    git --no-pager diff --no-color HEAD -- . ':(exclude)tools/phase3'
    git ls-files --others --exclude-standard -- . ':(exclude)tools/phase3' \
      | sort | while read -r f; do printf '%s  ' "$f"; sha256sum < "$f" | cut -d' ' -f1; done
  } | sha256sum | cut -d' ' -f1
}
CANDIDATE_DIFF_HASH="$(diff_hash)"
LEGACY_DIFF_HASH="$(git show "${LEGACY_COMMIT}:csrc" >/dev/null 2>&1 && echo "tree:$(git rev-parse "${LEGACY_COMMIT}:csrc")")"

log "legacy   : ${LEGACY_COMMIT}  -> ${LEGACY_SRC}"
log "candidate : HEAD ${HEAD_COMMIT} + worktree diff ${CANDIDATE_DIFF_HASH:0:12} -> ${CANDIDATE_SRC}"
log "soc=${SOC_VERSION} artifacts=${ARTIFACT_ROOT} dry_run=${DRY_RUN}"

# Fail fast: caller must supply the pinned Native EP source for a real build.
if [[ "${DRY_RUN}" == 0 ]]; then
  for v in AFD_CAM_V2_DEEPEP_SOURCE; do
    [[ -n "${!v:-}" ]] || die "set ${v} (pinned Native EP clone) before building"
    [[ -d "${!v}" ]] || die "${v}=${!v} is not a directory"
  done
  command -v readelf >/dev/null || die "readelf not found"
  command -v nm >/dev/null || die "nm not found"
fi

# ----------------------------------------------------------------- export ----
export_sources() {
  mkdir -p "${BASE_DIR}"
  if [[ "${DO_LEGACY}" == 1 ]]; then
    log "exporting ${LEGACY_COMMIT} -> ${LEGACY_SRC}"
    rm -rf "${LEGACY_SRC}"
    mkdir -p "${LEGACY_SRC}"
    git archive --format=tar "${LEGACY_COMMIT}" | tar -x -C "${LEGACY_SRC}"
  fi
  if [[ "${DO_CANDIDATE}" == 1 ]]; then
    log "snapshot worktree -> ${CANDIDATE_SRC}"
    rm -rf "${CANDIDATE_SRC}"
    mkdir -p "${CANDIDATE_SRC}"
    # Rsync the working tree (incl. untracked) but never build artefacts/.git.
    (cd "${WORKTREE_ROOT}" && tar \
      --exclude='./.git' \
      --exclude='./csrc/npu/build' \
      --exclude='./csrc/npu/output' \
      --exclude='./afd_plugin/_cann_ops_custom*' \
      --exclude='__pycache__' \
      --exclude='*.pyc' \
      -cf - .) | tar -xf - -C "${CANDIDATE_SRC}"
    [[ -f "${CANDIDATE_SRC}/csrc/npu/build_aclnn.sh" ]] || die "candidate export incomplete"
  fi
}

# -------------------------------------------------- frozen-source compare ----
verify_frozen_sources() {
  [[ "${DO_LEGACY}" == 1 && "${DO_CANDIDATE}" == 1 ]] || return 0
  log "verifying old V2 lowering sources are byte-identical"
  local bad=()
  for p in "${FROZEN_OLD_V2_PATHS[@]}"; do
    if [[ ! -e "${LEGACY_SRC}/${p}" ]]; then
      log "  note: ${p} absent in legacy; skipping"
      continue
    fi
    if ! diff -r -q "${LEGACY_SRC}/${p}" "${CANDIDATE_SRC}/${p}" >/dev/null; then
      bad+=("${p}")
    fi
  done
  (( ${#bad[@]} == 0 )) || die "frozen old V2 sources differ: ${bad[*]}"
  log "  frozen sources OK (${#FROZEN_OLD_V2_PATHS[@]} paths)"
}

# ------------------------------------------------------------------ build ----
build_one() {
  local src_root="$1" label="$2"
  [[ -f "${src_root}/csrc/npu/build_aclnn.sh" ]] || die "${label}: build_aclnn.sh missing in ${src_root}"
  log "[${label}] building in ${src_root} (AFD_CAM_V2_ONLY=1 soc=${SOC_VERSION})"
  (
    cd "${src_root}"
    AFD_CAM_V2_ONLY=1 bash csrc/npu/build_aclnn.sh "${src_root}" "${SOC_VERSION}" >&2
  )
  local so="${src_root}/afd_plugin/_cann_ops_custom_v2/vendors/afd-plugin-v2/op_api/lib/${LIB_NAME}"
  [[ -f "${so}" ]] || die "${label}: ${LIB_NAME} not found at ${so}"
  echo "${so}"
}

# --------------------------------------------------------------- package ----
symbol_report() {
  local so="$1"; shift
  local -a required=("$@")
  local exports
  exports="$(nm -D --defined-only "${so}" | awk '{print $3}' | sort -u)"
  local -a missing=() found=()
  local s
  for s in "${required[@]}"; do
    if grep -qx "${s}" <<< "${exports}"; then found+=("${s}"); else missing+=("${s}"); fi
  done
  SYM_FOUND="${found[*]:-}"
  SYM_MISSING="${missing[*]:-}"
  (( ${#missing[@]} == 0 ))
}

package_artifact() {
  local so="$1" art_dir="$2" variant="$3" commit="$4" diff_hash="$5"
  rm -rf "${art_dir}"; mkdir -p "${art_dir}"
  cp -L "${so}" "${art_dir}/${LIB_NAME}"
  local sha build_id
  sha="$(sha256sum "${art_dir}/${LIB_NAME}" | cut -d' ' -f1)"
  build_id="$(readelf -n "${art_dir}/${LIB_NAME}" | awk '/Build ID/ {print $3; exit}')"
  [[ -n "${build_id}" ]] || build_id=""
  local exports_json
  exports_json="$(nm -D --defined-only "${art_dir}/${LIB_NAME}" | awk '{print $3}' \
                  | grep -E '^(aclnnAfd|afdCamV2)' | sort -u | sed 's/.*/"&"/' | paste -sd, -)"
  local torch_v cann_v compiler_v
  torch_v="$(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null || echo unknown)"
  cann_v="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-unknown}}"
  compiler_v="$( (command -v bisheng && bisheng --version | head -1) 2>/dev/null \
                 || (command -v clang && clang --version | head -1) 2>/dev/null || echo unknown)"
  cat > "${art_dir}/manifest.json" <<EOF
{
  "variant": "${variant}",
  "lib": "${LIB_NAME}",
  "source_commit": "${commit}",
  "source_diff_sha256": "${diff_hash}",
  "soc_version": "${SOC_VERSION}",
  "build_mode": "AFD_CAM_V2_ONLY=1 csrc/npu/build_aclnn.sh",
  "sha256": "${sha}",
  "readelf_build_id": "${build_id}",
  "cann_path": "${cann_v}",
  "torch_version": "${torch_v}",
  "compiler_version": "${compiler_v}",
  "abi_id_expected": "${NEW_GRAPH_ABI_ID}",
  "exported_afd_symbols": [${exports_json}],
  "symbol_check": {
    "required_found": "${SYM_FOUND}",
    "required_missing": "${SYM_MISSING}"
  },
  "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "built_by_host": "$(hostname)"
}
EOF
  log "artifact: ${art_dir} sha256=${sha:0:16} build_id=${build_id:-n/a}"
}

# ------------------------------------------------------------------ main ----
if [[ "${DRY_RUN}" == 1 ]]; then
  log "DRY RUN: validating plan without exporting/building"
  log "  legacy_src=${LEGACY_SRC}"
  log "  candidate_src=${CANDIDATE_SRC}"
  log "  artifact_root=${ARTIFACT_ROOT}"
  log "  frozen paths: ${FROZEN_OLD_V2_PATHS[*]}"
  log "  old V2 symbols (both variants): ${OLD_V2_SYMBOLS[*]}"
  log "  new graph symbols (candidate only): ${NEW_GRAPH_SYMBOLS[*]}"
  log "  candidate_diff_sha256=${CANDIDATE_DIFF_HASH}"
  # Lightweight in-place symbol sanity on existing sources (no build).
  grep -rq "aclnnAfdAsyncDispatchSendV2GetWorkspaceSize" \
    "${WORKTREE_ROOT}/csrc/npu/ascend_kernels/afd_async_dispatch_send_arch35_v2/op_api" \
    || die "old V2 DS symbol missing from worktree source"
  log "DRY RUN OK (no build performed; no NPU access)"
  exit 0
fi

export_sources
verify_frozen_sources

status=0
declare -A RESULT_SO=()
if [[ "${DO_LEGACY}" == 1 ]]; then
  LEGACY_SO="$(build_one "${LEGACY_SRC}" legacy)"
  if symbol_report "${LEGACY_SO}" "${OLD_V2_SYMBOLS[@]}"; then
    log "[legacy] old V2 symbols OK"
  else
    log "[legacy] FAIL missing symbols: ${SYM_MISSING}"; status=1
  fi
  package_artifact "${LEGACY_SO}" "${ARTIFACT_ROOT}/legacy_${LEGACY_COMMIT}" \
    legacy "${CANDIDATE_COMMIT}" "${LEGACY_DIFF_HASH}"
  RESULT_SO[legacy]="${LEGACY_SO}"
fi

if [[ "${DO_CANDIDATE}" == 1 ]]; then
  CAND_SO="$(build_one "${CANDIDATE_SRC}" candidate)"
  if symbol_report "${CAND_SO}" "${OLD_V2_SYMBOLS[@]}" "${NEW_GRAPH_SYMBOLS[@]}"; then
    log "[candidate] old V2 + graph + ABI symbols OK"
  else
    log "[candidate] FAIL missing symbols: ${SYM_MISSING}"; status=1
  fi
  package_artifact "${CAND_SO}" "${ARTIFACT_ROOT}/candidate" \
    candidate "${HEAD_COMMIT}" "${CANDIDATE_DIFF_HASH}"
  RESULT_SO[candidate]="${CAND_SO}"
fi

if (( status != 0 )); then
  die "symbol verification failed (see above)"
fi
log "OK artifacts:"
[[ "${DO_LEGACY}" == 1 ]] && log "  legacy   : ${ARTIFACT_ROOT}/legacy_${LEGACY_COMMIT}/manifest.json"
[[ "${DO_CANDIDATE}" == 1 ]] && log "  candidate : ${ARTIFACT_ROOT}/candidate/manifest.json"

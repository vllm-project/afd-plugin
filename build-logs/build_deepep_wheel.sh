#!/bin/bash
# Build the pinned DeepEP-Ascend owner (25b5153e + deep_jit 65f51395) for this x86_64 container.
# The upstream setup.py hardcodes {ASCEND_HOME_PATH}/aarch64-linux/{include,asc,asc/include};
# this container's CANN 9.3 only ships x86_64-linux. We build with a symlink shim instead of
# patching the pinned sources, so the source tree stays byte-identical to the pin.
set -euo pipefail
W=/mnt/share/d00893600/afd-megaffn/vllm-034/work/afd-async-950-validation
export PATH=/opt/openEuler/gcc-toolset-14/root/usr/bin:/usr/local/python3.12.13/bin:$PATH
# GCC 14 toolset provides C++20 <format>; bringup doc requires it on openEuler.
source /usr/local/Ascend/cann-9.3.0/set_env.sh
export ASCEND_HOME_PATH=/mnt/share/d00893600/afd-megaffn/vllm-034/work/afd-async-950-validation/deepep-src/cann-home
export CANN_HOME_SHIM=/mnt/share/d00893600/afd-megaffn/vllm-034/work/afd-async-950-validation/deepep-src/cann-home
# x86_64->aarch64 include shim (headers are architecture-independent C declarations).
SHIM=$W/deepep-src/cann-shim
mkdir -p "$SHIM"
[ -e "$SHIM/aarch64-linux" ] || ln -s /usr/local/Ascend/cann-9.3.0/x86_64-linux "$SHIM/aarch64-linux"
# Note: set_env.sh was sourced from real CANN first; ASCEND_HOME_PATH below points at a shim
# that mirrors the real layout so the pinned setup.py needs no patching.
# JIT cache on a persistent path, not /tmp.
export EP_JIT_CACHE_DIR=$W/deepep-src/jit-cache
mkdir -p "$EP_JIT_CACHE_DIR"
# Linker finds libascendcl/libhccl/libhcomm in {ASCEND_HOME_PATH}/lib64 (already correct).
cd "$W/deepep-src/repo"
export TMPDIR=$W/deepep-src/build-logs/tmp; mkdir -p "$TMPDIR"
echo "=== DeepEP owner build start $(date -Is) ==="
python3 setup.py bdist_wheel 2>&1
echo "=== DeepEP owner build done $(date -Is) ==="
ls -la dist/

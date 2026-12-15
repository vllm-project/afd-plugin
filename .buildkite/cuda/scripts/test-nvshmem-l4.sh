#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
set -euo pipefail

transport=$1
mode=$2
nvidia-smi topo -m || true
ls -l /dev/infiniband || true
df -h /dev/shm
python - <<'PY'
from importlib.metadata import version

import torch
import vllm

print("vLLM", vllm.__version__, "NVSHMEM", version("nvidia-nvshmem-cu13"))
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("Visible GPUs", devices)
assert len(devices) >= 2 and all("L4" in name.split() for name in devices[:2])
for src, dst in [(0, 1), (1, 0)]:
    print(f"CUDA P2P {src} -> {dst}", torch.cuda.can_device_access_peer(src, dst))
PY

export NVSHMEM_DEBUG=INFO
export NVSHMEM_SYMMETRIC_SIZE=256M
case "$transport" in
    ucx)
        export NVSHMEM_REMOTE_TRANSPORT=ucx NVSHMEM_DISABLE_P2P=1
        export UCX_LOG_LEVEL=info
        # Keep the SM89 bridge and UCX libraries local to this disposable pod.
        deps=$(mktemp -d)
        uv pip install --target "$deps" --no-deps libucx-cu13==1.20.0 pybind11==3.0.1
        export PYTHONPATH="$deps:${PYTHONPATH:-}"
        nvlib=$(dirname "$(python afd_plugin/connectors/gpu/async_nvshmem/library.py)")
        export LD_LIBRARY_PATH="$nvlib:$deps/libucx/lib:${LD_LIBRARY_PATH:-}"
        python -c 'import ctypes, sys; ctypes.CDLL(sys.argv[1])' "$nvlib/nvshmem_transport_ucx.so.3"
        nvcc --version
        read -r -a includes <<< "$(python -m pybind11 --includes)"
        nvcc -std=c++17 -arch=sm_89 -rdc=true -shared -Xcompiler=-fPIC \
            "${includes[@]}" -I"$nvlib/../include" \
            csrc/gpu/async_transport.cu -L"$nvlib" -lnvshmem_device \
            -l:libnvshmem_host.so.3 -lcuda -o afd_plugin/_C_gpu_async.so
        python -c 'from afd_plugin import _C_gpu_async; print(_C_gpu_async)'
        ;;
    sysmem)
        export NVSHMEM_HEAP_KIND=SYSMEM NVSHMEM_DISABLE_CUDA_VMM=1
        export NVSHMEM_REMOTE_TRANSPORT=none
        ;;
    *) exit 2 ;;
esac

python -m pytest -sv \
    "tests/gpu/test_async_gpu.py::test_async_gpu_two_stage_transport_and_shared_outputs[${mode}-1-1]"

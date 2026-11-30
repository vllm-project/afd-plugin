# Native Source Layout

The native sources are grouped by device backend:

- `npu/`: Ascend/CANN custom operators (`a2e`/`e2a`, routed-only async CAM,
  layered GMM, and A5 async Mega) and the NPU torch extension (`_C_ascend`).
  See [npu/README.md](npu/README.md) for build instructions.
- `gpu/`: opt-in CUDA/NVSHMEM asynchronous transport extension
  (`_C_gpu_async`). See [gpu/README.md](gpu/README.md) for build instructions.

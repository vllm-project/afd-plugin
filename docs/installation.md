# Installation

Requires Python **3.11-3.14** and [uv](https://docs.astral.sh/uv/).

## Source setup

```bash
git clone https://github.com/vllm-project/afd-plugin.git
cd afd-plugin
uv sync --group dev
```

`vllm` is an optional runtime extra so CPU-only or macOS development
environments can still run import/config tests without a CUDA wheel.

## GPU installation

For Linux / CUDA-capable environments only; Ascend users should skip this
command:

```bash
VLLM_VERSION_OVERRIDE=0.36.0rc1.dev564+gfc6955592 uv sync --locked --group dev --extra vllm
```

The GPU extra targets [vLLM main at `fc6955592016cc3ab267446c9613936ef35e7823`](https://github.com/vllm-project/vllm/commit/fc6955592016cc3ab267446c9613936ef35e7823)
(`0.36.0rc1.dev564+gfc6955592`). This development snapshot includes upstream
Mistral 5. The plugin has no Mistral 5 role split. GPU validation is pending.
See the [runtime matrix](support.md#tested-runtime-matrix) for earlier results.

The Git dependency builds vLLM from source. The version override is scoped
to the locked Git revision because the uv checkout can lack release tags.
Use a Linux CUDA build host with
the [target build prerequisites](https://github.com/vllm-project/vllm/blob/fc6955592016cc3ab267446c9613936ef35e7823/docs/getting_started/installation/gpu.cuda.inc.md).
The lockfile uses the CUDA requirements from that commit even when generated
on a CPU host. A preinstalled image or wheel must come from the same commit.
In that case install the plugin with `uv pip install --no-deps -e .` in that
environment to preserve its native runtime.

CI uses `vllm/vllm-openai:nightly-fc6955592016cc3ab267446c9613936ef35e7823`.
The rolling `nightly` tag can move independently of the plugin. Check the
image's `ai.vllm.build.commit` label and installed vLLM version before reuse.
If the pinned tag expires, build the upstream `vllm-openai` target from a
full clone at the same commit. Pass the local image name and tag as
`VLLM_BASE_IMAGE` and `VLLM_BASE_TAG` to `docker/Dockerfile.ci`.
The CI dependency export excludes PyTorch's dependency tree so the image
retains its own CUDA and NCCL builds. Verify the loaded libraries separately
for each build before qualifying GPU results.

`DeepEPM2NAFDConnector` also needs the `afdep` extra (afdEP-comm), or NIXL
with AFD mode for its `nixl_afd` transport (NIXL's `dev/nixl_afd` branch,
under review in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917);
see [Installation](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation) in
the connector guide for the steps). Block-FP8 FFNs use the DeepGEMM shipped
in vLLM CUDA builds.

```bash
VLLM_VERSION_OVERRIDE=0.36.0rc1.dev564+gfc6955592 uv sync --locked --group dev --extra vllm --extra afdep
```

## Ascend NPU installation

Use the pinned source pair and tested stack below. Install a compatible driver
and firmware, then confirm device visibility with `npu-smi info`.

| Component | Version |
| --- | --- |
| Python | Tested `3.12.13` |
| vLLM | `0.34.0`, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| vLLM-Ascend | commit [`7dcdb690`](https://github.com/vllm-project/vllm-ascend/commit/7dcdb690caf879a17ab07382880d5773f5202e20) |
| Tested CANN / torch / torch-npu | `9.3.0` / `2.10.0+cpu` / `2.10.0.post7` |
| Tested Triton Ascend / CAM | `3.6.0.post2` / `1.3.0` |

See the [support reference](support.md#validation-limits) for hardware coverage
and known shutdown limitations.

### Environment

The recorded A3 environment uses the official Ubuntu 22.04 arm64 nightly
from [vLLM-Ascend build 45558867839](https://github.com/vllm-project/vllm-ascend/actions/runs/45558867839).
Pull the pinned manifest before installing AFD from the repository root.

```text
quay.io/ascend/vllm-ascend@sha256:daa1bc6a1d780b49678ba49fa7f296cdad3d8a16a1994784c02c4754a2d4d562
```

### Install AFD

From the AFD repository root:

```bash
AFD_BUILD_ASCEND_OPS=1 \
SOC_VERSION=ascend910_9391 \
python -m pip install -v --no-build-isolation --no-deps -e .
```

`--no-deps` preserves the matched runtime; `--no-build-isolation` uses its
CANN/torch-npu toolchain. `AFD_BUILD_ASCEND_OPS=1` forces the native build;
`0` skips it. When unset, setup detects the Ascend environment. Both
`SOC_VERSION=910c` and specific A3 SoC names such as `ascend910_9391` select
the Ascend 910C/A3 build. See the
[native build guide](../csrc/npu/README.md) for build controls and artifacts.

On the Ubuntu A3 image, expose the installed AFD vendor before launching a
CAMP2P service so CANN can register the A2E/E2A tiling functions on startup.
From the repository root used for the editable install, run the following
with the CANN environment already activated.

```bash
afd_vendor="$PWD/afd_plugin/_cann_ops_custom/vendors/afd-plugin"
export ASCEND_CUSTOM_OPP_PATH="$afd_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$afd_vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AFD_CUST_OPAPI_LIB_PATH="$afd_vendor/op_api/lib/libcust_opapi.so"
```

### Verify

```bash
python - <<'PY'
import torch
import torch_npu
import vllm_ascend

from afd_plugin.compat.npu import ensure_afd_ascend_ops_loaded

assert torch.npu.is_available(), "torch-npu cannot see an Ascend device"
ensure_afd_ascend_ops_loaded()
print("AFD_OPS_OK")
PY
```

After `AFD_OPS_OK`, choose a [deployment recipe](../recipe/README.md).
Use the [NPU test guide](../tests/npu/README.md) to validate the runtime.

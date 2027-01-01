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
uv sync --group dev --extra vllm
```

The optional GPU extra pins `vllm==0.36.0`.

`DeepEPM2NAFDConnector` with its default transport (`afdep`, SM90+) also
needs the `afdep` extra (afdEP-comm):

```bash
uv sync --group dev --extra vllm --extra afdep
```

With `transport: nccl` (SM80+), the `vllm` extra above is enough. It uses
vLLM's NCCL and needs no afdEP-comm.

The experimental `transport: nixl_afd` (SM90+) uses NIXL's `dev/nixl_afd`
branch in place of afdEP-comm. Follow the
[NIXL AFD installation steps](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#nixl-afd-transport-experimental)
to build the tested commit.

Block-FP8 FFNs use the DeepGEMM shipped in vLLM CUDA builds with every
transport. See [Installation](gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#installation)
in the connector guide.

### Mistral 5 backport

vLLM 0.36.0 does not include Mistral 5. To add it, stop every vLLM process that
uses the environment and patch the installed vLLM. This needs GNU `patch` and
write access to the installation, and works with CUDA builds of vLLM only:

```bash
python -m afd_plugin.compat.vllm_backport apply mistral5
```

Run it in every environment that serves the model. A few shared vLLM code paths
change for all models, so use a separate environment if you also need the
released vLLM. `check` reports the state, and an interrupted `apply` or `revert`
can be run again.

To remove the backport, run `revert` and then install vLLM again:

```bash
python -m afd_plugin.compat.vllm_backport revert mistral5
```

> [!WARNING]
> `revert` is a best-effort action. Always do a fresh vLLM install after a revert.

Run `revert` first, also before an upgrade or uninstall: package managers do not
know about the added files and leave them behind. If vLLM 0.36.0 was
already reinstalled over the backport, `apply` or `revert` cleans up. After any
other version change, create a new environment. See
[vLLM source backports](design/module/compatibility_and_patches.md#vllm-source-backports).

## Ascend NPU installation

Use the two source revisions together. The image contains development builds,
so check the commits in its build metadata as well as the Python versions.
The [950DT results](support.md#ascend-950dt-results) cover a single four-card host.

| Component | Recorded build |
| --- | --- |
| Python | `3.12.13` on Linux arm64 (package range `3.11–3.14`) |
| vLLM | `v0.36.0` at [`770a0d5eab903ce8c34f7fd24334cb190dabae94`](https://github.com/vllm-project/vllm/commit/770a0d5eab903ce8c34f7fd24334cb190dabae94), distribution `0.36.0+empty` |
| vLLM-Ascend | A5 build at [`86f638ed289d480cac305f2a94b1fdbfbe74f3b5`](https://github.com/vllm-project/vllm-ascend/commit/86f638ed289d480cac305f2a94b1fdbfbe74f3b5), distribution `0.30.0.post2.dev1120+g86f638ed2` |
| CANN / driver | `9.3.0.P036` / `25.6.rc3` |
| PyTorch / torch-npu | `2.13.0+cpu` / `2.13.0.post1+dev20261216` |
| Triton Ascend | `3.6.0+dev20261215` |
| AFD operators | Bundled A2E/E2A for Ascend 950 |

### Environment

The `quay.io/ascend/vllm-ascend:nightly-main-a5` tag moves. Pin the image
index below. The tested Linux arm64 manifest was
`sha256:e8f36bb70d4655a27fab4dd5415425bcd59684299e9365f2c0c95f3de41d99e7`.

```text
quay.io/ascend/vllm-ascend@sha256:07333f01b2a82df4c1a6e566aea11132ce9879b29715da0dd9413d690de0732e
```

Use a compatible host driver and firmware. Check `npu-smi info` and activate
the CANN environment before building. On the validation host, rootless Docker
could load the image but could not open the assigned devices. Tests used the
exported image filesystem with relocated paths, the host driver and an
isolated Python environment. In-container device access was not verified.
The E2E environment also used CMake `3.31.10` and `lm-eval 0.4.12`.

### Install AFD

From the repository root in the prepared A5 environment, run

```bash
AFD_BUILD_ASCEND_OPS=1 \
SOC_VERSION=ascend950dt_9582 \
python -m pip install -v --no-build-isolation --no-deps -e .
python -m pip check
```

The A5 build also packages the [DeepGEMM host extension and JIT headers](../csrc/npu/README.md#ascend-950-asynchronous-megamoe).
Set `AFD_MAX_MBT` at build time for the desired capacity.

The image toolchain's `ascend950dt_9582` setting targets the `ascend950`
family. The device reported `Ascend950DT_9574`. Build both roles from the
same AFD revision and rebuild the extension and vendor package whenever
the device protocol changes. The 950 loader registers the bundled vendor
and selects `libafd_cust_opapi.so` automatically. An A3 path override can
load the wrong library.

`--no-deps` preserves the matched runtime. `--no-build-isolation` uses its
CANN and torch-npu toolchain. `AFD_BUILD_ASCEND_OPS=1` forces the native build,
`0` skips it, and the default detects the Ascend environment. For A3/910C
use the separate [native build guide](../csrc/npu/README.md) and a matching
A3 environment. Earlier A3 results retain their original stack.

### Verify

```bash
python - <<'PY'
import os
from pathlib import Path

import torch
import torch_npu
import vllm_ascend

from afd_plugin.compat.npu import ensure_afd_ascend_ops_loaded

assert torch.npu.is_available(), "torch-npu cannot see an Ascend device"
ensure_afd_ascend_ops_loaded()
assert Path(os.environ["AFD_CUST_OPAPI_LIB_PATH"]).name == "libafd_cust_opapi.so"
print("AFD_OPS_OK", torch.npu.device_count(), torch.npu.get_device_name(0))
PY
```

This verifies the 950 A2E/E2A extension. Continue with the
[four-card E2E commands](../tests/e2e/README.md#four-card-ascend-950dt)
or choose a [deployment recipe](../recipe/README.md). The
[NPU test guide](../tests/npu/README.md) covers separate operator checks.

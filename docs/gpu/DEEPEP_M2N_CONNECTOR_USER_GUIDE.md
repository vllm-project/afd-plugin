# DeepEP M2N Connector User Guide

## Background

`DeepEPM2NAFDConnector` is a CUDA connector that routes tokens on the Attention
side and sends them with their routes to the FFN ranks (an M:N exchange).
Dispatch and combine run on
[afdEP-comm](https://github.com/afdEP/afdEP-comm)'s DeepEP-derived
transport, one `Buffer` per lane, or on the `nccl` transport (see
[Transports](#transports)); the FFN runs its local experts on vLLM's
experts kernel, selected by the FFN's `--moe-backend` (Triton for BF16,
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) for block FP8).
This guide documents installation, the configuration contract, the required
vLLM settings, supported layouts, and operational limits.

## When to use `DeepEPM2NAFDConnector`

Use this connector for CUDA decode deployments of a supported MoE model on
Hopper (SM90) or newer GPUs (Ampere (SM80) or newer with the `nccl`
transport), when Attention and FFN run as separate processes. The connector
computes the gate and top-k on Attention. FFN ranks run only routed experts and
send the weighted rows back; Attention sums each token's top-k contributions in
combine.

How much is sent depends on the transport. `afdep` and `nixl_afd` send a token
only to the FFN ranks that hold its selected experts. With `nccl`, each
Attention rank sends its whole block of tokens, including the padding of a
CUDA-graph bucket, to every FFN rank, and each FFN rank returns a row for every
one of them. That traffic grows with the number of FFN ranks, so plan for it
when the GPUs talk over PCIe.

Supported models:

- Qwen3 MoE (`Qwen3MoeForCausalLM`) whose layers are all MoE and which has no
  shared expert.
- DeepSeek-V2 (`DeepseekV2ForCausalLM`, validated with DeepSeek-V2-Lite).
  Attention runs the dense layers and the shared experts; the shared experts
  overlap the dispatch and the FFN. With Attention TP > 1 each TP rank runs
  them, with replicated weights, on the token slice it dispatches.
- GLM-5.x (`GlmMoeDsaForCausalLM`, validated with GLM-5.3 MXFP4xFP8 on
  GB200 over the `afdep` transport; see the
  [support matrix](../support.md)) on vLLM's NVIDIA DSA model.
  Attention runs the DSA attention, the three dense layers and the shared
  expert; the FFN runs the routed experts. For the MXFP4 experts
  (`RedHatAI/GLM-5.3-MXFP4xFP8`), `--moe-backend auto` picks TRT-LLM on SM100
  (BF16 payload) and Humming on SM90 (FP8 payload, not run on the FFN service
  yet). On SM100, pass Attention
  `--quantization-config '{"linear":{"activation":null}}'`; without it vLLM
  0.34 fails to load the checkpoint. The block-128 FP8 checkpoint
  (`zai-org/GLM-5.3`) uses `--moe-backend deep_gemm` (Hopper) and the FP8
  payload; it has not run on the FFN service yet. MTP runs natively on the
  Attention ranks (its draft experts stay local). DBO runs eager or with CUDA graphs, with or without MTP,
  with decode-only micro-batching, each micro-batch keeping its own DSA
  top-k state. Attention TP > 1 and micro-batched prefill are rejected.
- Qwen3.5/Qwen3.6 MoE (`Qwen3_5MoeForConditionalGeneration`), text-only with
  `--language-model-only` and without DBO. Attention runs the shared expert.
- DeepSeek-V4 (`DeepseekV4ForCausalLM`) at Attention TP 1. Attention runs the
  gate, including the hash layers' routing by token ID, and the shared
  experts. The FFN runs V4-Flash's MXFP4 experts, with their SwiGLU clamp, on
  the kernel `--moe-backend auto` picks (Humming on Hopper, which needs
  humming-kernels) or on `marlin`. Attention warms up for minutes, so raise
  `afd_process_group_timeout_s`. See the
  [DeepSeek-V4-Flash recipes](../../recipe/gpu/DeepEPM2NAFDConnector/deepseek_v4_flash/README.md).
- DeepSeek-V4.1 (`DeepseekV41ForCausalLM`), text-only with
  `--language-model-only` and `--no-swa-bounded-replay`, at Attention TP 1 and
  without DBO. Attention runs the gate, the shared experts and Engram; the FFN
  builds only the routed experts, MXFP4 on the same kernels as V4-Flash's.
  Attention keeps the Engram tables (about 190 GiB) in host memory. DSpark
  speculative decoding (`{"method":"dspark"}`) runs on Attention alone, with
  the drafter's experts whole on each Attention rank, on the kernel
  Attention's own `--moe-backend` selects. The drafter must be the target
  checkpoint's own: a speculative config with another `model` or `revision` is
  rejected. See the
  [recipes](../../recipe/gpu/DeepEPM2NAFDConnector/deepseek_v41_flash/README.md)
  and the E2E cases in `tests/e2e/models/deepseek_v41_flash/test_gpu.py`.
- Gemma 4 MoE (`Gemma4ForCausalLM`, through
  `--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'` on every role),
  at Attention TP1. Attention runs the dense MLP and the router of every
  layer. It can also draft with the Gemma 4 MTP assistant, which has no
  experts: pass `--speculative-config` to the Attention role only.

DeepSeek-V3 is rejected with this connector.

## How it works

Let `A = num_attention_ranks` and `F = num_ffn_ranks`.

### AFD world

The connector joins one AFD world of size `F + A` ordered FFN-first:

```text
world rank:   0    1   ...  F-1   F    F+1  ...  F+A-1
member:       F0   F1  ...  F_    A0   A1   ...  A_
```

DeepEP sees this world as one symmetric expert-parallel group. FFN rank `g`
owns real experts `[g * E/F, (g + 1) * E/F)`, so `num_experts` must be
divisible by `F`; Attention ranks own dummy expert slots that routing never
selects. Any Attention:FFN ratio works.

The handshake, the model checks and the control plane use this order. The
afdEP-comm transport sees the same ranks in physical order instead: NVLink
domain by domain (DeepEP numbers ranks that way), with each domain's FFN ranks
first. When the FFN ranks fill the first domains (one node, or FFN and
Attention on separate pods) the two orders are equal. When every domain holds
the same number of FFN ranks (`4A1F,4A1F`), the connector runs afdEP-comm's
per-domain mode, which finds the FFN ranks at the start of every domain. The
connector derives the order from where the ranks run; see
[Supported layouts](#supported-layouts).

### Data path

For every MoE layer and stage, in the same order on every rank:

- Attention computes the gate and top-k, then `send_attn_output()` dispatches
  the routed rows; `recv_ffn_output()` combines the returned rows.
- FFN `recv_attn_output()` receives the rows for its local experts,
  `run_experts()` runs them on the layer's vLLM experts kernel, and
  `send_ffn_output()` sends the weighted rows back.

The FFN's experts kernel sets the receive layout. The FFN reports it in the
post-load handshake and every rank uses it:

| FFN experts kernel | Receive layout |
| --- | --- |
| DeepGEMM (`--moe-backend deep_gemm`) on block-FP8 experts, Hopper (SM90) | Expert-major (`do_expand=True`): rows grouped per local expert, each group aligned to 128 rows. DeepGEMM reads the receive buffer in place, without vLLM's permute and gather. |
| Non-batched Humming (`HummingGroupedExperts`, `--moe-backend auto` or `humming` on Hopper weight-only 4-bit experts) | Expert-major (`do_expand=True`, `expert_alignment=1`): packed per-expert rows read directly from the receive buffer with FFN-side local expert reduction on combine. |
| Any other kernel, including DeepGEMM on Blackwell | Token-major (`do_expand=False`): one row per token with its local expert ids (`-1` for experts on other ranks) and top-k weights; one reply row per token. |

These are vLLM's two DeepEP V2 receive layouts (`do_expand=True` and
`do_expand=False`). The FFN runs each MoE layer as vLLM's `FusedMoEKernel`,
on the inputs vLLM's DeepEP V2 receive hands the kernel under DP+EP. It runs:

- Kernels vLLM pairs with DeepEP V2 (Triton, DeepGEMM, Humming). With
  `--moe-backend auto` vLLM picks among them as for native DeepEP V2
  (DeepGEMM on block-FP8 experts). Triton's weight-only int4/int8 kernel
  (`TritonWNA16Experts`) fails at load: it adds the outputs of the routes it
  skips, stale values when routes go to other FFN ranks
  ([vllm#54083](https://github.com/vllm-project/vllm/pull/54083), open). Use
  `--moe-backend marlin` for those experts.
- Marlin, a `Standard` kernel, only when `--moe-backend marlin` names it, as
  vLLM runs it under allgather EP. Other `Standard` kernels fail at load.

Any other kernel fails when the FFN loads.

The wire is FP8 block-128 (e4m3 rows, one fp32 scale per 128 channels) when
every FFN layer's kernel takes block-FP8 input, as vLLM's DeepEP V2 quantizes
before dispatch, else BF16. FP8 scales are rounded as vLLM's quantization
rounds them on the FFN (DeepGEMM E8M0).

vLLM logs the chosen backend (`Using DEEPGEMM Fp8 MoE backend ...`). The
plugin logs the wire and layout (`DeepEP M2N wire: ...`) and each layer's
kernel (`Routed experts: ...`) at INFO on the `afd_plugin` logger, which
vLLM's default logging configuration hides; add that logger in a file passed
with `VLLM_LOGGING_CONFIG_PATH` to see them.

Dispatch and combine are collectives over the whole AFD world: every rank
takes part in every MoE layer and stage, including ranks with no tokens. An
FFN rank can therefore receive zero rows for a layer.

They run on the transport named by `connector_extra_config.transport`. A
transport builds one lane per in-flight micro-batch and implements the lane
role API in
[`transport.py`](../../afd_plugin/connectors/gpu/deepep_m2n/transport.py);
the connector keeps the stage plans, lane streams and experts. Each
transport module is imported only when the connector initializes.

### Transports

| `transport` | Module | Needs |
| --- | --- | --- |
| `afdep` (default) | [`afdep_comm.py`](../../afd_plugin/connectors/gpu/deepep_m2n/afdep_comm.py) | afdEP-comm, SM90+ |
| `nccl` | [`nccl.py`](../../afd_plugin/connectors/gpu/deepep_m2n/nccl.py) | vLLM's NCCL only, SM80+ |
| `nixl_afd` (experimental) | [`nixl_afd.py`](../../afd_plugin/connectors/gpu/deepep_m2n/nixl_afd.py) | NIXL with AFD mode (see [Installation](#nixl-afd-transport-experimental)), SM90+, hidden size divisible by 256 |

`nccl` moves rows with NCCL send/recv through vLLM's `PyNcclCommunicator`,
one communicator per lane over the role world (FFN ranks, then Attention
ranks):

- Dispatch: each Attention rank sends every FFN rank its block of tokens:
  rows, FP8 scales, global top-k ids and weights.
- Receive: each FFN rank maps the ids to its local experts (`-1` for the
  others) and passes the rows to its experts token-major.
- Combine: each FFN rank zeroes the rows with no local expert and returns
  each Attention rank its block; Attention sums the blocks in fp32.
- Sizes: CUDA-graph stages send `bucket` rows per Attention rank, eager
  stages each rank's token count. Both ends derive them from the stage plan,
  so no counts are exchanged.

NCCL picks the path to each peer (NVLink, PCIe, shared memory,
InfiniBand/RoCE or sockets); its `NCCL_*` environment variables apply.

`nccl` is meant for the FFN on the standalone FFN service: its recipe
(`_nccl`, `FFN_LAUNCH=faas`) and its E2E cases run it there.

### Control plane

Attention rank 0 sends each step's `AFDControlPayload` to every FFN rank.
Every rank derives the same per-stage plan from it (dispatch bucket, host
sync, graph mode), so there is no per-layer control traffic.

### Startup handshake

Before allocating transport buffers, all ranks exchange a handshake and fail
together if they disagree. The handshake checks the transport, model
shapes, lane count (DBO), `network` (`afdep` only), bucket settings, GPU
architecture (the transport's minimum), and the FFN
deployment (expert parallel, EP size, FFN TP=1, linear expert placement, no
EPLB, all2all backend and expert weight format), and, with `afdep` and
`nixl_afd`, the placement of the ranks over NVLink domains. The FFN
adopts the Attention TP size, dispatch capacity and bucket ladder reported by
the Attention ranks.

The handshake also compares a protocol version (`deepep_m2n/N`), which
changes whenever the handshake or wire contract does. Ranks whose plugin
versions use different protocols fail with `ranks disagree on protocol`, even
when their options are identical. Upgrade and restart every
Attention and FFN rank of a deployment together, including standalone FFN
services; upgrading one role at a time is not supported.

## Installation

What the connector needs in addition to the plugin and vLLM depends on the
selected [transport](#transports). See
[GPU installation](../installation.md#gpu-installation) for the extras each
transport needs.

For `transport: nccl`, skip step 1. It uses the NCCL that vLLM already
loads and needs no afdEP-comm, NCCL device headers or `AFDEP_NCCL_ROOT`.
For `transport: nixl_afd`, follow the
[NIXL AFD installation steps](#nixl-afd-transport-experimental) in place of
step 1.

1. **afdEP-comm**, for `transport: afdep` only, installed by the plugin's
   `afdep` extra (the `afdep-comm` package, pinned in `pyproject.toml`).
   Uninstall an older `afdep` package first; both provide the `afdep` module.

   ```bash
   python -m pip uninstall -y afdep
   python -m pip install --no-deps \
     "afdep-comm @ git+https://github.com/afdEP/afdEP-comm.git@<tag pinned in pyproject.toml>"
   ```

   The pinned afdEP-comm requires NCCL 2.30.7 or newer with device headers.
   When NCCL comes from the `nvidia-nccl` wheel, point `AFDEP_NCCL_ROOT` at
   it and add its `lib` directory to `LD_LIBRARY_PATH` on both roles.
   See the [NCCL build check](https://github.com/afdEP/afdEP-comm/blob/c417c1665f466d7608d81591b909ab27164429db/afdep/_build.py#L100-L125).

   ```bash
   NCCL=$(python -c "import nvidia.nccl; print(nvidia.nccl.__path__[0])")
   export AFDEP_NCCL_ROOT=$NCCL LD_LIBRARY_PATH=$NCCL/lib:${LD_LIBRARY_PATH:-}
   ```

   The H20 PyTorch 2.14 build selected GCC 13.4 and compiled the host source
   with `-std=c++20`. If the linker reports `cannot find -lcuda` on a host
   with the versioned driver library, scope the toolkit's stub directory to
   the build's `LIBRARY_PATH`. Keep the real driver library on the runtime
   library path. The following uses the tested CUDA 13 directory layout.

   ```bash
   export CUDA_HOME=/usr/local/cuda-13.0
   export CXX=/path/to/g++-13
   export CUDAHOSTCXX="$CXX"
   LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}" \
     python -m afdep doctor --build
   ```

2. **DeepGEMM**, only for `--moe-backend deep_gemm` (block-FP8
   checkpoints). Every vLLM `v0.36.0` CUDA build ships it, including the
   `vllm/vllm-openai` image. It compiles its kernels on first use, so the
   first start on a host is slower.

3. A GPU with the transport's minimum compute capability on every rank:
   9.0 or newer for `afdep` and `nixl_afd`, 8.0 or newer for `nccl`.

### NIXL AFD transport (experimental)

`transport: nixl_afd` runs dispatch and combine on NIXL's EP runtime in AFD
mode, from NIXL's `dev/nixl_afd` branch (under review in
[ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)).
The tested commit is `e6ba3d6`.

Before you start:

- Image: `vllm/vllm-openai` at the vLLM version the plugin pins (see
  [GPU installation](../installation.md#gpu-installation)).
- Limits: hidden size divisible by 256; `num_sms`, `num_qps` and `network`
  are ignored and `combine_sm_handoff` stays off, each with a warning.
- Run the steps in the image as root (they install into `/usr/local`).
  `<ucx>` is the UCX install prefix, `<cuda>` the CUDA toolkit
  (`/usr/local/cuda`, the image's `CUDA_HOME`), `<nixl>` the NIXL directory of
  Step 5. Keep it: the Python bindings load from it.

**Step 1. Install the build tools.** UCX's `--with-cuda` also needs the
CUDA NVML and runtime/driver development packages. The block takes their
version from `<cuda>`'s `nvcc` and stops if it finds none.

```bash
cuda_ver=$(<cuda>/bin/nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\),.*/\1-\2/p') &&
  [ -n "$cuda_ver" ] && apt-get update &&
  apt-get install -y --no-install-recommends git pkg-config cmake \
    autoconf automake libtool make libibverbs-dev librdmacm-dev libnuma-dev \
    cuda-nvml-dev-$cuda_ver cuda-cudart-dev-$cuda_ver cuda-driver-dev-$cuda_ver
```

**Step 2. Remove the image's NIXL wheels.** vLLM's MoE code imports
them, and with them installed the built NIXL's bindings failed to load
(undefined symbol). The block removes each installed `nixl` wheel and checks
that none is left.

```bash
pkgs=$(python3 -m pip list --format=freeze) &&
  nixl_pkgs=$(printf '%s\n' "$pkgs" | sed -nE 's/^(nixl([-_]cu[0-9]+)?)==.*/\1/Ip') &&
  { [ -z "$nixl_pkgs" ] || python3 -m pip uninstall -y $nixl_pkgs; } &&
  left=$(python3 -m pip list --format=freeze) &&
  ! printf '%s\n' "$left" | grep -qiE '^nixl([-_]cu[0-9]+)?=='
```

**Step 3. Install Abseil as shared libraries** (from your work directory), as NIXL's
`contrib/Dockerfile` does. With a static Abseil, `libnixl_common.so` and
`libserdes.so` each carried a copy and `ElasticBuffer()` aborted.

```bash
git clone --depth 1 --branch 20250814.2 https://github.com/abseil/abseil-cpp.git
cmake -S abseil-cpp -B abseil-cpp/build -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DBUILD_SHARED_LIBS=ON \
  -DABSL_PROPAGATE_CXX_STD=ON -DABSL_ENABLE_INSTALL=ON
cmake --build abseil-cpp/build -j 12 && cmake --install abseil-cpp/build && ldconfig
```

**Step 4. Build UCX** (from your work directory) with CUDA and the GPU device
API, at the UCX version the tested NIXL commit builds by default (`v1.24.x`;
see its
[UCX prerequisites](https://github.com/ai-dynamo/nixl/blob/e6ba3d6db5a99d8ac050feede27e735accf8c070/README.md#ucx)
and EP
[requirements](https://github.com/ai-dynamo/nixl/blob/e6ba3d6db5a99d8ac050feede27e735accf8c070/runtime/ep/README.md#requirements)).

- Several NVLink domains (for example two GB200 racks): keep `--with-gda`,
  and check that `config.h` then has `#define HAVE_GDA 1` (configure drops
  GDA silently when its prerequisites are missing).
- One NVLink domain: `--without-gda` also works.

```bash
git clone --recurse-submodules --branch v1.24.x https://github.com/openucx/ucx.git && cd ucx
./autogen.sh
./contrib/configure-release-mt --prefix=<ucx> --enable-shared --disable-static \
  --disable-doxygen-doc --enable-optimizations --without-avx --enable-cma \
  --enable-devel-headers --with-verbs --with-dm --without-gdrcopy \
  --with-cuda=<cuda> --with-gda
make -j 12 && make install-strip
cd ..
```

**Step 5. Build and install NIXL with the EP runtime** (from your work
directory;
[NIXL EP installation](https://github.com/ai-dynamo/nixl/blob/e6ba3d6db5a99d8ac050feede27e735accf8c070/runtime/ep/README.md#installation)).

- Set `-Dnixl_cuda_arch_list` to `90` on H100 or `100` on GB200.
- The block builds the tested commit, fetched by its full hash. It is one
  `&&` chain: it stops at the first failing command and builds only after
  checking that `HEAD` is the tested commit.
- Meson 1.12.1 and pybind11 3.1.0 are the versions NIXL main's wheel build
  pins
  ([`contrib/build-wheel.sh`](https://github.com/ai-dynamo/nixl/blob/9823009b5f01b0ed27b4053bbb928ddb15b96308/contrib/build-wheel.sh#L124-L126)):
  with Meson 1.13, `meson setup` stops at the EP runtime's check "UCX device
  API with CUDA IPC is unavailable". pybind11 comes from PyPI because
  Ubuntu's `pybind11-dev` can be too old for the image's Python.
- The `CPATH` lines find the CUDA headers of the image's `nvidia` wheels for
  `<cuda>`'s major version.

```bash
mkdir nixl && cd nixl && git init &&
  git fetch https://github.com/ai-dynamo/nixl.git e6ba3d6db5a99d8ac050feede27e735accf8c070 &&
  git checkout FETCH_HEAD &&
  [ "$(git rev-parse HEAD)" = e6ba3d6db5a99d8ac050feede27e735accf8c070 ] &&
  python3 -m pip install meson==1.12.1 ninja pybind11==3.1.0 &&
  export PKG_CONFIG_PATH=<ucx>/lib/pkgconfig &&
  cu=cu$(<cuda>/bin/nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p') &&
  [ "$cu" != cu ] &&
  CPATH=$(python3 -c "import nvidia, os, sys; print(next(os.path.join(p, sys.argv[1], 'include') for p in nvidia.__path__ if os.path.isdir(os.path.join(p, sys.argv[1], 'include'))))" "$cu") &&
  export CPATH &&
  meson setup build --prefix=/usr/local -Ducx_path=<ucx> -Dbuild_nixl_ep_runtime=true \
    -Dnixl_cuda_arch_list=90 -Denable_plugins=UCX -Ddisable_gds_backend=true \
    -Dbuild_examples=false -Dbuild_tests=false -Dwerror=false &&
  meson compile -C build && meson install -C build
```

**Step 6. Set the runtime paths and check the install.** Every Attention and
FFN process needs these variables, so set them in each role's launch
environment too. If your jobs set `UCX_TLS` or `UCX_NET_DEVICES`, unset
them in each role's environment. Set `NIXL_EP_JIT_CACHE_DIR` to `<cache>`, a
directory only this NIXL and UCX build uses, as NIXL's
[JIT cache notes](https://github.com/ai-dynamo/nixl/blob/e6ba3d6db5a99d8ac050feede27e735accf8c070/runtime/ep/README.md#jit-cache)
ask.

```bash
lib=/usr/local/lib/$(uname -m)-linux-gnu
export PYTHONPATH=/usr/local/lib/python3/dist-packages:<nixl>/src/bindings/python/nixl-meta
export LD_LIBRARY_PATH=$lib:<ucx>/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NIXL_PLUGIN_DIR=$lib/plugins
export NIXL_EP_JIT_CACHE_DIR=<cache>
python3 -c "from nixl.runtime import ep; assert hasattr(ep, 'AFDRole')"
```

**Step 7. Select the transport** on both roles, in `connector_extra_config`:

```json
"connector_extra_config": {"transport": "nixl_afd"}
```

To test it, see the [GPU connector tests](../../tests/gpu/README.md) and the
[E2E cases](../../tests/e2e/README.md#deepep-m2n-scenarios).

## Configuration

AFD configuration is supplied through vLLM's `--additional-config` under the
`afd` key. Attention and FFN processes use the same values except `role`.

```jsonc
{
  "afd": {
    "role": "attention",
    "connector": "DeepEPM2NAFDConnector",
    "host": "127.0.0.1",
    "port": 6239,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 2,
    "compute_gate_on_attention": true,
    "connector_extra_config": {
      "num_lanes": 1
    }
  }
}
```

### Common fields

| Field | Required value or meaning |
| --- | --- |
| `role` | `"attention"` or `"ffn"`. |
| `connector` | `"DeepEPM2NAFDConnector"`. |
| `host`, `port` | AFD rendezvous address. All ranks use the same values; `host` must be reachable from every rank and host the first FFN rank. |
| `num_attention_ranks` | Attention DP x TP. |
| `num_ffn_ranks` | FFN DP (FFN TP is 1). |
| `compute_gate_on_attention` | Must be `true` on both roles. |
| `afd_process_group_timeout_s` | AFD process-group timeout, default 120 s. Increase it when Attention cold startup and warmup take longer. The H20 Qwen3 validation used 600 s. |
| `async` / `async_dp` | Must remain `false`. |

### `connector_extra_config`

Unknown keys are rejected. All keys are optional. There is no experts or
layout setting: the FFN runs the kernel vLLM builds for `--moe-backend`, and
that kernel decides the receive layout (see [Data path](#data-path)).

Deprecated: `payload_format` is ignored with a warning. The wire format
follows the FFN's experts kernel (see [Data path](#data-path)); remove the key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `transport` | `str` | `"afdep"` | Dispatch/combine backend: `"afdep"` (afdEP-comm), `"nccl"` (NCCL point-to-point only) or `"nixl_afd"` (NIXL AFD, experimental); see [Transports](#transports) and each transport's [limitations](#requirements-and-limitations). Must match on both roles; the handshake rejects ranks that disagree. |
| `capacity_tokens_per_rank` | `int \| null` | `null` | Largest dispatch one Attention rank issues per call (with Attention TP, its slice); sizes the transport buffers. `null` uses the larger of `max_num_batched_tokens` and the largest CUDA-graph capture size, divided by the Attention TP size. |
| `num_lanes` | `int \| null` | `null` | In-flight micro-batches, one transport lane each, `1` or `2`. `null` uses vLLM's micro-batch count: 2 with DBO, otherwise 1. |
| `bucket_granularity` | `int` | `1` | Dispatch buckets are rounded up to this multiple, then to the next rung of the bucket ladder derived from the CUDA-graph capture sizes. Every step uses one of a few kernel sets compiled at startup. |
| `cpu_sync_min_tokens` | `int` | `0` | Eager steps whose bucket is below this value skip the host sync that reads receive counts; FFN ranks then allocate the worst-case receive size. `0` always syncs in eager mode. Graph steps never sync. |
| `num_sms` | `int` | `0` | SMs used by the dispatch/combine kernels. `0` uses a fixed fraction of the device. `afdep` only: `nccl` and `nixl_afd` ignore it, with a warning. |
| `num_qps` | `int` | `0` | RDMA queue pairs per transport buffer. `0` uses the transport's default. `afdep` only: `nccl` and `nixl_afd` ignore it, with a warning. |
| `expert_num_sms` | `int` | `0` | SMs for vLLM's DeepGEMM kernels on the FFN; must be even, needs DeepGEMM. `0` uses all SMs. With DBO, a value that leaves SMs for the other lane's transport kernels avoids delaying overlapping GEMMs. |
| `combine_sm_handoff` | `bool` | `false` | Experimental. FFN only, CUDA graphs with DBO in one NVLink domain: each captured expert pass after the first waits until every block of the other lane's preceding combine has started, so the combine can get its SMs before the experts kernel takes them all. It helps when the FFN waits for Attention: the combine back to Attention is then on the critical path, so starting it sooner shortens the step. When the FFN is the bottleneck, the gate only delays the expert pass. CUDA treats this trigger as best effort, so the expert pass may instead wait for the combine to finish. Measure per deployment, and compare against `expert_num_sms`. Elsewhere (one lane, several NVLink domains, or the `nccl` or `nixl_afd` transport) it stays off with a warning. |
| `cpu_timeout_s` | `int` | `120` | Transport host-wait timeout. Raise it (the DeepSeek-V4 and V4.1 E2E cases use 360) when vLLM tunes kernels for longer during Attention's warm-up. `nccl` ignores it, with a warning. |
| `gpu_timeout_s` | `int` | `120` | Transport kernel-spin timeout. `nccl` ignores it, with a warning. |
| `network` | `object` | see below | Fabric settings. `afdep` only: `nccl` and `nixl_afd` ignore it, with a warning, and use the defaults, so its value need not match across ranks. |

`network` keys:

| Key | Default | Meaning |
| --- | --- | --- |
| `gin` | `"auto"` | NCCL GIN (RDMA between NVLink domains). `auto` enables it only when ranks span several NVLink domains; `on` and `off` force it. `off` is rejected when ranks span several domains. |
| `hybrid` | `"auto"` | DeepEP hybrid mode (rail-aligned RDMA plus NVLink forwarding). `auto` means on. |
| `rdma_traffic_class` | `3` | GIN service level / traffic class. |

The connector sets DeepEP's GIN switch (`EP_DISABLE_GIN`) itself from the
network plan; do not set it in the launch environment. NICs are NCCL's own
per-GPU choice. On RoCE whose rails are separate, unrouted subnets, pin every
rank to NICs on one shared rail with `NCCL_IB_HCA`.

For multi-node deployments using `network.hybrid: "on"` with pure-role pods
(no pod mixing Attention and FFN ranks, e.g., `0A8F,8A0F`) and an expert-major
receive layout (`do_expand=True`), `afdEP-comm` also accepts optional lossy
E4M3 combine compression via `AFDEP_HYBRID_FP8_COMBINE=1` and
`AFDEP_HYBRID_FP8_COMBINE_MIN_BUCKET=<tokens>` (set identically on all
Attention and FFN ranks). Pure-role pods allow full-duplex unidirectional RoCE
and satisfy `afdEP-comm`'s hybrid FP8 combine requirement; validate task
accuracy and measure end-to-end TPOT per model, as models whose combine traffic
is already hidden behind Attention compute see limited or batch-specific gains.

`num_lanes` and the DBO setting must match on both roles; the Attention-side
capacity and bucket ladder are adopted by the FFN in the handshake. An FFN rank
that sets `capacity_tokens_per_rank` explicitly must agree with Attention.

## Required vLLM settings

| Setting | Role | Requirement |
| --- | --- | --- |
| ModelRunnerV2 | Both | Native upstream behavior. See [runtime settings](../configuration.md#runtime-and-execution). |
| `--enable-expert-parallel` | Both | Required. FFN EP size equals `num_ffn_ranks`. |
| `--tensor-parallel-size` | FFN | Must be `1`. Attention may use TP > 1. |
| Expert placement | FFN | `linear` (vLLM's default `--expert-placement-strategy`). |
| `--all2all-backend` | FFN | `allgather_reducescatter`, which AFD selects when the option is unset (vLLM's `auto`). The connector moves the rows itself, so vLLM's MoE all-to-all never runs; this backend allocates no buffers and keeps vLLM's own DeepEP out of the process. |
| `--moe-backend` | FFN (and Attention for a V4.1 DSpark drafter's local experts) | Selects the vLLM experts kernel the FFN runs. Only modular kernels (experts without the router) qualify: `auto` picks among them, and a monolithic backend fails at startup. `auto` picks among the kernels that take padded rows, as vLLM's DeepEP V2 does: DeepGEMM on block FP8 (the expert-major receive on Hopper), Triton on BF16, and on Hopper Humming for weight-only 4-bit experts when humming-kernels is installed. An explicit backend may also name Marlin (`marlin`), a `Standard` kernel, which runs on the `standard` wire; the wire format then follows that kernel. Other `Standard` kernels fail at startup. vLLM rejects `deep_gemm` on BF16 experts. `humming` builds `HummingGroupedExperts` with several FFN ranks and `HummingIndexedExperts` with one; `VLLM_HUMMING_MOE_GEMM_TYPE` (`grouped` or `indexed`) on the FFN overrides that. Humming keeps BF16 activations unless the FFN sets `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":128,"quant_mode":"dynamic_group"}'`, which the FP8 payload needs; without it the payload is BF16. Do not set it on Attention. MXFP4 experts (GLM-5.3 MXFP4xFP8): TRT-LLM on SM100 (BF16 payload); `humming` on SM90, W4A8 on the checkpoint's block-128 FP8 activations (FP8 payload); `marlin` runs them W4A16 on the `standard` wire (BF16 payload). GPU-tested: Triton (BF16, block FP8), DeepGEMM (block FP8), Humming (block FP8, weight-only 4-bit) and Marlin (block FP8, `standard` wire). V4-Flash's and V4.1-Flash's MXFP4 experts also run on Humming on SM90 (FP8 payload, both GPU-tested at `f33ca30`) and on Marlin, over BF16 activations (both GPU-tested on the `standard` wire; V4.1-Flash at `95c3d1f9`). |
| `--enable-eplb` | Both | Not supported. |
| `--enable-dbo` | Both | Optional, but must match on both roles. DBO uses exactly two micro-batches. |
| CUDA graphs | Both | Eager or `FULL_DECODE_ONLY`. |
| Pipeline / context parallelism, sequence-parallel MoE | Both | Not supported. |

## Supported layouts

| Layout | Status |
| --- | --- |
| `F >= 1`, any `A`, `num_experts % F == 0` | Supported. The Qwen3 E2E cases use `2A2F`, which is the smallest layout that runs expert parallelism over several FFN ranks. |
| Attention DP x TP | Supported, including TP > 1: each TP rank dispatches its slice of the DP rank's tokens and the TP group all-gathers the combined rows. |
| FFN DP x TP1 | Required. FFN experts are not TP-sharded. |
| One node | Supported; ranks reach each other over NVLink. |
| Several nodes or pods | Supported for the placements below. The fabric must route between the NICs NCCL picks. |

The placement rules below apply to `afdep`; `nccl` accepts any placement.

Write each pod's ranks as `<a>A<f>F`, in pod order (on HGX every pod is one
NVLink domain; on NVL72, pods in one NVLink clique form one domain). A
placement is valid when:

1. every pod holds the same number of GPUs;
2. either the FFN ranks fill the first pods, or every pod holds the same
   number of FFN ranks;
3. FFN DP ranks rise in pod order, and so do Attention DP ranks;
4. `num_experts % F == 0`, and Attention TP stays inside a pod.

Inside a pod, put the FFN ranks on the same local GPUs in every pod
(the recipes use the first ones): DeepEP's hybrid mode pairs ranks across pods
by their position in the pod.

| Placement | Accepted | afdEP-comm mode |
| --- | --- | --- |
| `4A2F` (one pod) | yes | FFN prefix |
| `2A0F,0A2F`, `0A4F,4A0F` | yes | FFN prefix |
| `3A2F,5A0F` | yes | FFN prefix (one mixed pod at the boundary) |
| `0A1F,0A1F,1A0F,1A0F` | yes | FFN prefix, pods of one GPU |
| `4A1F,4A1F`, `1A1F,1A1F`, `6A2F,6A2F` | yes | per-domain, `f` = FFN ranks per pod |
| `4A1F,3A2F` | no | the FFN count varies from pod to pod |
| `0A1F,0A1F,2A0F,2A0F`, `0A2F,4A0F` | no | pods of different sizes |

The rejected placements usually have an equivalent with equal pods: for
example `0A2F,2A0F,2A0F` instead of `0A2F,4A0F`. There is nothing to
configure; the handshake rejects other placements with the pods' shapes in
the message.

## Multi-pod deployment

Each pod starts one `vllm serve` per role it holds, with the AFD config
(`num_attention_ranks = A`, `num_ffn_ranks = F`, `host:port` = the pod that
holds FFN rank 0) the same on every rank. For each role, with `S` = the role's
DP size, `L` = this pod's local DP size and `start` = the sum of the local
sizes of the pods before it:

| Flag | First pod holding the role | Other pods holding the role |
| --- | --- | --- |
| `--data-parallel-size` | `S` | `S` |
| `--data-parallel-size-local` | `L` | `L` |
| `--data-parallel-address` / `--data-parallel-rpc-port` | its own address | the first pod's address |
| `--data-parallel-start-rank` | omitted | `start` |
| `--headless` | no | yes |

When one pod holds the whole role, pass only `--data-parallel-size`. Do not
pass `--data-parallel-start-rank 0` on the first pod: vLLM reads an explicit
start rank on a non-headless engine as hybrid load balancing and then rejects
the headless pods. The FFN DP rank is the FFN's EP rank, so it decides which
experts a pod loads; `--enable-ep-weight-filter` keeps each FFN from reading
the other experts' weights.

The [DeepEP M2N recipes](../../recipe/gpu/DeepEPM2NAFDConnector/README.md#layout)
derive all of these flags from a `LAYOUT` such as `2A0F,0A2F` or `4A1F,4A1F`
and the pod index (`POD=AFD_<k>`).

## Minimal launch shape

`2A2F` on one node with Qwen3-30B-A3B (BF16), Attention DP2 on GPUs 0-1 and
FFN DP2 on GPUs 2-3:

Attention side:

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve /path/to/Qwen3-30B-A3B \
  --data-parallel-size 2 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-cudagraph-capture-size 64 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --host 127.0.0.1 \
  --port 18000 \
  --additional-config '{"afd":{"role":"attention","connector":"DeepEPM2NAFDConnector","host":"127.0.0.1","port":6239,"num_attention_ranks":2,"num_ffn_ranks":2,"compute_gate_on_attention":true}}'
```

FFN side:

```bash
CUDA_VISIBLE_DEVICES=2,3 vllm serve /path/to/Qwen3-30B-A3B \
  --data-parallel-size 2 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --max-num-seqs 64 \
  --max-cudagraph-capture-size 64 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --host 127.0.0.1 \
  --port 18001 \
  --additional-config '{"afd":{"role":"ffn","connector":"DeepEPM2NAFDConnector","host":"127.0.0.1","port":6239,"num_attention_ranks":2,"num_ffn_ranks":2,"compute_gate_on_attention":true}}'
```

Send API traffic only to the Attention server. For eager, DBO and Attention
TP examples, see the
[DeepEP M2N recipes](../../recipe/gpu/DeepEPM2NAFDConnector/README.md).

The FFN side can instead run as the standalone FFN service
(`torchrun -m afd_plugin.ffn_faas serve --backend gpu-deepep-m2n`), which
constructs no vLLM Worker; the recipes start the FFN that way by default. See
the [standalone GPU FFN service guide](STANDALONE_FFN_SERVICE.md) for the
models it runs. Text-only Gemma 4 26B-A4B is validated with the FFN on that
service only.

For prefill/decode disaggregation (2P1A1F, with the FFN on the service), see
the DeepSeek-V2-Lite
[disaggregation recipes](../../recipe/gpu/DeepEPM2NAFDConnector/deepseek_v2_lite/README.md#prefilldecode-disaggregation).

## Validation

- CPU unit tests:
  [`tests/unit/connectors/test_deepep_m2n_connector.py`](../../tests/unit/connectors/test_deepep_m2n_connector.py)
  runs against a fake afdEP module when afdEP-comm is not installed;
  [`test_deepep_m2n_layout.py`](../../tests/unit/connectors/test_deepep_m2n_layout.py)
  checks the placement table above;
  [`test_deepep_m2n_nccl.py`](../../tests/unit/connectors/test_deepep_m2n_nccl.py)
  checks the `nccl` lanes over an in-process loopback;
  [`test_deepep_m2n_nixl_afd.py`](../../tests/unit/connectors/test_deepep_m2n_nixl_afd.py)
  checks the NIXL AFD transport's buffer setup and exchanges against a NIXL
  stand-in.
- GPU connector tests: [`tests/gpu`](../../tests/gpu/README.md) checks
  dispatch, the FFN's experts (Triton, and DeepGEMM in both receive
  layouts) and combine against references on one node;
  `test_deepep_m2n_nccl_gpu.py` runs them on the `nccl` transport.
- Model E2E: the Qwen3 MoE cases `afd-deepep-m2n-*-2a2f` in
  [`tests/e2e`](../../tests/e2e/README.md#deepep-m2n-scenarios) (eager, graph,
  graph + DBO, and Attention TP2), the same five DeepSeek-V2-Lite cases, the
  Qwen3.6 MoE eager, graph and Attention TP2 graph cases, and the two-pod
  cases in `tests/e2e/models/qwen3_moe/test_qwen3_moe_multi_pod.py`. Each has
  a twin, `afd-deepep-m2n-faas-*`, that runs the FFN role on the standalone FFN
  service. The `afd-deepep-m2n-nccl-*` cases of Qwen3 MoE and
  DeepSeek-V2-Lite run the FFN service on the `nccl` transport; only the
  DeepSeek-V2-Lite ones fit 4x L4. Gemma 4 26B-A4B has eager, graph, graph +
  DBO and graph + MTP cases on the standalone FFN service only.
- CI: ready and merge run the six DeepSeek-V2-Lite `afd-deepep-m2n-nccl-*`
  cases on 4x L4. Weekly runs, on H100, the Qwen3 MoE and Qwen3.6 MoE eager and
  graph cases on the FFN service and the Qwen3 MoE graph + DBO case both ways,
  and the `nccl` device tests on L4.

## Requirements and limitations

All transports:

- Qwen3 MoE with every layer MoE and no shared expert, DeepSeek-V2,
  text-only Qwen3.5/Qwen3.6 MoE without DBO, text-only DeepSeek-V4.1 at
  Attention TP1 without DBO, text-only Gemma 4 MoE at Attention TP1, or
  DeepSeek-V4 at Attention TP1.
- `compute_gate_on_attention=true` on both roles; EPLB is not supported.
- FFN TP must be 1; FFN EP size equals `num_ffn_ranks`.
- `num_experts` must be divisible by `num_ffn_ranks`.
- CUDA graphs are limited to `FULL_DECODE_ONLY`; DBO uses exactly two
  micro-batches and must be enabled on both roles or neither.
- Every rank must take part in every MoE layer and stage.
- Every rank runs the configured transport; there is no fallback.

`afdep`:

- SM90 or newer on every rank; the handshake rejects older GPUs.
- afdEP-comm installed (see [Installation](#installation)).
- Rank placement as in [Supported layouts](#supported-layouts).
- GLM-5.x (`GlmMoeDsaForCausalLM`): Attention TP1, standalone FFN service only
  (rejects the `vllm serve` FFN Worker), MXFP4 (Humming on SM90, TRT-LLM on
  SM100) or block-128 FP8 experts, optional MTP on Attention, and decode-only
  DBO with or without MTP (not run on `nccl` or `nixl_afd`; see
  [supported configurations](../support.md#models)).
- `cpu_timeout_s` and `gpu_timeout_s` bound host waits and kernel spins. See
  [Recovering from a startup failure](#recovering-from-a-startup-failure) for
  failures during collective construction.

`nccl`:

- SM80 or newer on every rank; the handshake rejects older GPUs.
- vLLM's PyNCCL on every rank (`VLLM_DISABLE_PYNCCL` unset, NCCL library
  loadable); otherwise every rank fails at startup, naming the ranks without
  it.
- Any rank placement.
- The FFN receives rows token-major; DeepGEMM experts permute them.
- Each FFN rank receives every Attention rank's tokens.
- `num_sms`, `num_qps`, `cpu_timeout_s`, `gpu_timeout_s` and `network` are
  ignored, with a warning.
- No timeout: a rank whose peer died waits in NCCL until it is killed.
- No `expandable_segments:True` on any rank (`PYTORCH_ALLOC_CONF`, or
  `PYTORCH_CUDA_ALLOC_CONF` when the former is unset); otherwise every rank
  fails at startup, naming the ranks that set it. An FFN rank with it hung
  on its first receive with no error, and Attention receives the combine
  into the same kind of buffers.

`nixl_afd` (experimental):

- SM90 or newer on every rank; the handshake rejects older GPUs.
- [NIXL with AFD mode](#nixl-afd-transport-experimental) installed. Across
  NVLink domains, build UCX with GDA.
- Rank placement as in [Supported layouts](#supported-layouts); across NVLink
  domains NIXL runs hybrid AFD (RDMA between domains).
- Hidden size divisible by 256.
- `num_sms`, `num_qps` and `network` are ignored, with a warning: NIXL picks
  its kernel SMs and sets up its network itself.
- `combine_sm_handoff` stays off, with a warning.

### Recovering from a startup failure

With the `afdep` transport (afdEP-comm), creating each lane is collective. If one rank fails in
the native buffer constructor, peers can remain inside that constructor with
either one or two lanes. On the second lane, the failing rank can also wait
while closing the first. The role check runs only after all lanes have been
created. The process-group, CPU and GPU timeouts cover individual operations
and provide no deadline for the entire startup.

Treat all Attention and FFN ranks as one restart group. Monitor both role
processes and the Attention API's `/v1/models` endpoint. If either role exits
before readiness or the startup deadline expires, stop both roles on every
host, force-kill surviving workers after a finite grace period, and wait for
them to exit before relaunching the full group on the rendezvous address.
Allow enough startup time for a cold model load and kernel compilation.

- The [single-node E2E launcher](../../tests/e2e/deployment.py) polls both
  role processes and Attention readiness. Its `--startup-timeout` defaults to
  900 s. On failure, cleanup signals the role processes and allows 20 s by
  default before sending `SIGKILL` to surviving process groups.
- The [colocation recipe](../../recipe/gpu/common/afd_colocation.sh) starts
  separate role processes with a 3600 s process-group timeout. Its shell
  `wait` has no startup deadline. When both roles run in one Kubernetes
  container, run the recipe as the container command and configure a
  [startup probe](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/#protect-slow-starting-containers-with-startup-probes)
  that runs `curl -fsS --max-time 2 http://127.0.0.1:18000/v1/models` inside
  the container. For example, `timeoutSeconds: 3`, `periodSeconds: 10` and
  `failureThreshold: 90` give a roughly 15-minute startup budget. Set a finite
  termination grace period and a restart policy that relaunches the container.
  When roles span containers or pods, the controller must stop and recreate every
  member on a startup failure. A probe on one container restarts only that
  container.

# NIXL AFD Transport Installation (Experimental)

`transport: nixl_afd` runs `DeepEPM2NAFDConnector` dispatch and combine on
NIXL's EP runtime in AFD mode, from NIXL's `dev/nixl_afd` branch (under review
in [ai-dynamo/nixl#2917](https://github.com/ai-dynamo/nixl/pull/2917)). The
tested commit is `e6ba3d6`.

See [DeepEP M2N Connector User Guide](DEEPEP_M2N_CONNECTOR_USER_GUIDE.md) for
connector configuration, supported layouts, and transport comparisons.

## Before you start

- Image: `vllm/vllm-openai` at the vLLM version the plugin pins (see
  [GPU installation](../installation.md#gpu-installation)).
- Limits: SM90 or newer on every rank; hidden size divisible by 256; `num_sms`,
  `num_qps` and `network` are ignored and `combine_sm_handoff` stays off, each
  with a warning.
- Run the steps in the image as root (they install into `/usr/local`).
  `<ucx>` is the UCX install prefix, `<cuda>` the CUDA toolkit
  (`/usr/local/cuda`, the image's `CUDA_HOME`), `<nixl>` the NIXL directory of
  Step 5. Keep it: the Python bindings load from it.

## Build and install steps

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

**Step 3. Install Abseil as shared libraries** (from your work directory), as
NIXL's `contrib/Dockerfile` does. With a static Abseil, `libnixl_common.so` and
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

## Validation

To test the transport, see the [GPU connector tests](../../tests/gpu/README.md)
and the [E2E cases](../../tests/e2e/README.md#deepep-m2n-scenarios).

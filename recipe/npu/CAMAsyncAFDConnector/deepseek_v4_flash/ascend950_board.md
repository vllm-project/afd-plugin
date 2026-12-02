# Ascend 950 AFD_ASYNC Flash board acceptance

The eight-device case uses BF16 KV, an MXFP4 DeepSeek-V4-Flash checkpoint, vLLM `62d4bc3c`, vLLM-Ascend `7dcdb690`, DeepEP-Ascend `25b5153e` and DeepJIT `65f51395`. Use the source checkout for this PR, a compatible driver and an A5 aarch64 development/serving image with CPython 3.12, CANN 9.3 and matching torch / torch-npu libraries. The recorded board environment used CANN 9.3.0.P257, torch 2.10.0+cpu and torch-npu 2.10.0.post7.

## Prepare the environment

```bash
export recipe=recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash
export AFD_IMAGE='<qualified Ascend 950 image>'
export AFD_CONTAINER=afd-flash-034
export AFD_WORK=/data/afd-board
export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7
export AFD_NPU_E2E_MODEL=/data/models/DeepSeek-V4-Flash
export HCCL_IF_IP='<advertised interface IP>'
export HCCL_SOCKET_IFNAME='<HCCL network interface>'
# Use this when the host supplies urma-core/ and urma-providers/.
# export AFD_URMA_ROOT=/data/950/urma-libs
bash "$recipe/container_ascend950.sh" --detach "$AFD_CONTAINER"
AFD_INSTALL_BUILD_DEPS=1 bash "$recipe/host_ascend950.sh" setup source
bash "$recipe/host_ascend950.sh" preflight
```

Source mode applies [the board-tested backport](sas_metadata_size.patch) in the private vLLM-Ascend build checkout. No change is needed in the vLLM source. The CANN producer sizes its INT32 SAS output from the available core counts in blocks of 1024 words. The board reported 32 cube and 64 vector cores and published 1024 words. The upstream builder initially assumed 2048. The backport queries the producer and adapts the destination on a size change. QLI keeps 1024 words. Use `setup ... wheels` or `installed` only with a corresponding compatible Ascend build. For wheel installs, supply the trusted SHA-256 from the build of each pinned package as described in `setup_ascend950.sh --help`. The run manifest records the installed DSA source digest. A wheel with the backport represents the pinned revision plus this change.

`AFD_WORK` is mounted at `/work/afd`, the checkout at `/workspace/afd-plugin`, and the checkpoint at `/models/DeepSeek-V4-Flash`. Select a separate Docker daemon with `AFD_DOCKER_HOST`. Local Git mirrors, a pip wheelhouse and prebuilt wheels can be supplied to setup. On openEuler, source builds of DeepEP require GCC Toolset 14 with its runtime, elfutils-devel and elfutils-libelf-devel. Build and runtime proxy settings should exempt loopback and the site's serving and HCCL addresses.

## Run on an exclusive allocation

```bash
bash "$recipe/host_ascend950.sh" qualify
```

The host checks the selected dies for occupied PIDs. `qualify` runs preflight, a single-device numerical Attention probe, HCCL, four- and eight-rank BF16 roundtrips, then two independent model launches. The exact-answer case checks ten overlapping HTTP responses (19 through 28, each with `finish_reason=stop`), eight registered AFD_ASYNC ranks and four MXFP4 executors. Runs have separate directories under `$AFD_WORK/results` and retain per-process logs, `run.json`, `afd_async-runtime.json`, completions and the exit status. Check the `shutdown` record for forced worker termination as well as the cleanup verdict.

The reference fork's `all` run passed with this dependency patch, including Flash roundtrips at 1, 64 and 4096 rows. It reported six forcibly terminated Attention processes and two FFN shutdown warnings; the standalone model run reported graceful shutdown.
[Board report and patch provenance](https://github.com/GuangyuZhu04/afd-plugin/tree/a86faab99a4ba46537501b45d2131d79ff8b6d3f/docs/testing/ascend950_umdk_flash_v034_sas_fix_20261130)

On December 2, the source-built wheel from framework commit `6ba262ac2282b46bb1d8d0644429b4a60131e780`
(including transport `64633c1d`) passed the eight-device model case. Ten
overlapping requests returned 19Ã¢â‚¬â€œ28 with HTTP 200 and stop completions. Both
supplementary Chinese prompts returned CJK text without replacement characters.
Execution and cleanup passed. Shutdown forced two Attention processes.
This run predates the session refactor.
[Run record and responses](https://github.com/GuangyuZhu04/afd-plugin/tree/32ddd7630e396f3cdb6730436affd8bbc4248866/docs/testing/ascend950_pr676_677_e2e_20261202)

## Native MXFP4 and shutdown qualification

The model stage enables the board-only worker extension. Before serving, Attention
sends two deterministic 65-token batches at TP2 through the actual 4A4F connector,
one MoE layer per DP replica. Each TP pair contains 33 and 32 valid rows. The
FFN ranks execute the checkpoint weights loaded by the model. The reference
independently routes the unpadded rows by expert, runs the pinned native
MXFP4 quant method's two projection hooks, and accumulates router weights in FP32.
The fixture requires a mixed-layer slice and uneven expert counts. The host compares
each returned BF16 row, including a zero TP tail, with predeclared absolute and
relative tolerances of 1/64. The numerical report records the observed maximum
absolute error and the per-rank relative error with an absolute-tolerance floor.

After the ten concurrent responses, the harness requests its normal service
stop. Each of the eight rank processes must return from both DeepEP owner
destruction and HCCL group destruction and exit within the deployment's
termination grace period. Forced or abnormal shutdown fails qualification.
The process identity includes Linux start ticks to distinguish PID reuse.
Inspect the per-rank reports alongside the run record:

```bash
bash "$recipe/host_ascend950.sh" model
find "$AFD_WORK/results" \( -name shutdown-ranks.json -o -name mxfp4-numerics.json \) -print
```

The December 2 archive predates these two gates. It supplies neither a maximum
MXFP4 deviation nor a passing graceful-shutdown result.

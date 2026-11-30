# CANN 9.3：AFD + MegaFFN 真实三层精度验证入口

本配方启动完整的 vLLM 1A1F 服务。真实 DeepSeek-V4 前三层、每层 256 专家，
Packed MXFP4→MXFP8 精确展开，保留 E8M0 Scale，SwiGLU Limit=10。
**A/F 使用 Unix Socket 插桩（含 D2H/H2D）；F 的 DR/CS 使用 local-GM 测试节点。**
Attention、Router、权重加载、Quant、GMM 和 Persistent 执行均为真实实现。
这不是正式跨卡通信验收，也不是端到端性能基线。

## 系统架构与接入位置

```mermaid
flowchart TB
  HTTP[HTTP client] --> Scheduler[vLLM Scheduler / Attention ModelRunner V2]
  subgraph A[A 卡及 A Host]
    Scheduler --> Attention[Device Attention + Router]
    Attention --> DS[测试 DS: hidden / layer / TopK IDs / weights D2H]
    CR[测试 CR: 每路结果加权合并 / H2D] --> Scheduler
  end
  subgraph FH[F Host]
    Load[vLLM target / optional draft 权重加载] --> Convert[build_service_weights: FP4精确展开 / E8M0保留]
    Convert --> Bank[Layer-major WeightBank / layer目录]
    RX[Socket接收 / H2D发布local-GM输入] --> Epoch[AsyncNPUFFNModelRunner: submit_service]
    Bank --> Init[build_megaffn_service / Persistent启动一次]
    Init --> Epoch
    Return[读取每路结果 D2H / Socket返回]
  end
  DS -->|Unix Socket| RX
  Return -->|Unix Socket| CR
  subgraph FD[F Device: 常驻 pk_main]
    Poll[Poll / BatchSchedule] --> DR[local-GM DispatchRecv]
    DR --> Planner[AICPU RowTask / M16-N动态依赖]
    Planner --> Quant[MXFP8 Quant]
    Quant --> G1[GMM1 / SwiGLU Limit=10]
    G1 --> G2[GMM2] --> CS[local-GM CombineSend]
  end
  Epoch --> Poll
  CS --> Return
```

- `afd_plugin/v1/worker/npu/async_ffn_model_runner.py`：`build_megaffn_service()`
  收集 target/draft MoE 权重，建立一次 Service Graph；
  `execute_connector_driven_step()` 提交完整事务；不在图外重复 DR/CS。
- `tests/e2e/operators/vllm_service_mock.py`：只在显式测试插件中替换通信边界、
  local-GM owner 初始化和输入发布；真实 vLLM CLI、Worker、模型加载保持。
- MegaKernel `python/blockrt/models/mega_ffn/weight_loader.py`、`ffn_runtime.py`：
  权重转换/专家池及 Persistent 生命周期。跨 epoch 复用同一图和权重。
- 本配方仍由 Host 每事务调用 `submit_service()` 并等待完成，
  不宣称 Device 永久自主接单，不使用 TopK=1 伪路由。

## 配套版本

| 组件 | 已测版本 |
| --- | --- |
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，0.34.0 |
| vllm-ascend | `db4b2311e762ee3dbf69ad847f92e5898305975f` + 本目录 `vllm-ascend-qli-abi.patch` |
| AFD | 本 PR head；输入基线 `e6b523c3ff86022b8afe577f59cb90f36183f332` |
| MegaKernel | 配套 MR869 的 `dhq_afd_dr_cs` 分支；包含 `17e6c94fcf99291f38d771d978f5dddcfedab438` 及本次 Runtime/测试几何增量 |
| Python / PyTorch / torch-npu | 3.12.13 / 2.10.0+cpu / 2.10.0.post7 |
| CANN | 9.3.0_20261113161300；不得混入 9.2.1 二进制 |
| 硬件 / Runtime SoC | Ascend950PR / Ascend950PR_9579；构建 `SOC_VERSION=ascend950pr_9579` |
| 驱动 / 固件 | 25.7.rc1.9 / 9.0.0.109.221，未修改宿主机驱动 |

版本输入见 [versions.lock](versions.lock)。MR869：
https://open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel/merge_requests/869

同事需要同步 **两个 PR/MR head**，而不是只同步 AFD，也不要只取基线 commit。
仓库不包含模型权重、SDK、私有镜像、OPP 或编译产物，需使用有权限的匹配环境。

## 环境准备

在隔离的 Python 3.12 / CANN 9.3 容器内操作。先加载 SDK，
安装对应 PyTorch/torch-npu，再对上述 vLLM、Ascend、AFD checkout 做 editable 安装。
`pip install -e` 不会自动提供本配方需要的全部设备算子。

```bash
source "$CANN_ROOT/set_env.sh"
VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0 \
  pip install --no-deps --no-build-isolation -e "$VLLM_ROOT"
git -C "$ASCEND_ROOT" apply --check "$RECIPE_DIR/vllm-ascend-qli-abi.patch"
git -C "$ASCEND_ROOT" apply "$RECIPE_DIR/vllm-ascend-qli-abi.patch"
COMPILE_CUSTOM_KERNELS=0 SOC_VERSION=ascend950pr_9579 \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0 \
  pip install --no-deps --no-build-isolation -e "$ASCEND_ROOT"
pip install --no-deps --no-build-isolation -e "$AFD_ROOT"

# QLI 补丁修正 Torch 调用 ABI，必须重编译 C++ 扩展才能生效。
cmake -S "$ASCEND_ROOT" -B "$ASCEND_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="$CANN_ROOT" \
  -DPYTHON_EXECUTABLE="$(command -v python3)" \
  -DPYTHON_INCLUDE_PATH="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -DCMAKE_PREFIX_PATH="$(python3 -m pybind11 --cmakedir)" \
  -DTORCH_NPU_PATH="$(python3 -c 'import importlib.util; print(importlib.util.find_spec("torch_npu").submodule_search_locations[0])')" \
  -DCMAKE_INSTALL_PREFIX="$ASCEND_ROOT/vllm_ascend" \
  -DSOC_VERSION=ascend950pr_9579
cmake --build "$ASCEND_BUILD" --target vllm_ascend_C -j 6
cmake --install "$ASCEND_BUILD"

cd "$MEGAKERNEL_ROOT"
ENABLE_PLATFORM_A5=ON bash build.sh -p A5 --profile ffn-service --with-ffn-tests \
  -j 6 --cann "$CANN_ROOT" \
  --build-dir "$MK_BUILD" --output-dir "$MK_OUTPUT" \
  --test-output-dir "$MK_TEST_OUTPUT" --aicpu-overlay "$MK_AICPU"
```

AFD 的 NPU 扩展和 A5 OPP 按仓库构建流程使用同一 SDK 编译，
`AFD_CUST_OPAPI_LIB_PATH` 指向自己的 `libafd_cust_opapi.so`。
`ASCEND_CUSTOM_OPP_PATH` 和 `LD_LIBRARY_PATH` 必须加载与当前源码匹配的
`custom_transformer`。特别是 Compressor：SDK 同名 API 与私有 OPP 参数不同，
不能仅凭存在符号就混用。QLI、QLI Metadata、Compressor、CompressorMetadata、
HcPre/HcPost 及完整压缩 Attention 都需要匹配产物；不得关闭压缩绕过依赖。
可复用同一源码/SDK/torch ABI 已验证的包，不要求重复编译所有 Attention 算子。

`AFD_ENV_SH` 可指向管理员准备的私有环境脚本；脚本应设置 Python、SDK、
Ascend/AFD 扩展、OPP 路径，不能指向别人的环境。每次运行前核对实际 import：

```bash
python3 -c 'import vllm,vllm_ascend,afd_plugin; print(vllm.__file__,vllm_ascend.__file__,afd_plugin.__file__,sep="\n")'
```

## 准备真实前三层模型

```bash
# checkpoint 为你获授权访问的完整 DeepSeek-V4-Flash-0731 目录。
python3 "$RECIPE_DIR/prepare_model.py" "$CHECKPOINT" "$MODEL"
```

脚本只建立前三个 target 层的 config/index 视图和权重软链接，保留所有 `mtp.*`、
前三层及 draft 的压缩配置、Scale；DSpark target 引用改为缩短后的 0/1/2；不转换/修改源权重文件，不裁剪每层专家。
输出目录必须不存在。默认不开 DSpark，因此默认仅加载 target 三层专家。

## 启动脚本与新增测试选项

以下变量需在 A/F 两个终端一致设置；设备编号各自不同。路径使用绝对路径。

```bash
export MEGAKERNEL_ROOT=/your/megakernel
export MK_TEST_OUTPUT=/your/build/cann930/test-output
export MODEL=/your/models/deepseek-v4-three-layer
export AFD_ENV_SH=/your/private/env-cann930.sh
export AFD_SERVICE_MOCK_DIR=/tmp/mk-accuracy-001
export A_DEVICE=1 F_DEVICE=0
export DSPARK=0
# 可选：只用于精度采集；默认不落盘。大模型请求多时注意磁盘容量。
export AFD_SERVICE_CAPTURE_DIR=/your/accuracy/epochs

# 终端 F：真实 FFN Worker + Persistent Service Graph
bash "$RECIPE_DIR/ffn.sh" 2>&1 | tee /your/accuracy/ffn.log
# 终端 A：真实 Attention、Router、HTTP API
bash "$RECIPE_DIR/attention.sh" 2>&1 | tee /your/accuracy/attention.log
```

| 参数 | 用途 / 默认值 |
| --- | --- |
| `AFD_SERVICE_MOCK_DIR` | 必填，新的私有短目录；Socket、插件元数据及事件日志。不得复用正在运行的目录 |
| `MEGAFFN_TEST_LOCAL_EXPERTS` | common.sh 设置为 256；仅改变 local-GM 测试几何，原测试默认仍为 48 |
| `AFD_SERVICE_CAPTURE_DIR` | 可选，保存每 epoch 的输入、路由、逐路输出和 Limit；默认关闭 |
| `DSPARK` | 0 默认；两侧均设 1 时启用原生 DSpark，完整 draft 增加显存需求 |
| `A_DEVICE` / `F_DEVICE` | 必填，容器可见的逻辑设备号；先检查空卡 |
| `A_PORT` / `F_PORT` | 59311 / 59312；两个进程不能与已有服务端口冲突 |
| `A_MEMORY_FRACTION` / `F_MEMORY_FRACTION` | 0.15 / 0.70；需结合实际空闲显存，脚本不停止其他任务 |

JSON 中 `compute_gate_on_attention=true` 表示在 A 侧计算路由；
`dynamicQuant=1` 满足上游 CAM 配置校验，但 Socket 传输是 BF16，F 图内执行 Quant；
`ffn_mega_moe=false` 不启动旧 MegaMoE executor，本测试插件显式建立 MegaFFN Service Graph。
这些并不代表正式 DS/CR 通信已启用。默认 Eager、DBO OFF、无 PD Proxy。
协议使用 pickle，仅限同用户可信测试进程，`umask 077` 保护运行目录。

## 请求、结果及精度采集

```bash
curl --noproxy '*' -f http://127.0.0.1:59311/health
curl --noproxy '*' -f http://127.0.0.1:59312/health
curl --noproxy '*' --max-time 300 http://127.0.0.1:59311/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"afd-service-mock-3layer","prompt":[42,42,42,42,42,42,42,42],"max_tokens":8,"min_tokens":8,"ignore_eos":true,"temperature":0,"stream":false}'
python3 "$RECIPE_DIR/verify_http.py" --output /your/accuracy/http-result.json
```

`events.jsonl` 含层号、token 数、FP4/FP8 布局、epoch 和生命周期。
精度采集 `epoch-*.pt` 用 `torch.load(path, weights_only=True)` 读取：

```python
sample = torch.load(path, weights_only=True)
x = sample["request"]["x"]                  # BF16 [M,H]
ids = sample["request"]["ids"]              # 当前模型层内 TopK IDs [M,K]
route_weights = sample["request"]["weights"]
routes = sample["routes"]                  # BF16 [M,K,H]，未加路由权重
actual = (routes.float() * route_weights.float().unsqueeze(-1)).sum(1)
```

参考计算需要从相同 checkpoint 选 `request.layer` 对应的真实专家权重，
保留 E8M0 并使用同一 Limit=10，逐路/加权后分别比较。不能把 HTTP 成功当成精度达标。
本 PR 提供输入/输出采集，不擅自规定精度团队的容差，不在推理热路径做 oracle。
结束时对自己的 A/F 发送 Ctrl-C；必须独立检查 F `ffn_shutdown` 的
`stop_verified=true`。当前 A EngineCore 的信号处理仍有已知退出问题，不能只看 API 退出码。

## 2026-11-30 实测证据与边界

下表来自原始实验目录；本次参数化配方另行做语法、模型视图和单测检查，
不把整理代码声称为重新完整实卡验收。

| 场景 | 结果 |
| --- | --- |
| 真实三层 1A1F | 3 个 HTTP 200；Prefill+Decode，78 epochs，层0/1/2各26；Persistent 1/78/1，Stop verified |
| DBO OFF/ON | 同输入输出 token IDs 一致；ON 实际32个双非空microbatch step；Device保守判定38对Attention/GMM交叠，OFF为0 |
| 3 target + 3 draft DSpark | 5×24 tokens HTTP 200，711 epochs；115轮校验575个draft token全部拒绝，接受/部分接受/bonus未覆盖 |
| DSpark KV | 48次逻辑更新、46次拒绝回退，符合 before+query-rejected |

DBO 的 profiling 专用插桩不属于本默认精度配方，不以此宣称正式通信性能收益。
尚未验收正式跨卡 DR/CS、ACLGraph、多 F EP、DSpark接受分支以及 A 的完整优雅退出。
`halResMap` 编号修复目前仅验证单 F 映射，多卡编号语义需 Runtime reviewer 确认。

提交整理验证：AFD 相关 CPU 单测 136 passed；MegaKernel 权重/Limit 单测 5 passed；
模型 config/index 与历史实测视图一致，256专家 fixture payload/control SHA256一致；
Shell/Python语法及 git diff --check 通过。完整 pre-commit 未完成：
容器下载 hook 依赖时遇到代理证书链错误，未关闭 TLS 校验绕过。

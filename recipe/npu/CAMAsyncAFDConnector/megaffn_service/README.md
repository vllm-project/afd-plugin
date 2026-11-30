# MegaFFN Service Graph：三层 1A1F 插桩验证

本例通过完整的 `vllm serve` 启动 A/F，验证多层 WeightBank 与
Persistent Service Graph。A/F 之间使用同机 Unix socket（含 D2H/H2D），
F 内 DR/CS 使用 MegaKernel 自带 local-GM 测试节点；Quant、GMM 和
AICPU 调度是真实 Device 执行。不能将此例视为正式跨卡通信验收或性能基线。

## 源码与环境

| 组件 | 本次验证基线 |
| --- | --- |
| 硬件 | Ascend950PR，两张可用物理卡，单机同容器 |
| Python / PyTorch / torch-npu | 3.11 / 2.10.0 / 2.10.0.post7 |
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，0.34.0 |
| vllm-ascend | `7dcdb690caf879a17ab07382880d5773f5202e20` + 本次 CANN 兼容修复 |
| AFD | 当前上游 main + 本 PR；历史实卡记录基线见下文 |
| MegaKernel | `313df1fb6e7628fc984725978a2eb1dc2b26919e` + MXFP4 展开 / SwiGLU Limit 修改 |
| CANN | 私有安装的 9.2.1，相关扩展与自定义算子均使用该版本重编译 |
| 模型 | 本目录 config，三层 DeepSeek V4 dummy BF16，48 experts、TopK 6 |

当前 vllm-ascend A5 镜像另使用 CANN `9.3.0_20261113161300`；
这里记录的是实测 9.2.1 组合，不代表上游所有功能在 9.2.1 上均已验证。
不要混用旧 SDK 构建的扩展/算子；不需要修改宿主机驱动。

在私有容器/虚拟环境中准备依赖后，安装源码：

```bash
source "$CANN_ROOT/set_env.sh"
python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0+g62d4bc3c \
  pip install --no-deps --no-build-isolation -e "$VLLM_ROOT"
# Python 安装与原生扩展编译分开；下面这条不会生成设备算子。
COMPILE_CUSTOM_KERNELS=0 SOC_VERSION=ascend950 \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0.dev0+g7dcdb690 \
  pip install --no-deps --no-build-isolation -e "$ASCEND_ROOT"
pip install --no-deps --no-build-isolation -e "$AFD_ROOT"
```

按 vllm-ascend 的构建说明编译 C++ 扩展和本模型使用的
`moe_gating_top_k_hash,hc_pre,hc_post,inplace_partial_rotary_mul` 自定义算子，
将生成包安装到私有目录，`CUSTOM_OPP` 指向其 `vendors/custom_transformer`。
只执行上述 editable 安装不够。可复用同一 SDK / torch-npu / 源码版本构建的包。

本次 C++ 扩展构建方式如下，路径由当前 Python 环境获取，安装目标为自己的
vllm-ascend checkout（不要指向其他人的源码）：

```bash
cmake -S "$ASCEND_ROOT" -B "$ASCEND_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="$CANN_ROOT" \
  -DPYTHON_EXECUTABLE="$(command -v python)" \
  -DPYTHON_INCLUDE_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -DCMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)" \
  -DSOC_VERSION=ascend950pr_957b \
  -DTORCH_NPU_PATH="$(python -c 'import torch_npu; print(torch_npu.__path__[0])')" \
  -DCMAKE_INSTALL_PREFIX="$ASCEND_ROOT/vllm_ascend"
cmake --build "$ASCEND_BUILD" --parallel 16
cmake --install "$ASCEND_BUILD"

# 使用独立 csrc 副本，不覆盖他人的 build 目录。
cp -a "$ASCEND_ROOT/csrc" "$OPS_SOURCE"
cd "$OPS_SOURCE"
export USE_NINJA=OFF
cmake -S . -B build -UAICPU_CUST_OBJ_TARGETS \
  -DASCEND_COMPUTE_UNIT=ascend950 \
  -DASCEND_OP_NAME=moe_gating_top_k_hash,hc_pre,hc_post,inplace_partial_rotary_mul \
  -DASCEND_PROTOBUF_SHARED_INCLUDE="$PROTOBUF_SOURCE/src" \
  -DASCEND_PROTOC="$PROTOBUF_BUILD"
bash build.sh --pkg \
  --ops=moe_gating_top_k_hash,hc_pre,hc_post,inplace_partial_rotary_mul \
  --soc=ascend950 -j 16
```

`PROTOBUF_SOURCE` 与 `PROTOBUF_BUILD` 是依照该仓库 csrc 构建依赖生成的
ascend_protobuf 源码和构建目录，必须提前准备；上述参数用于复用已有依赖。
安装生成的 `.run` 包时使用该包 `--help` 中的自定义安装路径选项，
不要覆盖系统 OPP。此前实测包 SHA256：
`81f732f3e36b28ef3b197b7d8790928df1dd109d4f1a2dbf375acbc1d07d47bd`。

MegaKernel 使用现有测试构建流程，不修改通信内核：

```bash
cd "$MEGAKERNEL_ROOT"
ENABLE_PLATFORM_A5=ON bash build.sh -p A5 --profile ffn-service --with-ffn-tests \
  -j 16 --cann "$CANN_ROOT" \
  --build-dir "$MK_BUILD" --output-dir "$MK_OUTPUT" \
  --test-output-dir "$MK_TEST_OUTPUT" --aicpu-overlay "$MK_AICPU"
```

## 启动与请求

在两个终端设置相同的路径（使用各自环境的绝对路径）：

```bash
export VENV=/your/private/venv
export CANN_ROOT=/your/private/cann-9.2.1
export MEGAKERNEL_ROOT=/your/megakernel
export MK_TEST_OUTPUT=/your/mk-test-output
export CUSTOM_OPP=/your/ops/vendors/custom_transformer
export TOKENIZER=/your/local/tokenizer
export AFD_SERVICE_MOCK_DIR=/tmp/afd-mk-1a1f
export A_DEVICE=1 F_DEVICE=2  # 先检查占用，改成自己的两张卡
```

`TOKENIZER` 使用本地 MiniCPM5-1B tokenizer 的实测配置；本例发送 token ID，
不验证自然语言输出质量。保持运行目录私有（`umask 077`），测试协议含 pickle，
只允许可信的同用户进程连接。两个脚本需要相同运行目录，路径不要过长。

```bash
# 终端一：FFN。终端二：Attention。两侧均可启动后等待对方。
bash ffn.sh
bash attention.sh

curl --noproxy '*' -f http://127.0.0.1:59061/health
curl --noproxy '*' -f http://127.0.0.1:59062/health
curl --noproxy '*' --max-time 300 http://127.0.0.1:59061/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"afd-service-mock-3layer","prompt":[42,42,42,42,42,42,42],"max_tokens":4,"min_tokens":4,"ignore_eos":true,"temperature":0,"stream":false}'
```

这里只启动 1A1F，无 PD Proxy。用 Ctrl-C 分别结束自己的服务，检查 F 日志的
`stop_verified`；不要仅以 HTTP 成功判断资源已正常释放。
三个 shell 文件职责：`common.sh` 配置环境及显式测试插件，`attention.sh`
启动 A，`ffn.sh` 启动 F。默认不开 DBO、DSpark、ACLGraph。

脚本的 `dynamicQuant=1` 遵循上游 Async CAM 配置校验；本测试插件替换了
DS/CR，socket 实际传输 BF16，F 在服务图内部 Quant，不调用上游 INT8 通信算子。

## 当前架构

```mermaid
flowchart LR
  client[HTTP client] --> api[vLLM API / Scheduler]
  subgraph AH[A Host]
    api --> ar[Attention ModelRunner]
    ar --> ds[Mock DS: hidden / layer / TopK D2H]
    cr[Mock CR: oracle / weighted combine / H2D] --> ar
  end
  subgraph AD[A Device]
    attn[Attention + Router]
  end
  ar --> attn --> ds
  subgraph FH[F Host]
    rx[Socket receive / H2D fixture publication]
    run[Async FFN ModelRunner / submit_service]
    tx[Read test output / D2H / socket send]
    load[Load target and optional draft experts]
    bank[Convert weights / layer-major WeightBank]
    load --> bank --> run
    rx --> run --> tx
  end
  ds -->|Unix socket| rx
  tx -->|Unix socket| cr
  subgraph FD[F Device: persistent pk_main]
    poll[Poll / Schedule] --> dr[local-GM DispatchRecv]
    dr --> plan[AICPU RowTask / M16-N dependencies]
    plan --> quant[MXFP8 Quant] --> g1[GMM1 + SwiGLU limit]
    g1 --> g2[GMM2] --> cs[local-GM CombineSend]
  end
  run --> poll
  cs --> tx
```

Persistent 表示同一个 Device Kernel、图和 WeightBank 跨 epoch 复用；
当前每轮仍由 Host 调用 `submit_service()` 并等待完成，不是永久自主接单循环。
正式 DR/CS 交付后需要替换测试通信节点和发布/返回边界，不能直接移除测试插件
就声称本例已完成真实通信。

## 已有验证结果与限制

2026-11-30 在清理 PR #628 增量之前（AFD 基线 `718423395dfa6716279aaf23520b59fd81725044`）的实验：16/64/7 输入 tokens，各生成 4 tokens，三个请求
HTTP 200；包含 warmup 的 42 个 FFN 事务全部返回，每层 14 次。
独立参考计算最大 relative L2 为 0.000235949715715833。
Persistent start/submit/stop = 1/42/1，F 侧 stop_verified=true，未出现 507035。
Oracle 会显著增加耗时，不能使用这些延迟推断性能。

F 正常退出；A 在退出时出现 torch-npu npugraph_ex / static_kernel 的
signal-handler 重入异常。推理通过与完整服务退出要分开评价。
本次文档整理仅重新执行语法/单元检查，没有再次启动实卡实验；
新 SDK 组合尚未重新验收 DSpark、PD、DBO 或正式跨卡通信。

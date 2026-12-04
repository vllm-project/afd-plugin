# Experimental Harness：CANN 9.3 AFD + MegaFFN 真实三层精度验证

> **仅用于实验验证，不是正式 CAM 跨卡通信验收或生产通信性能基线。**
> A/F 使用 Unix Socket 插桩（含 D2H/H2D）；F 侧 DR/CS 使用 local-GM 测试节点。
> 正式 `CAMAsyncAFDConnector` 尚未实现 MegaFFN Binding，不使用测试绑定时，
> 显式启用 MegaFFN 会在启动协商中报错，不会回退到 Native。

在上述测试传输下，vLLM Server（Serve）和独立 FaaS 两条测试路径均已跑通。
它们验证了真实 DeepSeek-V4 前三层（每层 256 专家）的 MXFP4 权重加载及 NPU 模型计算：
vLLM 模型加载与专家权重转换、MegaFFN WeightBank、Persistent Service Graph，以及
Attention、Router、Quant、GMM 均为真实实现。Packed MXFP4→MXFP8 精确展开，
保留 E8M0 Scale，SwiGLU Limit=10。
**HTTP 200 只证明请求成功返回，不等同于数值精度验收；精度需按下文独立比对。**

## 系统架构与接入位置

装配链：**Loaded Model → 权重导出（Native: QuantizedExpertWeights /
MegaFFN: ExpertWeightBundle）→ FFNComputeBackend 工厂 →
Native / MegaFFN 后端 → MegaFfnRunner → WeightBank → Persistent**。

```mermaid
flowchart TB
  HTTP[HTTP client] --> Scheduler[vLLM Scheduler / Attention ModelRunner V2]
  subgraph A[A 卡及 A Host]
    Scheduler --> Attention[Device Attention + Router]
    Attention --> DS[测试 DS: hidden / layer / TopK IDs / weights D2H]
    CR[测试 CR: 每路结果加权合并 / H2D] --> Scheduler
  end
  subgraph FH[F Host]
    Load[Loaded Model: vLLM target / optional draft 权重加载]
    Load --> Bundle["权重导出 / 校验 (Native: QuantizedExpertWeights / MegaFFN: ExpertWeightBundle)"]
    Bundle --> Factory["FFNComputeBackend 工厂 (ffn_compute_backend=native / mega_ffn)"]
    Factory --> Native[Native 后端: Layered/MC2 GMM]
    Factory --> Mega[MegaFFNServiceBackend: 绑定 / build_service_weights]
    Mega --> Runner[MegaFfnRunner]
    Runner --> Bank[ServiceWeightBank / layer目录]
    Runner --> Persist[Persistent 服务图: 启动一次]
    RX[Socket接收 / H2D发布local-GM输入] --> Epoch[AsyncNPUFFNModelRunner: submit_service]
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
  Bank --> Poll
  Persist --> Poll
  Epoch --> Poll
  CS --> Return
```

- `afd_plugin/v1/worker/npu/ffn_compute_backend.py`：`FFNComputeBackend` 工厂。
  两个后端共享同一 Backend 接口（构建 / 事务执行 / 生命周期），但权重格式不强行
  统一：Native 后端消费 `QuantizedExpertWeights`（动态量化 W4A8/W8A8，
  `get_quantized_expert_weights()`），MegaFFN 后端消费 `ExpertWeightBundle`
  （BF16 / MXFP4_E8M0，`get_expert_weight_bundles()`），各自用自己的算子换算，
  Runner 不持有按后端分支的代码。
- `afd_plugin/v1/worker/npu/async_ffn_model_runner.py`：MegaFFN 后端构建发生在
  `initialize_afd_connector()` 的启动协商 try 内、正式 Connector 初始化之前；
  A/F 均进入 Store rendezvous 后，构建失败通过 `FFNGraphPlan.executor_error`
  传给 A 侧，双方在创建 HCCL 进程组前退出；失败时保留已建资源用于诊断。
  `execute_connector_driven_step()` 提交完整事务；不在图外重复 DR/CS。
- vLLM Serve 走同一条共享装配链：`ffn_compute_backend` 同时覆盖 native 与
  mega_ffn；FaaS 独立约束（见下），不与 Serve 共享准入结论。
- **正式 CAM MegaFFN Binding 未实现**：MegaFFN 后端要求 Connector 提供
  `MegaFFNServiceBinding`，当前正式连接器尚未提供该绑定；本配方的绑定由
  `afd_service_mock` 测试连接器给出。正式跨卡 DR/CS 验收依赖其落地。
- `tests/e2e/operators/vllm_service_mock.py`：测试插件只做 Socket/local-GM
  通信绑定、输入发布与结果回读；计算后端选择、构建、生命周期全部沿用
  正式 Runner 与 Backend 装配，插件不再决定计算后端。
- MegaKernel `python/blockrt/models/mega_ffn/weight_loader.py`、`ffn_runtime.py`：
  权重转换/专家池及 Persistent 生命周期。跨 epoch 复用同一图和权重。
- FaaS 边界：`afd_plugin/ffn_faas/platforms/npu/model.py` 复用同一 bundle
  生产者导出已加载专家，但 ModelSlim V4 为 W4A8 动态量化布局，生产者
  显式拒绝并报格式错误，因此 ModelSlim V4 FaaS 仍使用 native layered 执行器。
  本配方跑通的是独立 FaaS 的 MXFP4/E8M0 + MegaFFN 测试路径，不代表 FaaS W4A8
  已支持 MegaFFN。
- 本配方仍由 Host 每事务调用 `submit_service()` 并等待完成，
  不宣称 Device 永久自主接单，不使用 TopK=1 伪路由。
  实卡回归均使用 Socket/local-GM 插桩，不属于正式跨卡通信验收。

## 配套版本

| 组件 | 已测版本 |
| --- | --- |
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，0.34.0 |
| vllm-ascend | `db4b2311e762ee3dbf69ad847f92e5898305975f` + PR 说明中的 QLI ABI 修复 |
| AFD | 本 PR head；输入基线 `e6b523c3ff86022b8afe577f59cb90f36183f332` |
| MegaKernel | 配套 MR869 的 `dhq_afd_dr_cs` 分支；包含 `17e6c94fcf99291f38d771d978f5dddcfedab438` 及按实际专家数初始化测试几何的增量 |
| Python / PyTorch / torch-npu | 3.12.13 / 2.10.0+cpu / 2.10.0.post7 |
| CANN | 9.3.0_20261113161300；不得混入 9.2.1 二进制 |
| 硬件 / Runtime SoC | Ascend950PR / Ascend950PR_9579；构建 `SOC_VERSION=ascend950pr_9579` |
| 驱动 / 固件 | 25.7.rc1.9 / 9.0.0.109.221，未修改宿主机驱动 |

版本输入见 [versions.lock](versions.lock)。MR869：
https://open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel/merge_requests/869

同事需要同步 **两个 PR/MR head**，而不是只同步 AFD，也不要只取基线 commit。
仓库不包含模型权重、SDK、私有镜像、OPP 或编译产物，需使用有权限的匹配环境。

## 后端选择与实验启动

```json
{
  "ffn_compute_backend": "mega_ffn",
  "mega_ffn_execution_mode": "persistent"
}
```

这两个字段位于 `additional_config.afd`，默认计算后端为 `native`。
当前只支持 MegaFFN Persistent，要求 async CAM、A 侧路由和 Eager。
权重加载、后端构建与生命周期由正式 Runner 经 `FFNComputeBackend` 工厂管理，
构建在启动协商内完成；显式 `afd_service_mock` 测试插件
仅提供 Socket/local-GM 通信绑定与测试观测，不再决定计算后端。
未提供 MegaFFN 通信绑定时直接报错，不自动回退到原生 FFN。
local-GM 插桩目前仅支持 MegaFFN；不能据此宣称原生后端已通过同一插桩验证。

启动脚本与 QLI ABI 补丁不作为仓库源码提交；环境配置、完整脚本及补丁见
[PR #671 说明](https://github.com/vllm-project/afd-plugin/pull/671)。
测试几何的本卡专家数由正式 Runner 从已加载的单层权重推导并传给通信绑定，
不需要 `MEGAFFN_TEST_LOCAL_EXPERTS` 环境变量。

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

提交整理验证：AFD 相关 CPU 单测 136 passed；MegaKernel 权重/Limit 单测 5 passed；
模型 config/index 与历史实测视图一致，256专家 fixture payload/control SHA256一致；
Shell/Python语法及 git diff --check 通过。完整 pre-commit 未完成：
容器下载 hook 依赖时遇到代理证书链错误，未关闭 TLS 校验绕过。

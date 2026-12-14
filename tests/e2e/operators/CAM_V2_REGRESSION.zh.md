# CAM operator V2 · AFDPlugin 功能回归

适用于 Ascend 950 的异步 AFD 通信、分层计算和 DeepSeek-V4-Flash 接入。通信包、计算包、框架对应 #729、#736、#730。完整回归使用三个变更的组合树。单独验收通信包时先跑 `--only communication` 和 `--only layout`，单独验收框架时跑对应的启动及会话测试。`--only unit` 还会收集计算包的 12 项用例，需使用组合树。

## 每次怎么选用例

在仓库根目录运行以下命令。第一条只打印任务，多个修改范围取并集。第二条执行无卡检查，不会初始化 NPU。第三条只生成将来的 torchrun 命令，参数经实际解析器校验。四卡先于八卡，每轮使用独立的 session 和输出目录。

```bash
t=tests/e2e/operators
python3 -B "$t/cam_v2_plan.py" comm capacity
python3 -B "$t/cam_v2_regression.py"
python3 -B "$t/cam_v2_device_plan.py" --extension "$CAM_V2_EXTENSION" --session "$RUN_ID"
```

- 每次改源码先做 A01–A05。依赖 Linux、C++17、pytest、NumPy、setuptools、PyYAML、packaging、CPU Torch 以及项目固定的 vLLM。可分机执行 `--only communication`、`--only layout` 和 `--only unit`。缺少依赖或平台不符产生 skip 时，unit 默认退出 2，`--allow-skips` 只用于诊断。不能用 `python -O`。
- 接口检查提取两版共 8 个 C++ 注册声明，用 Torch 解析并在独立测试命名空间注册。以 `cam_v2_schemas.json` 为基准，检查参数、默认值、写入和返回别名。只有评审通过的接口变更才可改基准。真实扩展加载另计 A06。
- A03 保留原 11 组，另跑 4 组普通窗 BF16、FP8 和 scale 参考。A04 从同目录加载三个测试辅助模块，按 H4096/K6/E256、逐专家 32 行对齐。大窗测试的固定预算为 235936，取均衡行数 196608 的 1.2 倍向上对齐。历史主机切轮和双槽只做兼容回归，不能据此宣称紧凑 PA 单次支持超过 32768 token。
- A05 通过真实会话的协商签名检查轮长、可配容量倍数、最小 192 行和后端行数裁剪。`AFD_CAM_V2_A5_PA_COMPUTE_CAPACITY_FACTOR` 支持有限值 [1, topk]，默认 1.2，与 `AFD_CAM_V2_A5_PA_QALLOC` 互斥。多窗代表每个在途 DA 微批占用独立索引，只有该索引退役后才能再用。
- A09 的 `--weighted-pa` 给每个源 4 个 token，身份专家和独立 FP32 乘权再转 BF16。按来源、token、原 k 校验 DR 行、组表、权重和 padding，再核 CR。八卡顺序样例的 F0、F1、F2 分别提供 2²⁵、1、−2²⁵，按最后有效 k 排列求和得到 1，按 rank 则得到 0。另一个样例应得 BF16 0x3f81。无卡只验参考、合成行和反例。
- X03 有效专家重复的处理仍需确定。单条记录含重复 ID 与另加一条正常记录要成对测。每专家计数不能独自决定逐 token 的 ID 合法性。非法输入不直接送入普通多卡回归。
- 只改纯版调度时用已有对端做 X01 回放，禁止要求调度顺序相同。改共享协议必须同时触发对端相应范围，带上两份源码树、装载标识和同一输入摘要。

## 上卡前后

四卡按 2A2F，八卡按 4A4F。四主入口用 `afd_async_op_lib` 下的 `afd_async_{dispatch_send,dispatch_recv,combine_send,combine_recv}_arch35_v2`。两版同安装分进程验证可继续使用 `cam_v1_v2_performance.py` 里的正确性逻辑，功能验收不以性能值判定。角色窗的每组均需实际 Layer 1、所有 rank 的 `role_windows_pass`、输出校验和零退出。混部脚本按角色顺序走各路径，不能替代并发实模。队列还要用 `native_afd_two_executions.py` 检查真实快照。

```bash
# 仅获得机时且准备好带 MX 的 wheel 和 OPP 后执行
SOC_VERSION=950 AFD_RUN_ASCEND_OP_RUNTIME=1 AFD_CANN_MX_SRC="$MX_SOURCE" \
  python3 -m pytest -q -rs tests/npu/test_gmm_layered_a5_quant.py
```

A16 必须 12 项全过。收集成功、平台跳过、旧树回执都不能记为本次通过。Flash 复用 `tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py` 的模型测试框架，按下表另取 V2 路径和实际层号证明。

## 修改范围与必跑项

命令按下表取并集。表中列的是要求，不代表已经通过。每次变更要记录源码版本、各组输入、状态、证据位置及退出码。所有涉及设备的项单独排队，缺设备或缺实际配置记待验。修改共享字段时在两仓分别运行同名范围。如改动跨多个范围，不能只挑其中最轻的一组。

| 类型 | 范围 | 触发点 | 本侧必跑 | 说明 |
|---|---|---|---|---|
| scope | pure | 纯版共用主机检查 | A01 A02 A03 A04 A05 | 每次修改纯版源码或构建。含分轮与复窗辅助脚本。 |
| scope | comm | 纯版通信入口或内核 | A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 | 主四入口固定回归。仅架构无关的纯接线调整可以按对应行选集。 |
| scope | flash | 纯版框架或 Flash 执行链 | A01 A02 A03 A04 A05 A07 A19 | 包括会话、流、层选择、启动和接收生命周期。 |
| scope | gmm | A5 选层计算 | A01 A02 A03 A04 A05 A16 A19 A20 | 单独 #736 先做 12 项。发布候选再配固定 #729、#730 做纯版实模。 |
| scope | protocol | 共享协议、owner 或寻址 | A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 A11 A12 A13 A14 A15 A19 X01 X02 X03 | 先四卡，再八卡，两条链路同输入复核。若改 DA 窗数或 DP 布局，叠加对应专项。 |
| scope | group | 纯版 DA 直出组表 | A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 A14 A16 A17 A19 A20 | 只改纯 DA 的 Torch、tiling 和会话时不重测 MK。若修改 MK 引用的共享头再叠加共享项。 |
| scope | capacity | PA 容量、分轮、续片 | A01 A02 A03 A04 A05 A07 A08 A12 A13 A15 A19 X02 | 共享预算或协议影响两边，需验证单源和耦合模式。 |
| scope | da | DA 多窗、DBO、逐窗代际 | A01 A02 A03 A04 A05 A07 A08 A10 A11 A14 A15 A19 A21 X01 | 同源、不同源，单窗、双窗、三窗和窗数协商。 |
| scope | dp | 独立 DP 与 KV | A01 A02 A03 A04 A05 A07 A08 A12 A19 A22 X01 | 先解耦 DBO。声称 DP2 叠加多窗时必须把两个专项组合再跑。 |
| scope | poll | 仅纯版参考 Scheduler | A01 A02 A03 A04 A05 A07 A08 A10 A11 A14 A19 A23 X01 | 原 MQ 不改。用现有快照与相同选择集合比对，不要求两边同一时刻调度。 |
| scope | fmt | 紧凑窗 FP8 通信 | A01 A02 A03 A04 A05 A06 A07 A08 A09 A10 A11 A12 A13 A14 A15 A16 A18 A19 A20 X01 X02 | 保留旧窗回归。PA、DA、模型用例分别验收 BF16 和 MXFP8，另验格式错配被拒绝。 |

## 用例与通过条件

X01–X03 在两侧共用编号。X02、X03 的主机部分是前置检查，最终仍须取得设备结果。须分别标明正式实现、测试插桩与未覆盖项。

| 类型 | 编号 | 环境 | 用例 | 输入与步骤 | 通过条件 |
|---|---|---|---|---|---|
| case | A01 | 无卡 | 包与现有接口 | #729、#730、#736 单独及组合按实际依赖收集测试。检查 V1 默认选择、V2 四主入口、A3/A5 目录与分层计算名。 | 校验公开 schema、默认值、变更张量和 alias。旧环境关闭 V2 仍能走原路径。记录实际基线，主机检查不能替代安装后加载。 |
| case | A02 | 无卡 | Connector 与启动协商 | 复用拓扑、启动、DBO、选层、服务生命周期测试。覆盖角色、人数、窗数不一致、层表、失败广播和停止。 | 合法配置通过，非法配置在分配或派发前明确失败。测试消息与结果，不靠 Python 源码字符串判定。 |
| case | A03 | 无卡 | 已有通信 CPU 自检 | 角色窗 1 组，加 4、8 卡各做 DA ready / capacity / empty，PA 通信轮次和 Dispatch 默认回放，共 11 组。 | 每组 RC0，核对字节、路由和轮次计算。旧长输入只作规划参考，不能给新算子记 64K 支持。 |
| case | A04 | 无卡 | 历史脚本完整性 | 从干净安装收集测试，检查导入、参数分支和配置。执行分片与复窗用例，不允许依赖个人实验源码。 | 两个历史入口可独立加载，旧配置方法由测试专用预算替代。四个分片场景在两种拓扑和双向记录顺序上均通过，复窗按独立代际核对。 |
| case | A05 | 无卡 | 分轮容量与路由边界 | PA 轮长 1、128、512、32768 及非法 0、32769。倍数覆盖 1、1.2、K、越界、NaN 与绝对值冲突。 | 非法值在分配前拒绝。按每事务最大来源数、逐专家对齐和后端裁剪复算，启动协商值一致。 |
| case | A06 | 4 卡 | V1/V2 共存与四入口 | 装载实际 wheel 和 OPP，在同一安装环境分进程运行 V1 默认和 V2，记录版本和四个入口的实际 provider。 | V1 与自身参考一致，V2 与自身参考一致。确认无错绑和静默降级。复用已有样本及校验逻辑，不要求两版逐位相等。 |
| case | A07 | 4 卡 | 2A2F 主通信冒烟 | 1PA+1DA+2F。BF16 紧凑窗，显式选择时间戳 Poll 和设备参考 Scheduler。PA 257/128/512，第二微批 33，DA 两窗。 | 首批 PA 三个通信轮，检查实际触发计算切片的 F。第二批复用同窗且不串代。DA 反序退休和再用通过，所有 A 输出正确、peer 容量和数字 Layer 1 正确、4 rank 干净退出。 |
| case | A08 | 8 卡 | 4A4F 通信与三窗 | 2PA+2DA+4F，紧凑窗、参考 Scheduler、DA 三个固定窗。使用既有混部脚本，先发完三个索引后再回收。 | 确认 rank 与源掩码、三个独立地址、逆序退役与代际。脚本按角色走用例，不据此声明 PA/DA 自然并发或三窗同批。 |
| case | A09 | 4/8 卡 | 非单位权重与归并顺序 | 复用已有普通窗的路由、展开和回程参考，移入紧凑窗。加入非单位正负权重，同一 F 多专家、-1、至少三张 F 贡献和 last-k 与 rank 顺序不同的输入。 | 逐段核映射、有效行、padding、原始权重与乘权恰好一次。独立参考要按原 k、逐路舍入、本 F 归并、最后有效 k 顺序计算，身份搬运用例不能代替。 |
| case | A10 | 4/8 卡 | 固定代际异常与空事务 | 零有效路由、空源、必需源晚到、完整 64 位代际、错误窗、旧票据、重复退休、不同层。 | 零路由能结束。未准入不能物化或提前确认，拒绝时输出和有效状态不被旧值污染。错误注入先在无卡或隔离 fixture 做，不让其他 rank 永久等待。 |
| case | A11 | 4/8 卡 | 两种拓扑各五组通信 | 分别跑混部三窗、全 DA 单窗、全 DA 双窗、零路由、全 PA。全部显式开启 --reference-scheduler，零路由走固定 DA 分支。 | 十组逐 rank 核正确性、地址范围、owner 和退出。可复用 A08 同版同参数结果，不重复占卡。全 PA 或全 DA 只覆盖本组通信。 |
| case | A12 | 4/8 卡 | PA 第一层与不同来源 | PA 0、1、127、128、129、32767、32768，超限 32769 必须拒绝。加 129/93 不等长及尾轮、两微批，覆盖耦合 TP 与独立 DP。 | A 每层每微批一次 DS、一次 CR，末轮等必要 F，晚源不拖无关 DP，微批代际用预留跨度。0 输入单独核协议，不能让脚本跳过后记通过。 |
| case | A13 | 4/8 卡 | PA 第二层切片 | 均衡整片、刚好装满、热点超限、最小完整 token、跨轮复窗。复用 129/93、128、Q=1024 构造并固定路由。 | 同一 token 在同一 F 的有效 k 不分开，切点允许跨 F 不同。核计数、游标、末片确认、逐 k 与回程。测试的轮片数由该输入的独立参考给出。 |
| case | A14 | 4/8 卡 | DA 每微批独立窗口 | 每源 1、2、3 窗，每窗 0、1、511、512，513 拒绝。跨源同层、不同层、容量不足整批递延。单独检查只差高 32 位的代际。 | stage_idx 一对一寻址，DA 不分轮，不能覆盖未退役索引。每成员用自己的代际，另一窗在途时能安全再次提交已退休的索引。三窗同时在途不要求三窗合成一批。 |
| case | A15 | 4/8 卡 | HBM 注册与队列隔离 | 对混部及全 PA/DA 分别复算 owner 数、每窗 stride、peer 表、角色队列与最后可访问字节，设置尾部哨兵。 | BF16 混部八卡双窗每卡 PA 1040、DA 60、F 574 MiB。跨端取对端 stride，未激活角色不申请，PA/DA 在途队列不互写。只统计注册区。 |
| case | A16 | 单卡 | A5 设备选层与图回放 | #736 四个变体 mxa8w4、mxfp4、mxfp8_e4m3、mxfp8_e5m2。每种各验 W13、W2 及图回放，共 12 项。 | 精度相对独立 CANN 路径。层 0→1→0，counts 与 offsets、空专家、动态分组。回放对照相同输入的 eager，检查数值、scale、位表示。 |
| case | A17 | 4/8 卡 | DA 直接输出 group_list | 复用已留存候选的校验思路。空专家、31/32/33、跨窗、容量边界、非法 dtype、重叠地址与旧代际。 | 核实调用确实传入组表，逐项与独立计数、旧路径一致，保留 None 兼容调用。 |
| case | A18 | 4/8 卡 | FP8 通信 | 先用旧窗已存在的 FP8+SF 输入重建对照。覆盖紧凑 PA、DA、混部、两层分轮和多窗，行、列 SF 分别检查。 | 格式不一致须在准入前拒绝。按位核对实际 DS、DR 的 FP8 与每行 SF、字节和远端 stride，再验计算与 BF16 回程。普通 packed SF 不与 MX E8M0 混用。 |
| case | A19 | 8 卡 | 纯版 Flash 主链 | 将现有 Flash E2E 框架与历史实模方案整理为可复跑 V2 场景。2PA+2DA+4F，Attention 各 DP1/TP2，FFN EP4/TP1，eager，设备参考 Scheduler 和设备选层。 | 一次冷启动，4 请求、峰值至少 2 并发，文本和结束原因、两 DA TP 的 KV、各 F 前两个真实权重槽、8 owner、3 服务退出码。不能落到 host 选层冒充通过。 |
| case | A20 | 8 卡 | 冷启动与 host 兼容 | 按历史首次 W13 故障路径重启服务。建议候选至少连续 3 次，交付及首次初始化改动复用历史 6 次规格，另跑 host 选层兼容。 | 所有轮次均检查启动、真实计算和退出，保留第一次失败。诊断预热与正式初始化区分。#736 图测试不可替代整模。 |
| case | A21 | 8 卡 | 纯版 DA 实模多窗 | 移植历史双窗 DBO 参数、三窗配置检查及代际事件分析。分别跑 2 窗和 3 窗，逐源统计阶段索引。 | 生效窗数与预期一致，要求同源峰值 2 或 3，核对真实设备观测和主机在途的不同边界。平台把配置归零或只串行用三个窗，三窗并发记未覆盖。 |
| case | A22 | 8 卡 | 纯版 DP2/TP1 | 复用历史 R13 两副本请求和 KV 校验逻辑。显式 PA/DA 各 DP2/TP1、F EP4/TP1。先不开 DBO，随后再叠加多窗。 | 4 请求实际 DP 为 0、1、0、1，或按等价固定计划覆盖两个副本。每请求只要求所在 DP 的 TP0，验证 KV、层、输出和退出。 |
| case | A23 | 4/8 卡 | 纯版参考调度与故障恢复 | 固定同一快照重放、PA 续片、双源独立、DA 密集后停止、容量恰好不足、过期和错误源、反复空轮、正常停机。 | 不用全 rank barrier 推进。纯版一次只取一笔，全部已接收任务最终完成或显式拒绝，不静默丢单。核对拒绝状态和有限退出。 |
| case | X01 | 无卡 | 两边 Poll 与冻结合同 | 复用历史同一输入回放。比对候选行 112 B、出队项 56 B、冻结表 128 B、初次时间戳与完整 generation。 | 固定相同参与掩码和窗口。两边可分批顺序不同，不能丢成员、越权或重复消费，比较同一选中集合的字段。 |
| case | X02 | 8 卡 | 同输入、同成员的跨框架数值对照 | 固定 x、专家映射、原 k、非单位权重、padding、有效 GMM2 行，用同一套参考分别核纯版和 MK。 | 专家行按来源、token、k、expert 配对。独立判 DR、一次乘权、CS 本地 partial、CR 和回执。两臂相等与相对独立参考正确分开判。 |
| case | X03 | 4/8 卡 | 输入合法性与错误隔离 | 不同专家在同 F、重复有效专家 ID、多个 -1、越界 ID 和空源。把仅 1 token 的重复例与多 token 掩盖例配对。 | 先确认重复 ID 合同，建议有效 ID 互异。无论采用支持或拒绝，不能随其他 token 数改变判定。负例不产生假完成。 |

## 紧凑窗复跑说明

- 构建共存包时使用正常的 ACLNN 打包流程保留轮子中的 V1 vendor，另编译 V2 OPP。设置 `ASCEND_CUSTOM_OPP_PATH` 时使用 V2 vendor 的真实目录，显式设置 `AFD_CAM_V2_OPAPI_LIB_PATH` 指向同一目录的 `op_api/lib/libafd_async_opapi_v2.so`。校验扩展、两份动态库和实际进程所加载的文件。
- `python3 -B tests/e2e/operators/cam_v2_device_plan.py --compact --extension "$CAM_V2_EXTENSION" --session "$RUN_ID"` 生成直出组表、高位代际和尾部保护用例。四卡独立 PA 用全 PA，八卡两源独立 PA 用混部。短 session 名避免超过分布式会话长度。
- 纯版选层输入仍为 BF16。显式启用 `AFD_CAM_V2_A5_DISPATCH_FP8=1` 时，在发送端对输入做动态 MX 量化。DS 接受量化后的数据及打包比例因子，DR 交给 W13 使用，回程维持 BF16。只在角色窗且设备选层时启用，所有参与方协商一致。
- `AFD_CAM_V2_A5_PA_ROUND_TOKENS` 的范围是 1 至 32768。按本次事务最多的来源数与单轮长度预估有效行，按 32 对齐，至少容纳一个 token 的全部路线，并受业务行预算限制。设备按逐专家对齐后的物理行数判断是否续片。
- 以下为装齐通信与框架候选后的四卡会话检查。先准备与对应版本相符的扩展、动态库、网络和空闲端口。测试在 F 侧读取 DR 并返回参考结果，独立实模检查使用 A19 和 A20。

```bash
export EP_HCCL_NET_LAYER=1 HCCL_OP_EXPANSION_MODE=AIV
export AFD_CAM_V2_A5_FLASH=1 AFD_CAM_V2_A5_ROLE_WINDOWS=1
export AFD_CAM_V2_A5_PD_TOPOLOGY=mixed AFD_CAM_V2_A5_DA_DUAL_WINDOW=1
export AFD_CAM_V2_A5_PD_ATTENTION_LAYOUT=dp1 AFD_CAM_V2_A5_REFERENCE_SCHEDULER=1
export AFD_CAM_V2_A5_DEVICE_LAYERED=1 AFD_CAM_V2_A5_DISPATCH_FP8=1
export AFD_CAM_V2_A5_PA_ROUND_TOKENS=128 AFD_CAM_V2_A5_PA_COMPUTE_CAPACITY_FACTOR=1.2
unset AFD_CAM_V2_A5_PA_QALLOC
export AFD_FIXTURE_STORE_PORT="${FREE_PORT:?provide a dedicated store port}"
python3 -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  tests/e2e/operators/cam_v2_transport_session.py
```

确认 4 个进程正常退出，1 笔 PA 和 3 笔 DA 的返回位型全部正确。更换二进制、头文件或模型接线后按上表重新选择范围。保留拒绝、失败和重试的记录。

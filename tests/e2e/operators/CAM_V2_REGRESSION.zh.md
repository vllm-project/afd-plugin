# CAM operator V2 · AFDPlugin 功能回归

适用于 Ascend 950 的异步 AFD 通信、分层计算和 DeepSeek-V4-Flash 接入。通信包、计算包、框架对应 #729、#736、#730。完整回归使用三个变更的组合树。单独验收通信包时先跑 `--only communication` 和 `--only layout`，单独验收框架时跑对应的启动及会话测试。`--only unit` 还会收集 19 项单卡用例，包括 12 项选层回归、2 项固定容量精度与图回放，以及 5 项独立乘权检查。上卡执行单卡用例需要使用组合树。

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
- A05 用启动签名检查每个 PA DP 的通信轮长、TP 每卡轮长、PA 行数与派发精度。DA 独立协商微批窗口数。每个在途 DA 微批各占一个窗口，退役后才允许同一索引进入下一代。
- A09 的 `--weighted-pa` 给每个源 4 个 token，身份专家和独立 FP32 乘权再转 BF16。按来源、token、原 k 校验 DR 行、组表、权重和 padding，再核 CR。八卡顺序样例的 F0、F1、F2 分别提供 2²⁵、1、−2²⁵，按最后有效 k 排列求和得到 1，按 rank 则得到 0。另一个样例应得 BF16 0x3f81。无卡只验参考、合成行和反例。
- X03 有效专家重复的处理仍需确定。单条记录含重复 ID 与另加一条正常记录要成对测。每专家计数不能独自决定逐 token 的 ID 合法性。非法输入不直接送入普通多卡回归。
- 只改纯版调度时用已有对端做 X01 回放，禁止要求调度顺序相同。改共享协议必须同时触发对端相应范围，带上两份源码树、装载标识和同一输入摘要。

## 上卡前后

原有对称回归使用 2A2F 和 4A4F。非对称与完整 DP 的补充用例见下文。四主入口用 `afd_async_op_lib` 下的 `afd_async_{dispatch_send,dispatch_recv,combine_send,combine_recv}_arch35_v2`。两版同安装分进程验证可继续使用 `cam_v1_v2_performance.py` 里的正确性逻辑，功能验收不以性能值判定。角色窗的每组均需实际 Layer 1、所有 rank 的 `role_windows_pass`、输出校验和零退出。混部脚本按角色顺序走各路径，不能替代并发实模。队列还要用 `native_afd_two_executions.py` 检查真实快照。

```bash
# 仅获得机时且准备好带 MX 的 wheel 和 OPP 后执行
SOC_VERSION=950 AFD_RUN_ASCEND_OP_RUNTIME=1 AFD_CANN_MX_SRC="$MX_SOURCE" \
  python3 -m pytest -q -rs tests/npu/test_gmm_layered_a5_quant.py
```

单测 #736 要求 A16 的 12 项。验证本次 V2 集成时，还要通过固定容量和独立乘权的 7 项，共 19 项。收集成功、平台跳过、旧树回执都不能记为本次通过。Flash 复用 `tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py` 的模型测试框架，按下表另取 V2 路径和实际层号证明。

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
| case | A05 | 无卡 | 分轮容量与路由边界 | PA 轮长 1、128、512、32768 及非法 0、32769。倍数覆盖 1、1.2、K、越界及 NaN。 | 非法值在分配前拒绝。按每个 PA DP 的轮长复算，核对启动协商值一致。 |
| case | A06 | 4 卡 | V1/V2 共存与四入口 | 装载实际 wheel 和 OPP，在同一安装环境分进程运行 V1 默认和 V2，记录版本和四个入口的实际 provider。 | V1 与自身参考一致，V2 与自身参考一致。确认无错绑和静默降级。复用已有样本及校验逻辑，不要求两版逐位相等。 |
| case | A07 | 4 卡 | 2A2F 主通信冒烟 | 1PA+1DA+2F。MXFP8 和 BF16 紧凑窗，时间戳 Poll 和设备参考 Scheduler。PA 每批 257，轮长 128，DA 三窗各 512。 | 首批 PA 三个通信轮，检查实际触发计算切片的 F。第二批复用同窗且不串代。DA 反序退休和再用通过，所有 A 输出正确、peer 容量和数字 Layer 1 正确、4 rank 干净退出。 |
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
| case | A20 | 8 卡 | 冷启动与版本隔离 | 按历史首次 W13 故障路径重启服务。建议候选至少连续 3 次，交付及首次初始化改动复用历史 6 次规格，另跑 V1 的 host 选层兼容性。V2 只使用设备选层。 | 所有轮次均检查启动、真实计算和退出，保留第一次失败。诊断预热与正式初始化区分。#736 图测试不可替代整模。 |
| case | A21 | 8 卡 | 纯版 DA 实模多窗 | 移植历史双窗 DBO 参数、三窗配置检查及代际事件分析。分别跑 2 窗和 3 窗，逐源统计阶段索引。 | 生效窗数与预期一致，要求同源峰值 2 或 3，核对真实设备观测和主机在途的不同边界。平台把配置归零或只串行用三个窗，三窗并发记未覆盖。 |
| case | A22 | 8 卡 | 纯版 DP2/TP1 | 复用历史 R13 两副本请求和 KV 校验逻辑。显式 PA/DA 各 DP2/TP1、F EP4/TP1。先不开 DBO，随后再叠加多窗。 | 4 请求实际 DP 为 0、1、0、1，或按等价固定计划覆盖两个副本。每请求只要求所在 DP 的 TP0，验证 KV、层、输出和退出。 |
| case | A23 | 4/8 卡 | 纯版参考调度与故障恢复 | 固定同一快照重放、PA 续片、双源独立、DA 密集后停止、容量恰好不足、过期和错误源、反复空轮、正常停机。 | 不用全 rank barrier 推进。纯版一次只取一笔，全部已接收任务最终完成或显式拒绝，不静默丢单。核对拒绝状态和有限退出。 |
| case | X01 | 无卡 | 两边 Poll 与冻结合同 | 复用历史同一输入回放。比对候选行 112 B、出队项 56 B、冻结表 128 B、初次时间戳与完整 generation。 | 固定相同参与掩码和窗口。两边可分批顺序不同，不能丢成员、越权或重复消费，比较同一选中集合的字段。 |
| case | X02 | 8 卡 | 同输入、同成员的跨框架数值对照 | 固定 x、专家映射、原 k、非单位权重、padding、有效 GMM2 行，用同一套参考分别核纯版和 MK。 | 专家行按来源、token、k、expert 配对。独立判 DR、一次乘权、CS 本地 partial、CR 和回执。两臂相等与相对独立参考正确分开判。 |
| case | X03 | 4/8 卡 | 输入合法性与错误隔离 | 不同专家在同 F、重复有效专家 ID、多个 -1、越界 ID 和空源。把仅 1 token 的重复例与多 token 掩盖例配对。 | 先确认重复 ID 合同，建议有效 ID 互异。无论采用支持或拒绝，不能随其他 token 数改变判定。负例不产生假完成。 |

## 模型规格与专家路由

同一份 Ascend 950 V2 OPP 包含下表两组通信模板。框架读取模型的 `hidden_size`、`n_routed_experts` 和 `num_experts_per_tok`。启动时检查组合及专家均分条件，各 rank 协商窗口布局。设备端按编译期常量执行。表里的模型名只标识通信规格，实模验收另列。

| 通信规格 | H | 真实专家数 E | TopK | EP2 / EP4 每张 F 的专家数 | MXFP8 比例因子对数 | BF16 / MXFP8 发送字节每条 | 回程字节每条 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flash | 4096 | 256 | 6 | 128 / 64 | 64 | 8288 / 4320 | 8224 |
| Flash 4.1 | 5120 | 384 | 6 | 192 / 96 | 80 | 10336 / 5376 | 10272 |

- 设备 SIMT 保留 512 线程，要求 `0 < E < 512`。同时仅接受已编译的完整规格。每 32 个激活共享一个 E8M0，两字节打为一个比例因子对。每条发送记录含 96 B 路由信息，每条 BF16 回程另含 32 B 权重空间。
- DS 和 CR 直接使用模型的 `int64` 专家编号，合法值为 0 到 E−1，未选中的路线填 −1。直接调用的脚本要移除旧偏移。A 不占用专家编号。令 `L = E / F卡数`，专家 e 的物理目的地为 `A卡数 + e // L`，本地编号为 `e % L`。4A4F、E=384 时，专家 95、96、383 分别落在 rank 4 的 95、rank 5 的 0、rank 7 的 95。
- PA 规划、DR 的直方图、前缀及给 GMM 的 `group_list` 采用本地编号。返回时 CS 按原有顺序合并同一 F 上的路线，CR 按 F 的相对编号去重。新旧版本要成套更新，旧的物理编号有时也会落入新范围，单靠输入值无法判断其语义。
- 同时更新各端 wheel 和 V2 OPP。启动协商检查逻辑编号约定和布局，首次加载检查提供库的版本标识。新扩展要求 OPP 提供 `AfdCamV2LogicalExpertsAbi1` 和 `AfdCamV2RoleTableAbi2`。Poll 快照版本为 6，原有平衡布局仍为 1536 条候选、768 条出队。若设备来源槽比 F 多，两个私有工作区的记录数都放大到原容量的 `ceil(来源槽数 / F)` 倍。单条记录的字段顺序保持不变。

## 配置与容量

通过 `CAMAsyncAFDConnector` 的 `connector_extra_config` 选择 V2。下面是 2PA+2DA+4F 的 PA 配置，其余两组分别把角色改为 `da` 和 `shared_ffn`。三组的 `attn_ranks_per_dp` 都填 Attention TP 宽度。模型输入为 BF16。这个例子中最后三个字段都可省略。

```json
{
  "dynamicQuant": 0,
  "attn_ranks_per_dp": 2,
  "cam_v2_pd_role": "pa",
  "attention_topology": "mixed",
  "pa_comm_round_tokens": 32768,
  "dispatch_dtype": "mxfp8"
}
```

- 拓扑可选 `mixed`、`pa`、`da`。混部 4A4F 的 Attention TP=2 对应各一个 DP，TP=1 对应各两个独立 DP。2A2F 混部每个角色各一张 A。全 PA 或全 DA 也可配置多个 DP。参与方启动时检查角色掩码、TP、轮长、容量和精度是否一致。
- `pa_comm_round_tokens` 是每个 PA DP 的配置，范围 1 至 32768，默认 32768。DS 和 CR 使用相同的每卡轮长 `ceil(pa_comm_round_tokens / TP)`。希望严格卡在整 DP 轮长时应选 TP 的整数倍。按 TP 切分后补齐的尾行用全 -1 的专家 ID 参与轮次对齐，不产生专家工作。通信内存仍按每卡 32768 的物理上限建窗。配置轮长不会缩小已注册的窗口。
- V2 沿用环境变量 `BATCH_SIZE_FACTOR` 表示第二层 PA 计算容量倍数，默认 1.2，接受 [1, TopK] 内的有限数。旧版的 `0.03125` 不适用于 V2。没有指定 V2 角色时沿用旧规则，默认 1，合法范围 (0, 1]，接收容量为 `int(262144 * factor)`。
- 每张 F 的 PA 容量按 `align32(pa_comm_round_tokens × TopK × BATCH_SIZE_FACTOR / FFN_EP)` 计算，至少为 `32 × TopK`，上限为 `align32(TP × 32768 × TopK + (E / F) × 31)`，只为这个 DP 的 token 和本地专家对齐留空间。TopK=6、EP4、默认倍数时，32K、16K、8K 分别为 59008、29504、14752 行。独立 DP 不合并计入同一 PA 事务。DR 按实际专家分组对齐后的行数切片，同一 token 在本 F 的全部路线保持在同一片。
- DA 每张 A 每个微批有一个独立的 512 token 窗口，未开微批用 1 窗，开启后根据 `num_ubatches` 协商 1 至 3 窗。DA 不分轮。每张 F 的 DA 容量按 `align32(DA 卡数 × 同时选取的窗口数 × 512 × TopK + 本地专家数 × 31)` 计算。当前参考 Scheduler 允许双窗同层合批，单窗和三窗一次只选一个窗口索引。2DA、EP4、64 个本地专家时，一、二、三窗分别为 8128、14272、8128 行。三窗仍保留三块独立通信区域。
- `dispatch_dtype` 默认 `mxfp8`。Attention 对 BF16 输入动态 MX 量化，DS 发送量化数据和打包比例因子，DR 将两者交给 W13。设置为 `bf16` 时在 FFN 端量化。两种路径的回程均为 BF16。

## 紧凑窗复跑说明

构建时保留轮子中的 V1 vendor，另编译 V2 OPP。将 V2 vendor 目录加入 `ASCEND_CUSTOM_OPP_PATH`。会话查找其中的 `op_api/lib/libafd_async_opapi_v2.so` 及安装包内的 V2 vendor。找不到或有多份时，显式设置 `AFD_CAM_V2_OPAPI_LIB_PATH` 指向目标文件。直接调用底层算子时仍需显式指定。核对扩展、动态库和实际加载路径。

`python3 -B tests/e2e/operators/cam_v2_device_plan.py --compact --extension "$CAM_V2_EXTENSION" --session "$RUN_ID"` 生成直出组表、高位代际和尾部保护用例。短 session 名避免超过分布式会话长度。

以下命令使用四张空闲卡、对应的扩展和 OPP、可用的网络及独立端口。每组结束后再启动下一组。F 侧回读 DR 并返回参考结果。实模另做 A19 和 A20。

```bash
set -e
export EP_HCCL_NET_LAYER=1 HCCL_OP_EXPANSION_MODE=AIV
export BATCH_SIZE_FACTOR=1.2
export AFD_FIXTURE_STORE_PORT="${FREE_PORT:?provide a dedicated store port}"
run_session() {
  python3 -B -m torch.distributed.run --standalone --nproc-per-node=4 \
    tests/e2e/operators/cam_v2_transport_session.py --check-attention-step "$@"
}
run_session
run_session --dispatch-dtype bf16
run_session --attention-topology pa
run_session --attention-topology da
run_session --full-pa-round
```

每组检查 4 个进程正常退出。混部两批共 8 笔回程逐位一致，PA 的 257 个 token 按 128、128、1 发送，热点 F 切成 5 片。DA 三窗先发后逆序收回。全 PA 的 TP2 用 129 个有效 token 验证 65 和 64 行的尾轮对齐。全 DA 两个来源各发 512 行，允许同层合批或分开选择。最后一组用均衡路由发送完整 32768 行，EP2 每张 F 预留 117984 行，核对 128 个本地专家各有 768 行，合计 98304 行只需一片。

下列命令复用上述网络和 TCPStore 设置。用 `--transport flash41` 选择测试数据，实际运行时无需额外模型选择开关。完整 32K 在 EP2 的每个本地专家有 512 行。混跑、纯 PA、纯 DA 也应分别复跑。

```bash
run_session --transport flash41
run_session --transport flash41 --dispatch-dtype bf16
run_session --transport flash41 --attention-topology pa
run_session --transport flash41 --attention-topology da
run_session --transport flash41 --full-pa-round

# 在有相应卡数的节点上分别设置可见设备并执行。每次启动使用独立端口。
for ranks in 4 8; do
  for shape in flash flash41; do
    for dtype in bf16 mxfp8; do
      python3 -B -m torch.distributed.run --standalone --nproc-per-node="$ranks" \
        tests/e2e/operators/cam_v2_transport_session.py --check-attention-step \
        --transport "$shape" --dispatch-dtype "$dtype" --attention-topology pa --balanced
    done
  done
done
```

均衡用例在 DP 宽度为偶数时每个 A 发送 `8 × E` 个 token，奇数时发送 `16 × E` 个 token，覆盖全部专家。F 端检查每组的对齐行数，将实际专家编号编码在输出前三列，其他列透传。A 根据原路由独立计算加权结果，逐位比较并检查全部进程正常退出。该用例可区分行数正确但专家分组错误的情况。它使用合成 FFN，不衡量模型吞吐。

## 异步下发回归

Attention 在通信流提交 CR，下一次同窗 DS 在同流排队。跨流消费者用流依赖，临时张量按使用流保活。正常 CR 返回和 forward 结束都不主动同步设备或读取 owner。未配对的 DS 仍会在 forward 末被拒绝。如果 forward 在提交后抛出异常，保留原异常并禁止再次使用该会话。关闭时排空并检查 owner，设备错误可能延后暴露。

FFN 唯一的 V2 路径使用固定容量和设备选层。DR 发布设备端专家分组，分层 GMM 和独立乘权只消费有效分组。参考 Scheduler 的选择回读、PA 的 CS 后续片判断、DA 的 CS 完成检查仍在 FFN 侧。首次使用分层计算的初始化和关停单独核对。

启动实模时，如果从 wheel 安装 vLLM 和 vLLM-Ascend，请用固定源码的构建回执设置 `AFD_ASYNC_VLLM_WHEEL_SHA256` 和 `AFD_ASYNC_VLLM_ASCEND_WHEEL_SHA256`。服务进程的 `PATH` 需能找到 CANN 的 `bisheng` 和 `npu-smi`。历史 A5 Triton 运行时用 `npu-smi info` 识别部分设备。自定义启动器重设 `PATH` 后应在 worker 的实际环境核对 `triton.tools.get_ascend_devices.is_compile_on_910_95`，并为每轮验证使用独立的 Triton 缓存。如果设置 `TRITON_NPU_COMPILER_PATH`，使用含 `ccec` 的目录。

CANN 的 Sparse Flash MLA 会在首次用到时通过 PyTorch 构建 C++ 扩展。实模 worker 的 `PATH` 需能找到 `ninja` 和 C++ 编译器。配对测试可以提前用相同环境构建这份扩展，让各组加载同一份已核验的产物，避免首请求承担编译耗时。

用同一组四卡、输入、运行时对比版本，按各自版本配置会话。上方混部命令追加 `--warmup-steps 20 --steps 100` 采集无 profiler 样本。另跑 `--warmup-steps 2 --steps 3 --profile-dir "$PROFILE_DIR"` 采每个 rank 的时间线。每个稳态运行会校验 200 个 PA 和 600 个 DA 回程。CombineRecv 主机调用耗时可能包含设备等待，整个 step 的耗时也包含参考 FFN。

在已加载 A5 厂商算子并启用测试运行时的单卡上，比较同一份有效专家行在裁剪和固定容量下的计算。脚本逐位校验有效输出，并分别记录设备 Event 与 Host 事务时间。

```bash
AFD_RUN_ASCEND_OP_RUNTIME=1 SOC_VERSION=950 \
  python3 -B tests/npu/cam_v2_fixed_capacity_performance.py \
  --capacity 8192 --rows 128 512 2048 --output fixed-capacity-compute.json
```


## 非对称建链和完整 DP 回归

配置中的 `num_attention_ranks` 和 `num_ffn_ranks` 都填实际卡数。每个角色内一个 DP 由连续的 `attn_ranks_per_dp` 个 A rank 组成。PA、DA 按各自的角色独立分组。纯 PA 或纯 DA 使用全部 A。混部用 `connector_extra_config.num_pa_dps` 指定前几个完整 DP 做 PA，其余为 DA，所有进程必须使用相同的整数。省略时 PA 取总 DP 数的一半向下取整。两组都必须至少有一个 DP，只跑一种角色时省略此字段。

例如，8 张 A 配 8 张 F，TP1 时填 5 得到 5PA+3DA，TP2 时填 3 得到 6PA+2DA。两个例子中 `num_attention_ranks=8`、`num_ffn_ranks=8`。每个 Attention 服务的 `--data-parallel-size` 只计自己的 DP。配比在服务启动时确定。

- PA 和 DA 各自支持 1 至 16 个物理来源，关闭的角色不建窗。F 的专家数必须整除，即 `E % F == 0`。本次编译范围为 1 至 16 张 F，实际可用的分区见 `afd_native_capacity.h` 的 `CAM_V2_WIRE_SPECS`。模板覆盖、通信实测和真实模型部署要分别记录。
- 进程组和 KV 交接仍按实际 rank 编号。仅在算子边界，Connector 将物理 FFN 序号 i 映射为 `S + i`，其中 `S` 是设备来源表宽。令 `N=max(PA 卡数, DA 卡数)`。F=2 且 N≤2 时 S=2，其他情况 S 取能容纳 N 的最小值 4、8 或 16。当 A 总数大于 S，DA 在自己的通信域从 0 开始编号，PA 和 DA 的源槽编号允许重合。四个通信算子的参数列表不变。底层直接调用时，`physical_ranks` 参数携带布局编号，S≤4 时沿用 `S+F`，S=8、16 时为 `(S << 8) | F`。HCOMM 的设备表跨度仍为 `S+F`。算子的 `rank` 传设备表下标，DR 和 CS 的 rank prefix 有 `2 * S` 项。建议复用 Session 进行转换，切勿自行传入进程组总卡数。未使用的槽没有进程、Jetty 或收件窗。
- 每张卡在每个参与的角色通信域内有 64 条独立发送队列。卡多一侧的第 i 张卡、第 q 条队列与另一侧第 `(i + q) % min(A_role, F)` 张卡的第 q 条队列配对。相同队列的不同 Channel 共享本地 SQ 和 CQ。每个对端另选一条 Channel 提供目的地址和访问凭证。DA 有多个窗口也只建立一个 DA 域。共享 F 的 PA 和 DA 两套队列必须互不重叠。
- 完整性以单个窗口内的 DP 为单位。某成员没有路由时仍须发布 Ready。缺成员、不同代际或层、不同 PA 首代或轮号，均不能组成一笔事务。PA 每次只选一个 DP，计算分片在同一选择上续跑。DA 允许合并同层的完整 DP，预算按合计后的逐专家 32 行对齐计算。超过容量不能先提交其中几张卡。DR 再检查冻结成员和每个窗口的代际。
- 启动协商、窗口容量、建链、Poll、Scheduler、DR 或 CS 有改动时，先跑下面的无卡检查，再补单卡控制面、非对称双向和原有对称回归。更换 OPP 后要校验实际加载的库，旧 OPP 应拒绝加载。

在仓库根目录运行无卡检查。`--only layout` 编译并运行窗口布局和建链两项 C++ 测试。建链测试枚举两端各 1 到 64 张卡的配对，验证的是配对算法。设备支持的来源掩码、专家分区和实际网络仍须分别验收。

```bash
python3 -B tests/e2e/operators/cam_v2_regression.py --only layout
```

加载匹配的 wheel、OPP 和网络环境后，选择空闲的单机运行。多进程用例会在测试端读取真实 SQ/CQ 标识，核对每条 Channel 对应的发送队列。在保证端口可用的前提下逐组执行。

```bash
export EP_HCCL_NET_LAYER=1 HCCL_OP_EXPANSION_MODE=AIV BATCH_SIZE_FACTOR=1.2
python3 -B tests/e2e/operators/cam_v2_control_plane.py --extension "$CAM_V2_EXTENSION"
check_cam_topology() {
  local count=$1
  shift
  export AFD_FIXTURE_STORE_PORT
  AFD_FIXTURE_STORE_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
  python3 -B -m torch.distributed.run --standalone --nproc-per-node="$count" \
    tests/e2e/operators/cam_v2_transport_session.py --check-attention-step "$@"
}
check_cam_topology 5 --attention-ranks 1 --attention-topology pa --balanced
check_cam_topology 7 --attention-ranks 3 --dp-width 1 --attention-topology pa --balanced --dispatch-dtype bf16
check_cam_topology 6 --attention-ranks 4 --dp-width 2 --attention-topology pa --balanced --skew-dp
check_cam_topology 6 --attention-ranks 4 --dp-width 2 --attention-topology da --skew-dp
check_cam_topology 6 --attention-ranks 4 --dp-width 2 --attention-topology mixed
check_cam_topology 5 --attention-ranks 2 --dp-width 2 --attention-topology pa --balanced --transport flash41
check_cam_topology 7 --attention-ranks 1 --attention-topology pa --balanced --transport flash41
check_cam_topology 8 --attention-ranks 4 --dp-width 2 --attention-topology da --da-windows 3
check_cam_topology 7 --attention-ranks 5 --dp-width 1 --attention-topology pa --balanced
check_cam_topology 8 --attention-ranks 5 --dp-width 1 --attention-topology pa --balanced --transport flash41
check_cam_topology 8 --attention-ranks 6 --dp-width 1 --attention-topology da --da-windows 3
check_cam_topology 8 --attention-ranks 6 --dp-width 1 --attention-topology mixed --num-pa-dps 5
check_cam_topology 8 --attention-ranks 6 --dp-width 1 --attention-topology mixed --num-pa-dps 1
check_cam_topology 8 --attention-ranks 6 --dp-width 2 --attention-topology mixed --num-pa-dps 2
```

`--skew-dp` 通过测试端的 TCPStore 控制发布顺序。先确认 DP0 的第一个来源已经发完，再让 DP1 发。所有 F 必须先完成掩码 `0b1100` 的回程，才允许 DP0 的第二个来源发出。正常算子不等待这个测试栅栏。验收时逐 rank 核对选中掩码、分组行数、每个窗口的回程位值、队列独立性和正常退出码。测试使用合成 FFN，不能据此判断模型出字和吞吐。

### 双机测试

两机需要在同一个数字 Layer 1 实例和平面内。设 `MASTER_ADDR` 为第 0 台的可达地址，`MASTER_PORT` 和 `AFD_FIXTURE_STORE_PORT` 为两个不同的空闲端口。两台机器设置相同的地址和端口，并各自指定本机的 `GLOO_SOCKET_IFNAME`、`HCCL_SOCKET_IFNAME`、`HCCL_IF_IP` 和 `ASCEND_RT_VISIBLE_DEVICES`。每台按可见设备顺序填 `LOCAL_RANK`。设备表下标由 Session 转换。

下面的命令在两台机器上各执行一次。4A12F 需要能被 12 整除的专家数，使用 Flash 4.1 通信规格。首台取 `NODE_RANK=0`，另一台取 `NODE_RANK=1`。每台各用 8 张卡。

```bash
export EP_HCCL_NET_LAYER=1 HCCL_OP_EXPANSION_MODE=AIV BATCH_SIZE_FACTOR=1.2
export AFD_FIXTURE_STORE_PORT
python3 -B -m torch.distributed.run --nnodes 2 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --nproc-per-node 8 \
  tests/e2e/operators/cam_v2_transport_session.py --check-attention-step \
  --transport flash41 --attention-ranks 4 --dp-width 2 \
  --attention-topology pa --balanced --skew-dp
```

- 纯 DA 使用 `--attention-topology da --skew-dp`，去掉 `--balanced`。每个来源均分给 12 张 F，输入为 `floor(512 / (32 × 12)) × 32 × 12 = 384` 行，保留 512 的窗口上限。
- 混部使用 `--attention-topology mixed`，去掉 `--balanced` 和 `--skew-dp`。两个角色各一个 DP。PA 热点专家触发计算分片，DA 同源三窗按相反顺序收回。没有本地路由的 F 也必须发送回执。
- 读回 `queue_identities_match`、`bits_match`、`finished`、`clean_exit`。4A12F 全 PA 或全 DA 时，四张 A 每张 192 条 Channel，十二张 F 每张 64 条。1A12F 时 A 每张 768 条，单卡独立发送队列数仍为 64。单机 3A4F 时 A 侧三个计数依次为 86、85、85。所有场景都应按每个角色通信域独立核对，两端 Channel 总数均为 `64 × max(A角色卡数, F卡数)`。

### CAM V2 单机 Layer 0

所有参与进程在创建 Owner 前统一设置 `EP_HCCL_NET_LAYER`。缺省或
`1` 选择 Layer 1 CLOS，`0` 选择单机 Layer 0 Mesh。其他值或对端层级
不一致都会导致初始化失败。使用同一版本的扩展和 Python 包，不要在存活
的 Session 上切换层级。

Layer 0 使用 TopoAddrInfoGet 返回的物理设备、local_id 和本机拓扑文件。
每个 A/F 对必须属于同一实例，具有唯一的 PEER2PEER 边且同时声明 UB_CTP
与 UB_MEM。分别从边两侧的端口解析本端和对端 EID，并交叉检查描述符。
不按 rank 推断物理卡号，也不依赖 rank_addr_list 的顺序。

`owner.audit()["opposite_role_peers"]` 中的 `local_eid`、`eid` 和监听端口
按对端报告。顶层 EID、平面和端口仅描述首个对端。Mesh 模式下端点数
`ctp_endpoint_count` 可以大于活跃队列数。例如 1PA+1DA+2F 每个 A 有
128 个 CTP 端点和 64 个活跃发送队列。逐通道检查独立的 SQ/CQ，逐 lane
检查实际使用的队列，PA/DA 间不得复用。CLOS 继续检查同 lane 的共享队列。

完成上面的 V2 扩展和 OPP 编译，设置网络接口和可见卡后，在仓库根目录运行以下命令。

```bash
export EP_HCCL_NET_LAYER=0 HCCL_OP_EXPANSION_MODE=AIV BATCH_SIZE_FACTOR=1.2
export AFD_FIXTURE_STORE_PORT=27921
for shape in flash flash41; do
  for dtype in bf16 mxfp8; do
    python3 -B -m torch.distributed.run --standalone --nproc-per-node=4 \
      tests/e2e/operators/cam_v2_transport_session.py --check-attention-step \
      --transport "$shape" --dispatch-dtype "$dtype" || exit 1
  done
done
```

每组确认 `network_layer=0`，8 条 `bits_match=true`、4 条
`clean_exit=true`，且 torchrun 返回 0。实模按服务手册另行启动，两侧
均导出 `EP_HCCL_NET_LAYER=0`，不要沿用通信测试的 BATCH_SIZE_FACTOR。

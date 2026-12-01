# §B: PR #676 (registered-buffer transport) ↔ MR869 (MegaFFN Persistent Service Graph) 接口映射

Agent B 静态分析，2026-12-01。所有结论以两侧实际源码为依据：
- PR #676 head `64633c1`（worktree `work/afd-async-950-validation`，分支同名）
- MR869 MegaKernel 侧：`vllm-034/megakernel`（`ffn_runtime.py` / `cam_service.py` / `ffn_model.py` / `ffn_test_support/{windows,fixture}.py`）

**核心问题**：#676 的 DeepEP `AFDBuffer`（UMDK registered-buffer 传输）能否直接作为
MR869 MegaFFN Service Graph 所需的通信资源？

**一句话结论**：**资源级兼容（12 个 owner 窗口几乎逐一同名对上，payload 行记录线格式同族），
但协议/内核级不兼容（两套不同的 DR/CS 算子栈 + 两套控制面协议），不能直接接入；
最小桥接点已由双方各自预留——afd-plugin 连接器的 `prepare_megaffn_service()`（现
`raise NotImplementedError`）+ MegaFFN 侧 `jetty_ptrs` 传输挂接点。桥接需要新增
绑定层代码，不需要破坏 MR869 现有实现。**

---

## 1. 七行接口映射表

| # | 契约项 | MR869 MegaFFN Service Graph（实际接口） | PR #676 registered transport（实际接口） | 对齐结论 |
|---|---|---|---|---|
| 1 | **Communication Owner** | Service Owner = 12 个命名窗口对象（`ffn_runtime.py` `owner_names`）：`payload, control_buffer, active, execution_state, context, recv_x, recv_src_metadata, combine_x, completion, recv_workspace, combine_send_workspace, jetty_ptrs`；由 `connector.prepare_megaffn_service()` 返回的 `MegaFFNServiceBinding(owner, config, group_name, num_topk, recv_rank, device)` 提供；正式连接器该方法 `raise NotImplementedError`（`async_cam.py:353-368`），测试配方由 `afd_service_mock` 给出 | DeepEP `AFDBuffer`（`afd_async_session.py:137-155`，pin DeepEP-Ascend `25b5153e`）：属性 `payload, control_buffer, context, active, execution_state, recv_workspace, scheduler_workspace, combine_send_workspace, combine_recv_workspace, combine_x, recv_x, recv_src_metadata, completion, round_ledger, workspace, jetty_ptrs, send_status, recv_status, psum_num_recv_tokens_per_expert, num_unaligned_recv_tokens_per_expert` + 方法 `prepare_recv/prepare_combine_recv/prepare_ffn/enable_local_rounds/compileFFN*/computeReady/ffnPoll/ffnScheduler/camConfig/destroy` | **窗口名 12/12 逐一同名**。AFDBuffer ⊇ MR869 所需全部 12 窗口，另有 8 个 #676 私有窗口。命名同源（同一 AFD 布局谱系），这是"资源级兼容"的直接证据 |
| 2 | **Input Buffer**（A→F 激活） | DR 消费 `o.payload`：每 lane 一个发布窗口，token 记录 = BF16 hidden 行(2H) + K×int64 专家 ID + K×FP32 权重 + uint32 源 token idx + uint32 mask，之后每 lane refs 表(uint32)/counts/累积前缀（`fixture.py` payload 布局 + `windows.py` payload 窗口） | DispatchSend 从 A 侧 URMA put 两段 SGE 到 F 侧注册 payload 窗口同一 token 槽：[BF16 hidden 行][IDs][weights][idx][mask]（`token.h` `TokenLayout`：`topk_idx_offset=hidden+sf, weights=+align32(8K), src_token_idx=+4K, mask=+4, record_stride=align512`；`afd_async_rt_common.h` `WriteTask` 双 SGE） | **字段种类/顺序一致（BF16 行+int64 ID+FP32 权重+u32 idx+u32 mask），行对齐不同（512B vs 32B）且 #676 不发布 MR869 期望的每 lane refs/counts/prefix 表**（#676 的等价分组表由 F 侧 `ffnScheduler` 写进 `active` arena，方向相反） |
| 3 | **Output Buffer**（F→A 结果） | CS 写 `combine_x`（[max_padded, hidden] BF16，保持物理行序），经 jetty 指向的 A 侧 `return_payloads` 窗口（`windows.py` jetty_ptrs 每 lane `(return_payload_ptr, numel)`） | CombineSend 从 `o.combine_x`（[recv_q_alloc, hidden] BF16，物理行序，F 侧注册）URMA put 到 A 侧注册返回窗口；A 侧 `CombineRecv` 落 `combined_x [capacity, hidden]` + `combined_topk_idx` + `topk_weights`（5 元组输出） | 语义同（F 写物理行序结果→A 侧窗口），但 **A 侧窗口的实体不同**：MR869 测试里是 harness 自建 torch 张量 + LocalGmTransport 直接写；#676 是 AFDBuffer 注册窗口 + 内核 URMA put。方向和完成协议见第 4/6 行 |
| 4 | **Transaction Metadata** | `control_buffer` 每 lane 128B 账本：[0]=txn_id,[4]=layer_id,[8]=round_idx,[12]=num_comm_rounds,[16]=tokens,[20]=return_bit,[24]=tokens，+64=input_bit，+96=return_bit（交替位协议，`fixture.py`）；AFDContext ABI2（18I 头+4Q 偏移，header[0]==2, header[12]==layers，`cam_service.py` context 解码）；service_status_record 128B `magic=0x43525331, abi=1, stage=7` fail-closed | `task_info` 64B（16×uint32：abi=2, src_rank, slot, seq, layer, num_tokens, rounds, mode，`context.h` AFDTaskInfo）；`AFDRoundLedger` 64B/slot{state,input_bit,return_bit,round_idx,token_begin,...}；`AFDInbox` 64B{microbatch,layer,round,rounds,tokens,return_bit,records}；交替位同样存在（input_bit/return_bit 翻转 + Consumed 等待，`dispatch_send_rt.h` publish_ready/wait_for_slot）；FFN 侧 `active` arena trailer `TRANSACTION_MAGIC=0x41465431` IDLE/SELECTED/SLICE/COMPLETE/ABORTED（`ffn_transaction.h`） | **同为 ABI2 家族、同样有交替位协议**，但账本结构不同：MR869 128B/lane 单账本（txn_id/layer/round 显式字段）vs #676 64B/slot round ledger + 64B inbox + A 侧 16 词 task_info。两套 magic（0x43525331 vs 0x41465431）、两个状态机。**不直接互认** |
| 5 | **Expert IDs** | payload 行内 K×int64（模型层内 TopK ID）+ refs 表 → DR 产 `recv_src_metadata [rows,4] int32`（每物理行 4 个路由词）+ RowTask 分组 | DispatchSend 输入 `topk_idx [tokens,K] int64` + `topk_weights FP32`（独立张量，非行内）；F 侧调度产 (layer, local expert) 分组 `counts`（32 行对齐物理行，`LayerRows`）+ `psum_num_recv_tokens_per_expert` | **ID 语义一致**（int64 全局专家 ID，K=TopK，权重 FP32），但**存放位置不同**：MR869 把 ID/权重放 payload 行内（F 免二次查表），#676 把它们作为独立输入张量再行内发布。桥接时格式转换可行且无损 |
| 6 | **Async Completion** | Persistent 图内 AICPU RowTask 调度 + Poll/BatchSchedule 设备自驱；完成 = service_status_record stage=7 seeded==completed（fail-closed），Host 每 epoch `submit_service()` 后 `_read_service_status()`；单在飞事务（generation/task_slots） | A 侧：`send_status`/`recv_status` int32 词 [state,error,round,slot]，`kTransferComplete=2`，Host 经 `torch.npu.Event.synchronize` 后读（`_check_dispatch_status`/`combine()`）；F 侧：Host eager 循环 `ffnPoll()+ffnScheduler()` 轮询 `active` trailer（IDLE→SELECTED→DR→SLICE→CS→COMPLETE），`timeout_cycles=1e9` 设备侧 `wait_control` 自旋 + `_TIMEOUT_SECONDS=120` Host 侧 | 两侧都有显式状态机+超时，但 **驱动方不同**：MR869 设备自驱（persistent 图常驻），#676 Host 每片驱动（session 明确 `mode!="eager"` 即 raise；设计文档明言 "Graph replay ... require separate device evidence"）。**这是不能直接接入的根因** |
| 7 | **Persistent 生命周期** | `MegaFfnRunner.build_graph(mode="service", persistent=True)`→`start_persistent()`→每 epoch `submit_service()`（图重放）→`stop_persistent()`→`stop_verified=True`；跨 epoch 复用同一图与 ServiceWeightBank | `AfdAsyncSession.initialize()`（建 AFDBuffer+prepare_*+compileFFN*）→每事务 A:`dispatch()/combine()`，F:`receive()/send_ffn()`→`prepare_close()`（要求无在飞事务）→`owner.destroy()`；A 侧每 rank 单 pending slot，复用经 CombineRecv 串行化；多轮发送可依赖接收回授 | MR869 需要**常驻图**资源生命周期；#676 是**会话级**资源生命周期（eager，host 节奏）。AFDBuffer 注册窗口本身可长持有（session 级），生命周期管理可对齐；差异在驱动节奏，不在资源 |

## 2. 能否直接接入 Persistent Graph：结论 + 证据

**结论：不能直接接入。** 依据（均为两侧源码事实）：

1. **算子栈不同**：MR869 图内节点是 `torch.ops.mk_ascendc.dispatch_recv / combine_send`
   （`libmk_cam_service_ops.so`，megakernel 自带 .o，manifest `aicore_arch=c310`）；
   #676 是 `torch.ops.afd_async_op_lib.afd_async_*_arch35`（插件 wheel 自带
   `libafd_async_opapi.so` + `_C_ascend`）。两者 schema、tiling、内核体完全独立。
2. **驱动方不同**：MR869 Persistent 要求图内设备自驱（AICPU RowTask + Poll）；
   #676 的 F 侧事务推进由 Host Python 循环调用 `ffnPoll()/ffnScheduler()` 完成
   （`afd_async_session.py:343-374`），且 session 显式拒绝非 eager 模式
   （`afd_async_session.py:127-128`）。设计文档 `ascend950_afd_async_registered.md`
   §Verification 自己声明 "Graph replay and overlapping microbatches require
   separate device evidence"。
3. **控制面协议不同**：两套 ledger/inbox/status 结构与 magic 互不匹配
   （表第 4 行）；MR869 DR 期望 payload 内带 refs/counts/prefix 表，#676 DispatchSend
   不发布这些表（F 侧调度器自建分组于 active arena）。
4. **集成面缺口是双方明示的**：afd-plugin 正式连接器
   `CAMAsyncAFDConnector.prepare_megaffn_service()` 现状即
   `raise NotImplementedError("CAM MegaFFN service communication binding is not
   available")`（`async_cam.py:353-368`，docstring："Real CAM service bindings must
   be supplied by the communication integration"）；`MegaFFNServiceBackend.build()`
   通过 `connector.prepare_megaffn_service(...)` 消费绑定（`ffn_compute_backend.py:252`）。
   即：**插件侧已为"通信集成方"预留了唯一注入口，只是 #676 尚未实现它**。
5. **jetty_ptrs 同名不同义**：MR869 的 `jetty_ptrs` 是 int64 描述符表
   （`LOCAL_CS_MAGIC=0x4c43535400000001`, lanes, size, 0, 每 lane
   (return_payload_ptr, numel)），LocalGmTransport 读它代替 Hcomm 通道资源
   （`windows.py`，"LocalGmTransport reads this descriptor instead of Hcomm channel
   resources"）；#676 的 `o.jetty_ptrs` 是 HcommJetty 的 `ChannelEntity*` 表，内核
   `handle.h::load_peer_info/load_jetty_info` 解引用出 URMA SQ/CQ/远端注册缓冲。
   **恰好构成传输层的可替换挂接点**：MR869 侧把"正式通道资源"留给传输实现。

## 3. 最小适配方案（不破坏 MR869 现有实现）

**落点**：在 afd-plugin 侧实现 `CAMAsyncAFDConnector.prepare_megaffn_service()`
（MR869 与 ffn_compute_backend 的既有 API，无需改 MegaFFN Python API，更不动其内核），
返回 `MegaFFNServiceBinding`：

1. **owner 直接由 AFDBuffer 的 12 个注册窗口构成**（名字已对齐，直接映射；
   `owner` 对 AFD "stays opaque"，`ffn_runtime.py` 只按 owner_names 取属性）。
2. **A 侧发布适配**（新增，摹仿 `ffn_test_support/windows.py+fixture.py` 的角色）：
   在注册 payload 窗口上按 MR869 行格式发布 token 记录（BF16 行+int64 ID+FP32
   权重+idx+mask，改为 32B 行对齐即可，或适配层对齐到 512B），并额外补齐
   MR869 DR 期望的每 lane refs/counts/prefix 表与 128B/lane control 账本
   （txn_id/layer/round/rounds/tokens/return_bit + input_bit@+64/return_bit@+96）。
   这些表是纯 Host 侧可构造的（fixture 已示范），不需要改任何 DR 内核。
3. **jetty_ptrs 适配**：向 MR869 提供 LocalGmTransport 形式的描述符（指向 A 侧
   注册返回窗口），本机/单机模式立即可跑；正式跨卡时此点即替换为
   #676 已验证的 HcommJetty 通道资源——这正是 MR869 预留的缝。
4. **完成/超时**：service_status_record 由绑定层按 MR869 `service_status_record`
   结构在 `completion` 窗口落位（128B，magic/abi/stage/seeded）；epoch 节奏由
   `submit_service()` 驱动，绑定期内 AFDBuffer 会话保持持有（不销毁）。
5. **不修改清单**：MR869 的 `ffn_runtime/cam_service/ffn_model/windows/fixture`
   与 mk_ascendc DR/CS 内核零改动；#676 四算子内核零改动；改动全部收敛在
   afd-plugin 新增绑定类 + `prepare_megaffn_service()` 实现。
6. **验证路径（独立实验分支）**：单层 Dispatch（#676 DispatchSend 适配发布）→
   MegaFFN GMM（MR869 persistent 图原样）→ CombineSend 回读，与
   `recipe/npu/CAMAsyncAFDConnector/megaffn_service` 的 local-GM 路径同构。
   注意：**普通 eager 算子 Roundtrip 不算 Persistent Graph 集成成功**——必须走
   `submit_service()` 图重放路径才能宣称。

**风险/待办**：① MR869 DR 是否接受 512B→32B 行对齐差异需在绑定层以 fixture 的
行对齐发布（保持 MR869 原样布局最稳）；② 两层调度并存（#676 ffnScheduler 与
MR869 Poll/BatchSchedule）时序上需以 MR869 为唯一驱动，#676 侧只提供窗口不抢
调度——即绑定态下不调用 `compileFFN*/ffnScheduler`；③ 正式跨卡版本还需把
MR869 的 local-GM transport 读换成远端读或由 #676 A 侧 kernel 推送，
该实验未覆盖（见 §4 未解决问题）。

## 4. 与 #603/#677 的关系（澄清，避免混淆）

- worktree 内另有 `csrc/npu/pybind/afd_async_mega/`（`afd_async_atten_send/recv`,
  `afd_async_mega_ffn` = `aclnnAfdAsyncMegaFfn`）与 `async_mega/` 连接器——来自
  merge-base 里的 #603"async Mega operators"。**这是 #603 的"融合 Mega 算子"
  （AFD 自有 fused FFN 管线），与 MR869 megakernel 的 MegaFFN Persistent
  Service Graph 是两个不同实现**，不能作为 MR869 兼容性证据。
- #677 = #676 + DeepSeek-V4-Flash 框架接入（`b72b1e2` 起栈在 post-removal transport
  上），走 `CAMAsyncAFDConnector` + eager + `AfdAsyncSession` 路线，同样不含
  MR869 persistent 绑定。故 **#676/#677 均未解决 MR869 接入**，两者与本报告 B 部分结论一致。

## 5. 证据文件清单

- #676 侧：`csrc/npu/pybind/afd_async/registrations.cpp`（四算子 schema）、
  `afd_async_dispatch_send_arch35.cpp`（Meta 域检查/别名返回）、
  `afd_plugin/connectors/npu/async_cam_runtime/afd_async_session.py`（AFDBuffer
  生命周期与四算子调用）、`afd_async_layout.py`、`afd_async_experts.py`、
  `csrc/npu/ascend_kernels/utils/op_kernel/afd_async/{layout/afd/{context,active,token,return,ffn_transaction}.h,
  comm/handle.h, impls/afd/}`、`afd_async_rt_common.h`、
  `afd_async_dispatch_send_arch35/op_{host,kernel}/*`、
  `docs/design/npu/ascend950_afd_async_registered.md`、
  `docs/npu/ascend950_afd_async_bringup.md`、`tests/npu/afd_async_roundtrip.py`、
  `tests/unit/package/fixtures/afd_async_sources.json`（pin `fee97356`）。
- MR869 侧：`megakernel/python/blockrt/models/mega_ffn/{ffn_runtime,cam_service,ffn_model}.py`、
  `megakernel/examples/models/mega_ffn/ffn_test_support/{windows,fixture}.py`。
- 插件集成缝：`afd_plugin/connectors/npu/async_cam.py:76-96,353-368`、
  `afd_plugin/v1/worker/npu/ffn_compute_backend.py:167-323`、
  `recipe/npu/CAMAsyncAFDConnector/megaffn_service/README.md`。

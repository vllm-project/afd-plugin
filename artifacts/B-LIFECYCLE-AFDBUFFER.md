# AFDBuffer 资源生命周期分析 (交付 ⑥)

依据: DeepEP-Ascend 25b5153e `csrc/buffers/afd.hpp` (owner 实现) +
插件侧 `afd_plugin/connectors/npu/async_cam_runtime/afd_async_session.py` (调用方)。

## 1. 构造 (注册时) — `AFDBuffer(rank_idx, group_name, src_domain_ranks, ffn_domain_ranks, lane_specs, layer_ids, hidden, num_sf_packs, num_topk, num_experts, num_token_capacity, use_fp8, num_vec_cores, cpu_timeout, gpu_timeout, memory_budget, transport_reserve)`

纯初始化期注册，一次性完成，无运行期再注册:
- **两条 HCCLContext**(payload + control): `HCCLContext(group, rank, world, bytes, vec_cores, timeout, ..., true, true)`
  —— 每个 `hcomm` UBMEM 通道按 (peer, AIV) 分组 (`channel_stride`, AFD 私有 branch-B 扩展);
  `peer_ptrs[r]` 在通道建立时解出每个远端的注册缓冲地址 (hccl.hpp:234-259,
  "One UBMEM channel per non-self peer ... the registered userbuffer")。
  **注意: AFDBuffer 不直接使用 urma 库** (liburma 只出现在 bucket/all_gather 与 ep 老路径);
  通道经 libhcomm.so (存在于本容器 CANN lib64) + HCCL group。设备节点 (/dev/ummu、/dev/ubcore、
  /dev/uburma/*) 是否为 hcomm UBMEM 注册的硬前置，只能在实卡上验证 (见 §5 风险)。
- **一次打包、全局同序** 的 AFDContext (256B 头 + lanes/peers/addresses/layers 目录 +
  AFDReturnDirectory): Host 打包后 `aclrtMemcpy` 到 owned_context; 所有 rank 相同顺序,
  内核只读。
- **载荷与控制窗口**: `owned_payload`/`owned_control` 用 `at_npu::native::from_blob`
  挂到 HCCLContext 的注册缓冲上 —— 张量只是借用 (deleter 捕获 owner shared_ptr, 不释放)。
  A 侧窗口 = 每 lane 的 records + refs + counts + prefix 分段; F 侧 = return 目录分段;
  **角色不对称**: A 与 F 的 payload/control 大小不同 (`payload_bytes = is_source ? A侧 : F侧`)。
- **Device 侧伴随资源**: owned_workspace (send 路由 staging)、owned_ledger (128B/slot)、
  owned_status (8×u32)、initial_control 预写 (交替位协议置 1: A 侧 consumed 双位, F 侧 input_ready)。
  "UBMEM peers must not start before all owners finish" —— 构造后需要全局 barrier (session 用
  `dist.barrier()`)。
- Host 域检查 (EP_HOST_ASSERT) 在注册前全部通过: hidden%128==0、num_experts%receivers==0、
  num_topk≤32、capacity>0、num_vec_cores≤64、UB 预算 (tile 32/64/128/256 选择)、
  `app_bytes + tables ≤ budget`、`transport_reserve ≤ budget - known_allocation`。

## 2. 运行期 (每事务) — 窗口复用，无资源再分配

- 事务状态全部落在构造期注册的窗口里: A 侧 `task_info(64B) + round_ledger + workspace +
  send_status`; F 侧 `active arena + execution_state + recv_* + scheduler_workspace +
  completion + psum/counts`。**没有任何运行期 cudaMalloc/aclrtMalloc 类操作**
  (`compileFFN*` 等只是 DeepJIT 内核 JIT 编译缓存, 首次调用后复用)。
- F 侧调度 (`ffnPoll`/`ffnScheduler`) 写 `active` arena 内的 refs/counts/prefix 表
  (方向: F 侧自建, 不要求 A 发布 —— 与 MR869 相反, 见映射表第 2 行)。
- slot 复用协议: `wait_for_slot` 等 ledger 清零 + 先前 Consumed; A 侧单在飞 slot,
  多轮靠 CombineRecv 的 return credit 串行化; 每轮 publish_ready 翻转交替位。
- A/F 会话包装 (`AfdAsyncSession`): `initialize()` 建 owner + `prepare_recv/prepare_ffn/
  prepare_combine_recv` + `compileFFN*`; 每事务 A: `dispatch()/combine()`, F: `receive()/
  send_ffn()`; `prepare_close(require_quiesced=True)` 要求无在飞事务后 `owner.destroy()`。

## 3. 枀构 (destroy) — 顺序受控、阶段打点

`destroy()` (afd.hpp:367):
1. `aclrtSynchronizeDevice` 先行 —— "All ranks must first stop launches and finish their
   transactions, including final ACK", 否则 EP_HOST_ASSERT(!closed)。
2. 逐组清空 borrowed tensor (owned_payload/control/context/ledger/workspace/status/
   active/execution/recv_*/combine_*/...) → from_blob 借用块随 owner shared_ptr 释放。
3. `combine_registration.reset()` → `payload_context.reset()` → `control_context.reset()`
   —— HCCLContext 析构走 hcomm 通道清理 (hccl.hpp `cleanup_grouped_resources`:
   按创建逆序 destroy channels、按注册逆序 unregister mems)。
4. 每个阶段 `AFD_DESTROY role=A|F stage=... t_us=... rc=...` 打到 stderr (诊断)。

生命周期类型: **会话级、Host 节奏 (eager)**。注册窗口本身可长持有 (跨多事务),
但事务推进完全由 Host Python 循环驱动 —— 这是与 MR869 Persistent Graph
(设备自驱、跨 epoch 常驻图) 的本质差异, 也即"不能直接接入"的根因之一。

## 4. 预算与内存

`memory_usage() -> {known_allocation_bytes, transport_reserve, budget}`:
- app 段 = payload+control+context+workspace+ledger(+对齐);
- tables 段 = 2*channel_capacity*sizeof(ChannelHandle) ((world-1)*vec_cores, world>2);
- 构造断言确保 app+tables+reserve ≤ budget, 超出即刻失败 (注册期可观测, 不留运行期隐患)。

## 5. 实卡风险 (B2 前置)

- 构造期通道建立走 HCCL group + hcomm (`HcclCommInit...`/UBMEM register)。
  本容器缺 /dev/ummu、/dev/ubcore、/dev/uburma/* (bringup 文档要求)。
  因 AFDBuffer 不直接链接 urma, 缺失节点是否致命取决于 hcomm UBMEM 注册路径 ——
  只能在认领设备后以最小用例实测 (第一步: 构造 AFDBuffer, 不跑事务)。
  若失败: 按硬阻塞报告 (阻塞点、已尝试动作、剩余可执行项)。

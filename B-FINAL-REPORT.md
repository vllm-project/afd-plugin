# Agent B 最终交付报告:Ascend 950 注册缓冲通信算子独立验证 + MR869 兼容性

任务:基于 PR #676 head `64633c1d8562c2d13a8b483269788a1544bbc34e` 独立验证四个注册通信算子,
分析与 MR869 MegaFFN Persistent Service Graph 的接口兼容性。
工作区:worktree `work/afd-async-950-validation`(分支同名,提交 94f0618,未 push)。
主工作区只读,未修改 MR869、#683、#677、Agent A 分支。

---

## ① PR #676 head SHA

`64633c1d8562c2d13a8b483269788a1544bbc34e`(merge-base 32ea552,97 files +14849/-60)。

## ② CANN 9.3 编译结果:Gate B1 通过

- 环境:openEuler 24.03 SP3 x86_64,CANN 9.3.0(/usr/local/Ascend/cann-9.3.0),
  python 3.12.13,torch 2.10.0+cpu,torch_npu 2.10.0.post7,SOC_VERSION=950。
- 命令:`SOC_VERSION=950 AFD_BUILD_ASCEND_OPS=1 python -m pip wheel --no-build-isolation --no-deps . -w dist`
  (build-logs/build_b1.sh;坑:source set_env.sh 之后绝不能 unset PYTHONPATH,
  msopgen 在 CANN site-packages 里)。
- 产物:dist/vllm_afd_plugin-0.34.0rc2.dev7+g64633c1d8-cp312-cp312-linux_x86_64.whl,
  含 _C_ascend.so、_C_afd_async_mega.so、完整 OPP vendor 树
  (libafd_async_opapi.so + liboptiling + libcust_opsproto + 8 个 ascend950 算子内核)。
  坑(set_env 后两处):(a) pytest 必须在源码树外跑 —— worktree pyproject 的
  `pythonpath=["."]` 会用无 .so 的源码树遮蔽已装 wheel;(b) ASCEND_RT_VISIBLE_DEVICES
  必须升序,否则 runtime 直接拒绝(GetVisibleDevices error)。

## ③ 产物 SHA256 清单

见 artifacts/B1-SHA256.md(wheel 870d9359…;四算子 .o/.json、libafd_async_opapi.so、
_C_ascend.so、_C_afd_async_mega.so、liboptiling/libcust_opsproto 逐项)。
B2 运行时依赖的 DeepEP owner(非 PR 内容,自建):deep_ep-1.0.0+25b5153
(DeepEP-Ascend 25b5153e + deep_jit 65f51395,sha256 ed3654a1…;构建需 gcc-toolset-14
的 C++20 <format>、elfutils-devel;x86_64 容器用 cann-home 布局 shim 代替补丁)。

## ④ 四算子独立正确性验证(Host/Meta + 注册面)

- schema 注册(torch.ops.afd_async_op_lib,装置无关):四算子全部注册,arity 23/1、
  28/3、22/1、24/5,与 registrations.cpp 一致,别名标注正确(artifacts/B1-OPS-CHECK.txt)。
- CPU/Meta 测试(装 wheel 后,源码树外运行):meta_dispatch + meta_combine + experts
  33 passed;test_afd_async_build.py 20 passed(含 pinned_afd_async_git_blobs:
  47 个 pin 文件与上游 UMDK fee97356 逐 blob 一致);test_afd_async_harness.py 17 passed。
- 源码审查结论(§A ①):四算子的 Host Tiling 域检查、Device Kernel 交替位协议
  (publish_ready/wait_for_slot)、Round Ledger、Jetty 指针解引用(handle.h)、
  同步语义与超时(kTransferRunning/Complete/Failed + timeout_cycles + Host 120s)、
  shutdown(prepare_close → destroy 的 aclrtSynchronizeDevice 先行)自洽;
  UB 预算 kMaxPhysicalUbBytes=253952(950,非 910C 192KiB)在 tiling 中被尊重。

## ⑤ 2A2F / 4A4F 实卡结果:Gate B2/B3

**B2 (2A2F) verdict:部分通过 —— HCCL 4-rank 组网、DeepJIT 内核编译、
SymmetricMemory 分配、hcomm UBMEM 成员注册四层全部实测打通;端到端 roundtrip
阻塞在 DeepEP(第三方 owner 25b5153e)对 HCCL rank graph 的"多层级"硬假设
(`hccl.hpp:124: num_layers > 1`),本容器为单机 8-NPU 拓扑、无 supernode Clos 层,
结构上无法满足。阻塞点在第三方依赖,非本 PR 四算子问题。**

### 已实测通过的关键层 (attempt 5, 2026-12-01 16:18–16:25, devices {4,5,6,7})

构造链逐环证据(attempt5 全 4 rank 同点失败,日志 work/agentb-runs/b2/b2_2a2f_attempt5.log):

1. HCCL 4-rank 组网 init 成功(torchrun --standalone --nproc-per-node=4)。
2. **DeepJIT JIT 编译成功** —— run 环境 `ASCEND_HOME_PATH` 指向 cann-home shim 后,
   `find_ascend_toolkit`(bisheng/ld.lld/adv_api)全部通过,bisheng 实际运行,
   `jit.hpp:38` 不再报错(attempt4 的阻塞点就此修复)。
3. SymmetricMemory 分配 OK;`HcclCommGetHandleWithName` OK。
4. **`HcclCommMemReg`(hcomm UBMEM 成员注册)OK** —— 即 PR #676 四算子所依赖的
   通信资源注册面在本容器实测可用;缺失的 `/dev/ummu`、`/dev/ubcore`、
   `/dev/uburma/*`、`liburma*` **不致命**(通道经 libhcomm.so + HCCL group,
   不直接链接 urma)。
5. `HcclRankGraphGetLayers` 返回层数 ≤1 → DeepEP 断言 `num_layers > 1` 失败。

**更正**:此前协调记录曾写 "attempt4 AFDBuffer 构造成功" —— 不准确。attempt4
日志显示构造在 `jit.hpp:38`(DeepJIT 编译入口,位于 HCCLContext 之前)即失败,
未到 hcomm 注册;上述 1–4 的证据全部来自 attempt5(NPU-COORDINATION.md 已留痕更正)。

### 端到端 roundtrip:逐次尝试记录 (run 目录均在 work/agentb-runs/b2/,日志 b2_2a2f_attempt*.log)

| attempt | 失败点 | 根因 | 修复动作 | 结果 |
|---|---|---|---|---|
| 1 | 拒绝启动 | `ASCEND_RT_VISIBLE_DEVICES` 非升序(CANN debug plog 明示) | 脚本加 `sort -n` | 进入 attempt2 |
| 2 | `ModuleNotFoundError: deep_ep` | torchrun 解析到系统 python(venv --system-site-packages 无 torchrun 入口) | 改 `"$VIRTUAL_ENV/bin/python" -m torch.distributed.run` | 进入 attempt3 |
| 3 | HCCL `Config_Error(EI0016)` TLS 不一致 | 驱动侧 TLS:dev 0,1,2,3=enable;4,6,7=disable;5=无证书(按 disable)。原选 {1,3,4,6} 混用被 HCCL 拒绝。**驱动/固件属宿主机配置,按红线未修改(hccn_tool -s 禁用)** | 换全 disable 一致集合 **{4,5,6,7}** | HCCL init 通过 → attempt4 |
| 4 | `Ascend adv_api include directory was not found: {ASCEND_HOME_PATH}/aarch64-linux/asc/include/adv_api` | DeepEP 25b5153e 的 deep_jit(65f51395)`backend.hpp:find_ascend_toolkit` 硬编码 aarch64-linux 布局并要求 `bin/bisheng`/`bin/ld.lld`;本容器是 x86_64-linux 布局 | run 环境 `ASCEND_HOME_PATH=$W/deepep-src/cann-home`(shim:aarch64-linux→x86_64-linux 符号链接,bin/compiler/fwkacllib/lib64/opp/runtime 全指向真 CANN 9.3.0)+ `EP_JIT_CACHE_DIR=/root/deepep-jit-cache` | 见 attempt5 |
| 5 | `RuntimeError: Assertion exception (…/hccl.hpp:124): num_layers > 1`(4 rank 全部同一断言,发生在 `session.initialize → deep_ep.AFDBuffer(...)` 构造内) | DeepEP 25b5153e `HCCLContext` 在 `HcclCommMemReg` 之后调 `HcclRankGraphGetLayers`,硬断言网络层级数 >1。HCCL 官方头文件 `hccl_rank_graph.h` 明示:层级=[0]=server内(in-box UB mesh) + [1]=server间(supernode Clos) 的**多服务器两级拓扑**才返回 [0,1] 两层;DeepEP 自身注释同("0 = in-box UB mesh plane, 1 = supernode Clos plane")。**本容器是单机 8-NPU 拓扑,rank graph 只有 1 层,断言结构上无法满足** —— 属部署拓扑约束,非代码 bug:`EP_HCCL_NET_LAYER` 只能选择已存在的层,不能凭空造出 Clos 层;host 网络配置按红线不修改 | 无容器内修复手段(见下"停止理由") | **B2 迭代到此为止** |

### shim / JIT cache 来龙去脉(coordinator 要求记录)

- shim **不是绕过构建失败的 hack**,而是 x86_64 容器 vs DeepEP-Ascend 写死
  aarch64-linux 路径的**布局适配**:不改 DeepEP/deep_jit 一行源码(只读依赖),
  用目录符号链接让 `find_ascend_toolkit` 在 x86_64 容器内找到与 aarch64 目标机
  同构的 include/bin。同一 shim 已成功用于构建 deep_ep wheel 本身(B1 阶段)。
- `EP_JIT_CACHE_DIR` 是 DeepJIT 官方缓存开关;冷缓存首轮 JIT 编译耗时正常,
  勿因数分钟无输出判死。

### B2 结论性判据与停止理由

- 判据:rows 1+65 精确 BF16 roundtrip(rtol=0 atol=0)通过 → B2 PASSED。
- **停止理由(按收敛指令"每个剩余问题最多 2 次")**:最终阻塞点
  `num_layers > 1` 为 HCCL rank graph 拓扑属性,三重证据(hccl_rank_graph.h
  官方示例"server内/server间两级拓扑 → netLayers=[0,1]"、DeepEP 传输层选择器
  注释、CANN SDK 自身 urma_workspace_channels.hpp:258 对 layerNum==0 的容忍
  降级写法)一致表明它只在多服务器/超节点部署出现。容器内不存在任何可使单机
  rank graph 产生第 2 层的开关;唯一"绕过"是改 DeepEP 第三方源码(放宽断言),
  但那会令 B2 验证对象不再是上游 artifact,产生假阳性 —— 故按指令如实记录后停止。
- 责任归属:断言位于 DeepEP-Ascend 25b5153e(第三方 owner),**不在 PR #676 代码**;
  #676 四算子从未被触发(roundtrip 中它们在 owner 构造之后才执行),其注册面/
  schema/tiling 已由 B1 证实,接口兼容性结论(⑦⑧⑨)为静态分析、不受此影响。
- 后续建议(不在本任务范围):在多服务器 950 超节点环境重跑 attempt5 脚本
  (build-logs/run_b2_2a2f.sh 已带全部修复,可直接复用);或推动 DeepEP-Ascend
  对单层拓扑提供显式降级路径并上游评审其通道模型在 layer-0 的正确性。

### B3 (4A4F flash, 8-rank):未执行 + 原因

- flash 档需 8 卡(4A4F),NPU 2 全程被他人任务占用(pid 2832544),无法凑齐
  8 卡 TLS 一致集合;按收敛指令记"未执行",不计失败。
- 另注:attempt5 已证实单机拓扑撞 DeepEP `num_layers > 1` 断言,即便凑齐本机
  8 卡,flash 端到端同样需超节点环境(见 ⑩ 第 2 条)。

## ⑥ AFDBuffer 资源生命周期分析

见 artifacts/B-LIFECYCLE-AFDBUFFER.md。要点:构造期一次性注册(两条 HCCLContext
payload+control,hcomm UBMEM 通道按 (peer,AIV) 分组;from_blob 借用注册缓冲;
context 一次打包全局同序),运行期零分配(所有事务状态落在注册窗口),destroy
先 aclrtSynchronizeDevice 再逆序清理(combination_registration→payload_context→
control_context,阶段打点)。**AFDBuffer 不直接链接 urma**(liburma 只在 bucket/ep 老路径),
通道经 libhcomm.so + HCCL group —— 本容器缺 /dev/ummu、/dev/ubcore、/dev/uburma/*
是否致命取决于 hcomm 路径,实卡实测是 B2 第一关。生命周期类型:会话级、Host 节奏
(eager),与 MR869 的常驻图(设备自驱、跨 epoch)本质不同。

## ⑦ 七行接口映射表

见 B-MAPPING-REPORT.md(owner 12 窗口名 12/12 逐一同名;payload 行记录字段族一致
但 512B vs 32B 对齐、A 侧不发布 MR869 期望的 refs/counts/prefix 表;账本 64B/slot +
0x41465431 vs 128B/lane + 0x43525331 两套协议;驱动方 Host eager vs 设备自驱 persistent)。

## ⑧ 能否直接接入 Persistent Graph:不能(结论+证据)

5 条源码证据:① 算子栈不同(mk_ascendc vs afd_async_op_lib,tiling/内核体完全独立);
② 驱动方不同(MR869 图内 AICPU RowTask 自驱;#676 F 侧由 Host Python 循环
ffnPoll/ffnScheduler 推进,session 拒绝非 eager;设计文档自证 "Graph replay …
require separate device evidence");③ 控制面协议两套 magic/状态机互不互认;
④ 集成缝是双方明示的 —— 插件连接器 prepare_megaffn_service() 现状 raise
NotImplementedError("Real CAM service bindings must be supplied by the
communication integration"),MegaFFNServiceBackend.build() 按名消费绑定,
即唯一注入口已预留、#676 尚未实现;⑤ jetty_ptrs 同名不同义恰好构成传输层可替换
挂接点(MR869 LocalGmTransport 描述符 vs #676 HcommJetty ChannelEntity* 表)。
#603 融合 Mega 算子与 #677(V4-Flash 接入)同样不含 MR869 绑定,不构成反例。

## ⑨ 最小适配方案(不破坏 MR869 现有实现)

在 afd-plugin 侧实现 prepare_megaffn_service() 返回 MegaFFNServiceBinding:
owner 直接由 AFDBuffer 的 12 个注册窗口映射(名字已对齐);A 侧按 MR869 行格式
发布 token 记录 + 补 refs/counts/prefix 表 + 128B/lane control 账本(纯 Host 可构造,
fixture 已示范);jetty_ptrs 给 LocalGmTransport 形式描述符(单机立即可跑,正式跨卡
时换 #676 已验证的 HcommJetty 资源 —— 正是 MR869 预留的缝);service_status_record
按 MR869 结构落位 completion 窗口。MR869 Python/内核与 #676 四算子内核零改动。
注意:普通 eager roundtrip 不算 Persistent 集成成功,必须走 submit_service() 图重放。
风险:行对齐按 fixture 保持 32B 最稳;绑定态下不调用 compileFFN*/ffnScheduler
(MR869 为唯一驱动);跨卡远端读实验未覆盖。

## ⑩ 未解决的问题

1. ~~B2 前置风险(构造期 hcomm UBMEM 注册 vs 缺失的 /dev/ummu、/dev/ubcore、
   /dev/uburma/*、liburma*)~~ **已实测解决(attempt5)**:`HcclCommMemReg`
   (UBMEM 成员注册)成功,缺失的 urma 设备节点/库不致命 —— 详见 ⑤(含对
   attempt4 结论的更正)。
2. **[新阻塞,详见 ⑤]** DeepEP-Ascend 25b5153e `HCCLContext` 硬断言
   `num_layers > 1`(hccl.hpp:124):要求 HCCL rank graph 含 server内+server间
   两级网络层(hccl_rank_graph.h 官方语义),即**多服务器/超节点部署**。
   本容器为单机 8-NPU,`HcclRankGraphGetLayers` 返回 1 层,AFDBuffer 构造
   无法完成 → 端到端 roundtrip 在单机环境结构性不可达,需超节点环境重跑
   (脚本已就绪),或推动上游对单层拓扑提供显式降级路径。此为第三方 owner
   约束,PR #676 四算子与其 12 窗口设计(⑥⑦)不受影响。
3. 4A4F Flash 8-rank 需 8 卡,本容器 NPU 2 有他人任务(pid 2832544, 18GB),
   B3 未执行 —— 且即便凑齐 8 卡,同卡单机拓扑也会撞上第 2 条的多层级断言,
   flash 端到端同样需超节点环境。
4. DeepEP owner 构建适配(x86_64 容器):cann-home 布局 shim 未回馈上游 ——
   上游 setup.py 写死 aarch64-linux 路径,x86_64 开发环境需要同等适配;
   DeepJIT find_ascend_toolkit 硬编码 aarch64-linux + bin/bisheng,run 期
   同样需要 shim + EP_JIT_CACHE_DIR(来龙去脉见 ⑤)。
5. MR869 绑定层仅为设计,未实现未验证(⑨);行对齐 512B↔32B、双层调度仲裁、
   跨卡 LocalGm→远端读替换,均需后续实验分支验证。
6. reference pipeline(DeepEP 独立管线,aclnn 名字翻译)未跑 —— 与 roundtrip
   互为独立证据,时间盒内以 roundtrip 为准。

## ⑪ 许可证来源(待确认事项)

- 插件主体 Apache-2.0(LICENSE 头部)。
- 四算子 + afd_async 共享头 + afd_async 绑定:MIT,Huawei 2025/2026 版权
  (每个 kernel .cpp 与 context.h 等 SPDX 标注)。
- 上游来源链(README + LICENSE §Third-party):
  a) 内核源 pin = openeuler/umdk @ fee97356(47 文件,39 原样 blob)—— LICENSE 记
     MIT (Huawei 2025);
  b) device 头谱系 = deepseek-ai/DeepEP-Ascend @ 3b25377d(native Ascend helpers/EP
     适配)+ AFD fork @ 19fe6b7/8757a68d —— **"Proposed Third-Party Notice (Pending
     Upstream Confirmation)":拟用 DeepEP-Ascend PR #25 的 MIT 文本(revision
     f4060fae),该 PR 仍 open,对所指 revision 的适用性待确认 —— 这是明确的
     待确认事项**;
  c) B2 运行时 owner = puxiaokun3721/DeepEP-Ascend @ 25b5153e + deep_jit @ 65f51395
     (仅本地实验依赖,不入 PR;其上游同源 DeepEP,许可同 b 项待确认)。
- CANN 9.3 工具链产物(OPP 算子包、runtime)按其自带 OSL v2.0 条款,分发 wheel
  时需保持 vendor 树内的华为版权声明与 CANN 依赖声明。

---
执行纪律:实卡阶段严格遵守 NPU-COORDINATION.md 认领/释放留痕;NPU 2 他人任务
(pid 2832544)全程未触碰;未 push 任何分支;未修改 MR869/#683/#677/主工作区。

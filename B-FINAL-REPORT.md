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

【待 B2 运行结束后填写】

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

1. B2 前置风险(构造期 hcomm UBMEM 注册 vs 缺失的 /dev/ummu、/dev/ubcore、
   /dev/uburma/*、liburma*):只能实卡实测,结果见 ⑤。
2. 4A4F Flash 8-rank 需 8 卡,本容器 NPU 2 有他人任务(pid 2832544, 18GB),
   B3 能否跑取决于其释放;只做 2A2F 则 B3 记 blocked。
3. DeepEP owner 构建适配(x86_64 容器):cann-home 布局 shim 未回馈上游 ——
   上游 setup.py 写死 aarch64-linux 路径,x86_64 开发环境需要同等适配。
4. MR869 绑定层仅为设计,未实现未验证(⑨);行对齐 512B↔32B、双层调度仲裁、
   跨卡 LocalGm→远端读替换,均需后续实验分支验证。
5. reference pipeline(DeepEP 独立管线,aclnn 名字翻译)未跑 —— 与 roundtrip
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

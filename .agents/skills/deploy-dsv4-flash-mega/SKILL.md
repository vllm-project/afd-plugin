---
name: deploy-dsv4-flash-mega
description: 在单机 Ascend A5 上用 CAMAsyncMegaAFDConnector 拉起原生 MXFP4 DeepSeek-V4-Flash，优先使用 4A4F 八卡 recipe，检查多 token 推理，并按需做 prefill 压测。用于异步 Mega 三算子方案；四算子 Async CAM 和 DSpark 使用各自的部署流程。
---

# DSV4 Flash Async Mega 部署

以下部署依赖 `b5454a3a` 的 CANN 实现。当前分支仅支持 [DeepGEMM 单算子验证](../../../docs/npu/MEGA_QUALIFICATION.md)，尚未接入模型。

直接使用仓内 [Mega recipe](../../../recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/README.md)，
启动参数以 recipe 为唯一维护位置，不在 skill 下复制一套脚本。
当前环境基线见 [安装说明](../../../docs/installation.md#ascend-npu-installation)，
算子构建和接口约束见 [Mega guide](../../../docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE.md)。

## 准备

从用户指定的节点、容器和安装环境检查模型目录、八张已分配的 A5 卡、通信 IP/网卡、
空闲端口和新的日志目录。确认实际导入的 afd-plugin 来自目标 checkout，原生扩展和私有
OPP 已一起编译安装。初始化该环境的 CANN；沿用机器实际需要的 HCCL 初始化设置。
源实验使用过站点自定义 `hccl_ub`，其定义未收录；需要它的机器先查已有环境，避免猜测参数。
只生成命令时允许保留明确的待填项；执行部署前补齐必需值。

模型使用原生 MXFP4 路由专家，激活 BF16；由 checkpoint 选择量化。
两侧 eager MRV2、关闭原生 fused MC2，Attention 执行路由和共享专家。
DBO 只开在 Attention，FFN 是一个共享窗口、一个执行 lane；不要给 FFN 加 DBO 或
创建两套服务去绑定两个 ubatch。此 recipe 不启用 DSpark/MTP、graph 或 P/D KV 传输。

## 选择入口并启动

从仓库根目录设置 recipe README 中的 `MODEL_PATH`、`COMM_IP`、`NIC_NAME`、
`ATTN_DEVICES`、`FFN_DEVICES` 和全新的 `LOG_DIR`。

- 默认：`recipe/npu/CAMAsyncMegaAFDConnector/deepseek_v4_flash/prefill_decode_colocation/4a4f_eager_dbo_dp4tp1.sh`。
  Attention DP4/TP1、FFN EP4，DBO 开，16K batch-token budget、64K context。
- 用户要 TP2：同目录 `4a4f_eager_dbo_dp2tp2.sh`，Attention DP2/TP2 且 FlashComm1 开，
  FFN 仍为 EP4/TP1。切换拓扑使用新的日志目录。

先执行 `bash <入口> --dry-run` 核对设备、命令、DBO 归属和量化配置，再执行入口。
脚本以前台 supervisor 保持服务存活；需要跨工具调用持续运行时，使用持久会话或将
supervisor 后台启动并记录其 PID。两个角色必须都提交后才等待 Attention `/health`，
HCCL 初始化需要对端参与。FFN HTTP ready 不作为验收条件。

按本次启动时限观察日志；角色提前退出或启动超时，保留首次错误并定位原因。
用户只要求拉起服务时，不自动跑完整性能矩阵或 GSM8K。

## 验证与清理

使用 recipe 的多 token 请求检查输出、终止原因及服务继续存活，再检查两侧错误日志。
设置 DBO 开关及一次请求成功，不能替代实际双 ubatch 执行证据。
需要完整验收时使用 [独立 Mega 测试矩阵](../../../docs/npu/MEGA_QUALIFICATION.md)；
pytest 会另起服务，先停止现有占卡实例。

测性能时取得整个共享通信域的独占时段，使用 recipe 中的 reservation guard，
核对角色卡号与 guard 一致。冻结数据集、保存 hash，使用同样的请求数、RPS、
batch-token budget 和 context 做比较；外来进程或监测失败使测量无效。
当前 [950DT 四卡记录](../../../docs/support.md#ascend-950dt-results)仅覆盖 2A2F TP1 功能验证。
本次八卡部署需独立验证，早期 4A4F 和 0.34 的 2A2F 数据保留原有版本范围。

结束时按用户要求保留或停止服务。停止只向本次 supervisor 发 TERM，等待它清理自己的
进程组，再检查 `npu-smi`；有残留先核对其归属，不能使用全局 `pkill`。
交付实际 commit/运行环境、卡号与拓扑、启动命令、日志目录、端点、已验证请求和剩余验证项。

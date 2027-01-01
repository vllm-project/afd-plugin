# vect7 + A6 双仓基线复验

2027-01-01，北京时间。采用整理版双轮结果 **44.495 ms**。详见[归档指标和构建哈希](evidence.json)。原始数据与权重保留在受控环境。

## 正式性能

单机 8 张 Ascend 950，DeepSeek-V4.1-Flash 40 层真实权重。PA 双窗占 0、2，DA Whole FULL 占 1、3，四个 MegaFFN Rank 占 4–7。关闭 DSpark 和全部 Profiling。沿用 16,384 输入、1,024 输出、25 条不同请求、2.6 req/s。每个复验实例独立冷启动，1 次预热请求后连续两轮正式负载，每轮均达到 25 路在途。

| 版本 | 业务 TPOT ms | 纯 Decode ms | PD 混跑 ms | TTFT s | 输出 tok/s | 流式 P95 / P99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| g01p64f 复验均值 | 49.280 | 44.741 | 74.224 | 11.600 | 349.258 | 81.958 / 99.729 |
| vect7 两轮对照 | 44.612 | 42.032 | 57.978 | 11.290 | 367.987 | 62.742 / 66.726 |
| vect7 + A6 初测 | 43.964 | 41.293 | 57.158 | 11.230 | 371.873 | 62.480 / 66.337 |
| 同版独立冷启动 R1 | 43.649 | 40.819 | 57.241 | 11.304 | 373.484 | 62.121 / 65.833 |
| 同版独立冷启动 R2 | 44.247 | 41.581 | 57.578 | 11.147 | 371.315 | 62.244 / 66.383 |
| 同版独立冷启动均值 | 43.948 | 41.200 | 57.409 | 11.225 | 372.399 | 62.183 / 66.108 |
| 归档代码冷启动 R1 | 44.366 | 41.740 | 57.270 | 11.284 | 369.084 | 62.267 / 66.473 |
| 归档代码冷启动 R2 | 44.624 | 42.314 | 57.145 | 11.489 | 366.018 | 62.603 / 66.529 |
| **归档代码均值** | **44.495** | **42.027** | **57.207** | **11.386** | **367.551** | **62.435 / 66.501** |

g01p64f 最初单轮 48.436 ms，本轮用其复验均值 49.280 ms 做对照。中间阶段 N40 为 46.564 ms，加上 Live QS 等调整为 45.840 ms。各阶段来自不同运行，不能相加归因。

每轮业务 TPOT 取 25 × 1,023 个客户端相邻流式间隔的均值。PD 按 PA 在途切分。纯 Decode 从最后一次 PA 完成与最后一个首 token 两者中的较晚时刻起，到第一条流结束。另有过渡段与收尾段。表内跨轮指标取两轮算术均值，P95/P99 也按轮取均值。吞吐含首 token 等待时间。

原版两轮均值比 vect7 低 0.664 ms，接近初测。整理版比 g01p64f 复验低 4.785 ms（9.71%），比 vect7 低 0.117 ms（0.26%）。整理版相对 vect7 的混跑间隔下降 0.771 ms，纯 Decode 仅下降 0.005 ms，TTFT 增加 0.096 s，吞吐少 0.436 tok/s。两轮业务差 0.259 ms，大于对照均值差。保留 vect7 + A6，按 44.495 ms 归档。现有样本支持原版收益复现，不足以承诺整理版稳定节省 0.66 ms 或将所有差异归因于双流。

## 独立 Profiling 与实际计算重叠

另起实例，使用相同生产路径和负载，额外开启长窗口采集、路由记录与 MegaFFN 内部打点。该次时延不进入正式表。PA0 导出 688,590 条 Device TASK，DA0 导出 5,528,620 条。PA1、DA1 缺少 FFTS 原始切片，覆盖状态为 PARTIAL_TASK。四个 F 均有内部记录。以下重叠结论限定在 DA0。

按 source、generation、layer、window 关联 A/F，共 138,000 个逻辑事务和 552,000 个四 F 成员。合并后 540,915 个实际 lease，其中 534,725 个有数据，6,190 个空路由。四 F 的 pending、missing、unlinked 和 nonempty_missing 均为 0。PA 处理 25 × 16,383 × 40 个 token-layer，DA 处理 25 × 1,024 × 40 个。六路有效专家路由合计 104,442,000 行。

以相邻两层上一次 CombineRecv 结束到下一次 DispatchSend 开始为窗口。用 kernel_details 的算子类型和权重形状识别投影，按 device、stream、task ID 和纳秒起点连接 task_time，校验持续时间偏差不超过 2 ns。仅统计不同流上矩阵任务执行区间的交集，对同窗口交集取并集。排除通信、同步和主机提交。三个阶段分开统计，不含边界和爬升段。

| DA0 阶段 | vect7 命中 / 窗口 | 归档代码命中 / 窗口 | 命中率 | 矩阵交集 µs/窗口 | 扩至 KV 相关算子 µs/窗口 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PD 混跑 | 0 / 19,997 | 7,303 / 20,363 | 35.86% | 6.920 | 17.370 |
| 满并发纯 Decode | 0 / 20,457 | 4,026 / 20,101 | 20.03% | 6.764 | 18.001 |
| 收尾 | 0 / 20,463 | 6,748 / 20,818 | 32.41% | 6.875 | 17.432 |

对照与归档版分别匹配 208,077 和 209,437 条目标投影记录，未关联均为 0。归档版 18,077 / 61,282 个窗口存在 Q-B 与 KV 矩阵任务的设备执行重叠，40 层均有命中。最后一列进一步计入 KV norm、RoPE 和 cache 写入等设备算子，包含前一列，不能相加。分母均含未命中窗口。Device TASK 区间证明了设备端任务并发，无法据此推断逐周期 AIC 占用或直接计算业务收益。

## 版本和跨仓依赖

| 组件 | 复现用代码提交 |
| --- | --- |
| AFD-plugin [#829](https://github.com/vllm-project/afd-plugin/pull/829) | `baa0973a2f4485197443a44d0a9cb7db8aafc947` |
| MegaFFN / MegaKernel | `eda5dec3c644c68f7c7a05df4dea323fdfb83ba9` |
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| vLLM-Ascend | `7dcdb690caf879a17ab07382880d5773f5202e20` |

按表中提交配对。两仓随后的文档提交不参与编译。两个上游仓保持不变。回到 g01p64f 时成对选用 AFD `b3023cce4d4168bd17ded9aa128d4dd657f52886` 和 MegaFFN `4aa9e915209ea90b987b1d4b79c6d9e1c6d087a7`，重新构建并重新启动全部角色，避免混用旧 callback、算子包和 AICPU overlay。

本次正式构建的 MegaFFN 临时提交为 `05ef51b0d8a588509e17e4dec9788b383459f43c`。与表中发布提交对比，差异仅在测试文件，生产源码相同。发布树为 `232be844951fc26d9873d26d8542ccfb9da618c9`。AFD 运行时 177 个源文件逐项校验，沿用 g01p64f 公共算子及原生扩展。本轮未对文档提交重新构建，也不要求不同构建目录产生字节相同的二进制。复现时以本次构建清单校验加载文件。

## 实现和生效条件

- MegaFFN 在满足条件的 40 层多窗 V2 服务中把原始周期从 8 扩到 40 个 publication，扣除当前偏移后最多再补 2 个。该路径要求单片覆盖 max_tokens、max_tokens ≥ 34、PA stride 有效且无 batch wait。这个周期计量发布记录，业务并发仍为 25。Live QS 排除无效向量尾段，阻止失败的 callback 链跨事务复用。
- vect7 按实际 Quant、GateUp、SwiGLU、Down 依赖连边。一个 SwiGLU tile 等齐对应的 GateUp 输入后即可继续。要求 span、任务和 slab 一一对应、M 按 16 对齐且依赖宽度合法。无法满足时保留整矩阵依赖。**既有的 managed DA 分块向量前缀要求 `MK_CAM_D_VECTOR_SPANS=QS` 和有效 spans**，缺失或仅开启 Q 或 S 的配置会被拒绝。这个准入检查与 DAG 布局回退分开。
- A6 只在合格的 V4.1 DA FULL 路径上复用 DSA 侧流。保留原对象和权重，仅将合格的 attention 实例切换到插件子类。TP、PP、PCP、DCP 均须为 1。PA、LoRA、投机解码、序列并行 MoE、冲突的 DBO 或已有多流等不进入该路径。逐层和逐批继续检查实现类型、metadata 和缓存写入要求。未通过检查时使用原实现。没有新增用户开关。
- 主流计算 Q，侧流处理 KV 和适用的 indexer 投影。兼容的二维 BF16 输入共享一次量化。KV 完成后才做 Q RoPE，后续 indexer 按事件依赖执行，返回前主流等待侧流。此处依赖指定上游版本的 DSA 内部接口，升级后应复核流、事件和缓存顺序。

## 构建与运行参数

Linux AArch64，Ascend 950，CANN 9.3.0，Python 3.12.13，CMake 4.4.5，GCC 12.3.1，ccec 15.0.5。使用隔离的 build、output、aicpu 和缓存目录。正式参数由 AFD-plugin 文档内的构建模板生成。

```bash
bash build.sh --platform A5 --profile ffn-service --with-cam-v2 \
  --cann /usr/local/Ascend/cann-9.3.0 --build-dir "$BUILD" \
  --output-dir "$OUTPUT" --aicpu-overlay "$OVERLAY" --jobs 4
# CMake 配置项
# -DMK_CAM_V2_SLOTS:STRING=4 -DMK_CAM_V2_FFN:STRING=4
# -DMK_CAM_V2_HIDDEN:STRING=5120 -DMK_CAM_V2_MXFP8:BOOL=OFF
```

上述命令展示构建参数。实际使用带 CMake 参数和 CATLASS 校验的 `build-mega.sh`，设置 `JOBS=4`、`ENABLE_PRE_DISPATCH=OFF`。这里的 `--profile ffn-service` 选择构建目标。正式测速不启用性能采集。F 进程使用 `MK_CAM_GMM_P_MIN_N_GROUP=4,10`、`MK_CAM_GMM_D_MIN_N_GROUP=3,4` 和 `MK_CAM_D_VECTOR_SPANS=QS`。PA、DA 均无专用实验开关。

## 验证范围和精度边界

- 两次独立复验各有 50/50 条非空响应与 g01p64f 的对应文本完全一致。每条 1,024 个流式输出块，结束原因为 length。每次含预热共 51 组独立 PA/DA 请求。整理版两轮均无超过 100 ms 的客户端流式间隔。
- 整理版受控停机后 8/8 个 worker 正常退出、4/4 个 F 排空、两个 DA 释放检查通过。PA、DA、FFN 三组服务退出码全为 0。未使用强杀。
- AFD-plugin CPU 单测在固定上游和禁用设备自动加载的环境下运行，`python3 -m pytest -o addopts= -q $(find tests/unit -name '*v41*.py')`，889 通过，17 项警告。
- MegaFFN 在 tests/unit 下执行 `python3 -m unittest test_unified_mega_ffn_callback test_cam_matrix_tiles test_cam_schedule_poll test_cam_service_runtime`，92 通过。另执行 `python3 -m unittest test_cam_vector_flow`，10 通过，包含实际 C++ 图构建和依赖验证。发布前测试文件调整后再次通过这 10 项，不重复计数。
- **专项精度未验收**。本次检查覆盖固定合成请求的最终文本、传输和资源回收，未验证逐层张量、logits、其他输入分布或其他软件版本。不表述为全模型精度达标。

## 重建和复验

1. 沿用 [g01p64f 的环境与依赖目录](../g01p64f/README.md#复现步骤)，**单独指定新的 AFD_ROOT**。需要独占的 8 卡机器、授权模型、同一 tokenizer、公共 V2 算子、离线依赖、已通过的预检凭据及单独保存的旧版输出。路径在容器内外相同。设置 `AFD_ROOT AFD_MODEL AFD_VENV AFD_HOST_ENV AFD_CONTAINER AFD_CID AFD_GUARD`。当前文档所在目录记为 `DOC`。渲染时保留旧模板中的 g01p64f、ip64fm 等目录名，禁止将它们指向已有测量目录。
2. 在空根目录下运行以下命令。按上表代码 SHA 检出两个仓，在上一个文档的第 2 至 4 步所列目录准备源码、依赖、AFD 运行包和输入。用下方的 prepare 替代单独调用 render.py。用下方的 JOBS=4 构建一次 MegaFFN。AFD 侧沿用 `AFD_CAM_V2_ONLY=1`，设置 `AFD_CAM_V2_DEEPEP_SOURCE`、`ASCEND_HOME_PATH` 和 `TORCH_NPU_PATH`，调用 `build-afd.sh pybind` 或复用已校验的同版原生包。新代码中的两个 Python 文件必须一并部署。

```bash
set -euo pipefail
export W="$AFD_ROOT/work"
DOC="$(pwd -P)"  # 当前目录为 docs/benchmarks/vect7-a6
python3 "$DOC/reproduce.py" prepare
# 完成上述源码检出、离线准备后，在构建环境执行
JOBS=4 bash "$W/g01p64f/build-mega.sh"
# 将 AFD 运行包放入 $W/g01/stop_g01p64f/runtime 后执行
python3 "$DOC/reproduce.py" bind
```

3. bind 校验构建清单、真实通信、overlay 及 AFD 源码，并写入新库的哈希。历史证据文件改名为 historical-*，仅用于追溯旧基线。核对 `experiment.json`、`launch.py`、输入哈希和独占状态。在宿主机执行以下命令，`REFERENCE` 是保存在其他目录的原始 g01p64f/run，含 25 条 reqNN.output.json。

```bash
cd "$W/g01p64f"
bash start.sh
python3 check_stop8.py run
python3 check_release.py run
python3 "$DOC/reproduce.py" report "$REFERENCE"
```

4. 首轮保存在 `run/round1`，第二轮在 `run`。在新建的 `metrics1` 和 `metrics2` 中分别检查客户端结果。核验运行中 worker_maps、实际加载的 libmega.so 与 libmk_cam_service_ops.so、构建清单、51 组唯一请求 ID、4 个 F 排空、三组服务退出和卡占用。脚本不提供私有环境、权重、原始输出或设备工具。复现辅助脚本已分步检查，正式测试使用同负载的受控启动器，尚未在另一台干净机器上从零执行整套文档。

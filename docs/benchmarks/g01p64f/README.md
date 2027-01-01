# g01p64f | AFD + FULL Graph + MegaFFN

> 这是历史单轮结果。复现旧版请固定 AFD `b3023cce4d4168bd17ded9aa128d4dd657f52886` 和 MegaFFN `4aa9e915209ea90b987b1d4b79c6d9e1c6d087a7`。新版双轮复验见 [vect7 + A6](../vect7-a6/README.md)。

2027-01-01 北京时间，单机 8 张 Ascend 950，DeepSeek-V4.1-Flash 40 层真实权重。PA 双窗、DA Whole FULL、4 个持久化 F Rank。无 DSpark，关闭全部 Profiling。以下为一次正式运行，基线用于后续 40 ms 攻关。

## 性能与验收

| 指标 | g31vdwhole | g01p64f |
| --- | ---: | ---: |
| 整体业务 TPOT (ms) | 84.42 | **48.436** |
| 纯 Decode TPOT (ms) | 60.32 | 43.747 |
| PD 混跑 TPOT (ms) | 278.25 | 73.914 |
| 输出吞吐 (tok/s) | 194.44 | 355.487 |
| 平均 TTFT (s) | — | 11.359 |
| 流式间隔 P95 / P99 (ms) | — | 81.307 / 96.872 |
| 最后一个 PA 完成时间 (s) | — | 30.020 |

整体 TPOT 降低 42.6%，吞吐提升 82.8%。25/25 个正式请求完成，每个请求输入 16384 token、输出 1024 token。另有 1 个预热请求。客户端以 2.6 req/s 开环发起，最大并发 25。对 25575 个相邻输出间隔取算术平均，P95/P99 使用 inclusive 插值。吞吐为 25600 除以首个请求启动到最后一个请求结束的秒数。TTFT 从请求启动算到首个输出。

| 客户端阶段 | 间隔数 | 均值 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| PA 未完成 | 4752 | 73.914 | 97.123 |
| 25 路纯 Decode | 15685 | 43.747 | 45.179 |
| 过渡 | 172 | 44.431 | 51.437 |
| 尾段 | 4966 | 39.003 | 43.602 |

纯 Decode 窗口从最后一个首 token 和最后一次 PA 完成两者中的较晚时刻开始，到最早结束的流为止，持续 27.482 s。混跑按客户端 PA 在途区间判定。阶段边界只反映客户端时序。跨轮波动尚待复验。

**精度专项未验收。** 25 条非空输出文本与 g31vdwhole 逐条完全一致，仅覆盖本次固定合成输入。8 个 worker、26 次 KV 事务和 4 个 F 的排空检查通过，三组服务退出码均为 0。原始请求、输出、日志和模型保存在受控环境。

## 版本与构建来源

- AFD-plugin 使用本分支提交，基于 cf718418f6ce305fc69cb92b560abea5267d48bc。6 个 Python 文件含双窗、停机记录和 DA 回收保护，另有 1 个 CAM owner C++ 文件。运行目录的 176 个源码文件逐一比对见 [afd-sources.sha256](afd-sources.sha256)。原生构建树的 697 个核对文件中，engine_core.py 和 attention_model_runner_v2.py 在构建后叠加运行补丁。
- MegaKernel 分支 goal/g01p64f 对应 4aa9e915209ea90b987b1d4b79c6d9e1c6d087a7，基于 db79220b6e22270a398ebcba4d05eeb6fb80bd4c。实测提交 8f1c8c344ee340edbbb1cdca902a5880978be6b6 与发布提交的 Git tree 均为 29dbfe27037d78d37c78b83f40acbdbe17be36f4。
- vLLM 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca，vLLM-Ascend 7dcdb690caf879a17ab07382880d5773f5202e20，DeepEP f5ea3045ba7f5c181b10f804f1eabd572db7b431。CATLASS A5 gitlink 1e0503c9f1cfd1098ab9d529b7eb7173a1df1bb8。
- AFD 的 _C_ascend 来自 dual1 的 pybind 构建。V2 opapi 和 _C_afd_async_mega 沿用公共运行包，原生基线 cf544707。MegaFFN 使用 A5、ffn-service、CAM V2、真实网络传输和 DispatchRecv。PA / DA slab 分别为 64 / 16 行，P / D GMM 分组为 4,10 / 3,4，D 向量区间为 QS。
- [evidence.json](evidence.json) 保存原始封存值、4 个实际加载库的 SHA-256、AICPU 与 CMake 文件哈希。原始脚本清单在哈希前将 g01p64f 替换为 @ROUND@。模板将私有路径和容器标识参数化，MegaFFN 构建检查改用发布分支与 tree。渲染结果有独立的 sha256sums。构建目录和路径变化可能影响二进制哈希，复建需另行登记。

## 复现步骤

在独占的 Linux AArch64 8 卡环境内使用 CANN 9.3.0、Python 3.12.13、匹配的 torch / torch_npu、pybind11、cannbotdsl 和已安装的 vLLM 插件入口。需要获授权的原始 40 层模型目录、公共 AFD 算子包、CATLASS 离线包、DeepEP 和 MX 源码。模型 tokenizer.json 应匹配 evidence.json 的 tokenizer_sha256。容器内外使用相同绝对路径。所有路径使用无空格的绝对路径。

1. 在宿主机设置 AFD_ROOT、AFD_MODEL、AFD_VENV、AFD_HOST_ENV、AFD_CONTAINER、AFD_CID、AFD_GUARD。分别对应实验根目录、权重目录、Python 虚拟环境、私有环境文件、服务容器名、完整容器 ID、需要检查并发启动的其他容器名。环境文件导出 RUN_HOST_IP、HCCL_SOCKET_IFNAME 和 MODEL。执行 `python3 render.py` 创建全新的 $AFD_ROOT/work/g01p64f。渲染只写配置。确认 8 卡独占且无其他任务启动，保留原始 watcher 的所有权和端口检查。
2. 以下路径相对 $AFD_ROOT/work。将 AFD 分支检出至 g31/pa/dual1/src，在源码根执行 `sha256sum -c "$W/g01p64f/afd-sources.sha256"`。MegaKernel 检出至 g01/ip64fm/mk，构建目录为 g01/ip64fm/work。将原始 catlass_a5.tar 和随附的 catlass_a5.sha256、catlass_a5.gitlink 放入该构建目录的 deps，验证后解包至 deps/catlass_a5。将上游源码放在 deps/pinned/vllm 和 deps/pinned/vllm-ascend，运行依赖放在 deps/framework 和 deps/dsl。
3. 在独立构建环境中执行 `bash "$W/g01p64f/build-mega.sh"`，由构建脚本生成 output、build、aicpu。AFD 构建侧设置 W=$AFD_ROOT/work、AFD_CAM_V2_ONLY=1、AFD_CAM_V2_DEEPEP_SOURCE、ASCEND_HOME_PATH、TORCH_NPU_PATH。将 MX 源码绝对路径写入 logs/mx-qualified.txt。准备 build/v1.RkgI5Dra/afd_plugin/_cann_ops_custom 和 g31/scratch.*/home 下的独立 HOME。按 build-afd.sh 的隔离环境检查，在 AFD 源码根执行 `bash "$W/g01p64f/build-afd.sh" pybind`。将 afd_plugin 连同公共 V2 vendor 包、公共 _C_afd_async_mega 和构建所得 _C_ascend 放入 g01/stop_g01p64f/runtime/afd_plugin。原始二进制复用时逐项校验 evidence.json。
4. 在容器内将 distinct_prompts.py 放在 g31/tool，执行 `python3 g31/tool/distinct_prompts.py`，生成 g31/diverse/ids.json。launch.py 会校验 26 条输入和哈希。PA 使用卡 0,2，DA 使用 1,3，F 使用 4–7。端口、Graph 捕获尺寸、调度参数和 KV 设置以 launch.py 为准，工作负载见 workload.json。
5. watcher 要求同环境的 p31_bperf1/run/bench.ok 预检凭据。保留实际成功的预检结果。宿主机在 g01p64f 目录执行 `bash start.sh`，校验容器、导入路径、启动计划和脚本哈希。成功后执行 `python3 check_stop8.py run`、`python3 check_release.py run` 和 `python3 metrics.py .`。阶段结果存入 business 目录。使用新的独立根目录进行下一次复验。

本次发布对照了已有的实测源码、构建及运行证据，并从原始客户端数据重新计算指标。新环境的完整重建和整网复跑尚未执行。

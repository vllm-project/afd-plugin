# MegaMoE 单层每条路由卡时

## 场景

测试使用同一 Ascend 950DT 容器。原版为镜像内 `deep_gemm`，异步版从独立的 64K 测试构建加载 `afd_deep_gemm`。脚本只测合成单层，H=5120，I=2304，384 个 FP4 路由专家，一个 FP8 共享专家，预量化输入，Top6，clamp=10，路由权重乘 1.5。均衡路由，所有 token 的 6 条路由均有效。计算包含共享专家和归约，分母只计 Top6 路由。不包含上游激活量化、Gate、Attention、CP 切分、加载、编译及分配。

T 指每个输入 rank 的实际行数。默认 128 到 65536，每次翻倍。每份完整输入独立提交，每张 A 一次发送 T 行。每对含两份，表中按一份归一化。

| mode | 物理卡 | 每份输入 | 每份路由数 | 每F处理逻辑DP次数 | 每次每专家有效行数 |
|---|---|---:|---:|---:|---:|
| ep4 | 同步 DP4 EP4 | 4T | 24T | 1 | T/16 |
| ep8 | 同步 DP8 EP8 | 8T | 48T | 1 | T/8 |
| cp4 | 异步 DP1 CP4 + EP4 | 4T | 24T | 1 | T/16 |
| cp2 | 异步 DP2 CP2 + EP4 | 4T | 24T | 2 | T/32 |
| cp1 | 异步 DP4 CP1 + EP4 | 4T | 24T | 4 | T/64 |

以 T 相同的行比较每个输入 rank 的固定负载。若要固定整组输入量，将异步 T 和同步 EP8 的 T/2 配对。这样每个专家的总行数一致，EP8 每卡只有 48 个路由专家。两种配对都保留在 comparisons.csv。固定整组输入不保证 token 内容完全相同。EP4 的两套确定性输入对应两个窗口，连续计时复用第 0 套，EP8 的两个半组分别使用这两套。EP8 将各 EP4 权重沿专家轴等分，保持专家到权重的对应关系。

## 复现

在仓库根目录先通过普通 CPU 作业运行下列命令。输出 `BS_BUILD` 目录包含独立的主机扩展、测试头文件和九份设备 JIT 产物。常规扩展维持 4096 行、16 位行数字段。测试扩展启用每 A 65536 行、19 位行数，能表示 CP4 聚合的 262144 行。每卡注册 10945036288 字节的对称区。测试构建路径须与编译时保持一致。变更源文件后重新编译。

```bash
bash csrc/npu/deep_gemm/build_sweep.sh
```

在八卡可用时运行下列命令。在 V6 上由 `./relay run afd-dg-megamoe --npu --wait --timeout 3600 --env BS_BUILD=实际路径 -- bash csrc/npu/deep_gemm/sweep_bs.sh` 提交。脚本打印 RUN_DIR。可选参数 `--rows 128 4096 65536`、`--rounds 3`、`--pairs 12`，可用环境变量 BS_MODES 指定空格分隔的模式列表。

```bash
BS_BUILD=/path/from/build_sweep bash csrc/npu/deep_gemm/sweep_bs.sh
python3 -B csrc/npu/deep_gemm/sweep_report.py "$RUN_DIR/raw.zip" --out stats
```

汇总只需要标准库。可依次传入初测与复测的多个归档，须恰好包含一套完整的 EP4 参考。重复模式按有效样本数加权合并，per_run.csv 记录各作业独立统计。summary.csv 的稳定性标志按所有轮次的极差计算，另列两次作业均值的差异及末次作业自身是否稳定。

## 对比 MTE 和 URMA Combine

先用本版本的 `build_sweep.sh` 完整重建一次。把下方命令中的路径替换为它输出的 `BS_BUILD`。固定来源读取顺序和输入规模，两组都运行 EP4 精度参考。第一次启动新传输模式会在计时前预编译对应的 FFN。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep
    export BS_MODES="ep4 cp4 cp2 cp1" AFD_DG_SOURCE_ORDER=contiguous
    dg=csrc/npu/deep_gemm
    for transport in mte urma; do
        log=$(mktemp)
        AFD_DG_COMBINE_TRANSPORT="$transport" bash "$dg/sweep_bs.sh" \
            --rows 128 4096 16384 65536 | tee "$log"
        run=$(sed -n 's/^SWEEP_DONE //p' "$log")
        python3 "$dg/sweep_report.py" "$run/raw.zip" --out "$run/stats"
    done
)
```

比较 `stats/claims.csv` 同一 `mode`、`rows_per_A` 下的 `mean_F_ms_per_claim` 和 `stable`。回写包含在 F 侧 FFN 内，A 侧 `recv_ms` 测的是接收与归约，不能单独代表 URMA 传输时间。原始 JSON 和 CSV 记录 `combine_transport`，历史异步数据默认为 `mte`。不同传输或读取顺序的异步归档分开汇总。

## 对比 F 侧连续和跨卡交错读取

FFN 内核新增启动参数，先用上面的 `build_sweep.sh` 重新生成一次 `BS_BUILD`。两个模式复用同一构建。以下命令在容器内执行，EP4 参考只生成一次，两次单独汇总，各自验证输入、权重、输出和回执。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep
    dg=csrc/npu/deep_gemm
    for order in native contiguous interleaved; do
        if [[ $order == native ]]; then
            export BS_MODES=ep4 AFD_DG_SOURCE_ORDER=contiguous
        else
            export BS_MODES="cp4 cp2 cp1" AFD_DG_SOURCE_ORDER="$order"
        fi
        log=$(mktemp)
        bash "$dg/sweep_bs.sh" --rows 128 4096 16384 65536 | tee "$log"
        run=$(sed -n 's/^SWEEP_DONE //p' "$log")
        if [[ $order == native ]]; then
            ref="$run/raw.zip"
        else
            python3 "$dg/sweep_report.py" "$ref" "$run/raw.zip" --out "$run/stats"
        fi
    done
)
```

比较两份 `stats/claims.csv` 中相同 `mode` 和 `rows_per_A` 的 `mean_F_ms_per_claim`，结合 `stable` 检查波动。CP4、CP2 能跨卡交错，静态 CP1 作为单来源对照。`summary.csv` 还可观察 Send、Recv 和总卡时。原始 JSON 和 CSV 记录 `source_order`。历史归档按连续访问处理。不同顺序的异步结果须分别汇总，避免混算。此测试测量整个 FFN，无法单独给出链路带宽。

## FFN 流水打点

`AFD_DG_FFN_PROFILE` 支持 `0`（默认关闭）和 `1`。更新本版本后重新执行一次 `build_sweep.sh`，后续开关共用同一个 BS_BUILD。FFN 通过 JIT 选择独立内核，关闭时编译消除打点，开启时每次 F 提交另存 32 个 int64，原通信窗口及回执不变。支持 MTE 和 URMA Combine。正式吞吐用关闭打点的结果。

固定每张 F 每次处理 24576 条路由，比较 CP1 的 16384 行、CP2 的 8192 行和 CP4 的 4096 行。另测每 A 512 行，对应端到端 MBT 32768、每请求 4096 行、两等分微批时后 20 层的单槽大小。

```bash
(
    set -euo pipefail
    export BS_BUILD=/path/from/build_sweep
    export BS_MODES="ep4 cp1 cp2 cp4" AFD_DG_FFN_PROFILE=1
    export AFD_DG_SOURCE_ORDER=interleaved AFD_DG_COMBINE_TRANSPORT=mte
    dg=csrc/npu/deep_gemm
    log=$(mktemp)
    bash "$dg/sweep_bs.sh" --rows 512 4096 8192 16384 | tee "$log"
    run=$(sed -n 's/^SWEEP_DONE //p' "$log")
    python3 "$dg/sweep_report.py" "$run/raw.zip" --out "$run/stats"
)
```

`raw.zip` 保留各 F 的原始记录，`stats/ffn_pipeline.csv` 按模式、行数和 F 分组，和外层 Event 统计排除同一批迟交样本。按 `mode` 和 `rows_per_A` 关联 `claims.csv`。分开汇总打点与未打点归档。历史归档视为关闭。另可在常规 4K 构建上执行 `AFD_DG_FFN_PROFILE=1 bash csrc/npu/deep_gemm/measure_ready.sh`，对照 CP4 连续执行和上游已完成两种情况。结果在 `ready_metrics.zip` 内，`mode` 为 continuous 或外部延迟 ticks。

### 指标口径

每张 F 每次有效领取为一个样本。记录第 0 个 AIC 和对应的 AIV0、AIV1。字段顺序见 [ffn_profile.py](ffn_profile.py)。时长来自 `asc_get_system_cycle()` 的同核差值，保留原始周期。各列默认取样本均值，P50/P95 为升序最近秩。不同核的时间会重叠，不可相加。轮询包含检查本身的成本，新增读时钟、检查和写记录也会扰动流水。

| 字段 | 含义 |
| --- | --- |
| `width` / `sources` | 参与的物理槽数 / 去重后的 A 卡数。双槽同卡算一个来源 |
| `claim_wait_cycles` / `setup_cycles` | 从开始寻找任务到发现首个就绪组 / 随后归并、建专家前缀和写回执的时间。整次空闲返回和关闭排除 |
| `dispatch_wait_pct` | AIC 检查和等待激活就绪的累计周期除以 AIC 主循环累计周期 |
| `linear1_wait_pct` / `ring_wait_pct` | 同一分母，分别为等第一轮计算后处理完成、等旧输出回写后复用环形缓冲区 |
| `aic_cycles` / `join_cycles` / `weights_cycles` | AIC 主循环含上述等待、结束时核间同步、AIV0 权重流水跨度（含等待下游） |
| `pull_issue_cycles` / `push_issue_cycles` | AIV1 累计拉取和回写代码段用时，含发指令和局部等待。URMA 回写含投递，CQ 轮询单列 |
| `pull_begin/end`、`push_begin/end` 对应的 `_cycles` 列 | 相对 AIV1 循环起点的首次和末次发起区间边界。`overlap_window_cycles` 取两区间交集长度，含间隙，不能当作 DMA 同时忙碌的周期 |
| `aiv_cycles` / `drain_cycles` / `push_tail_cycles` | AIV1 循环跨度、循环后等全部核回写完成、最后一次本核回写代码段结束至全核确认的总尾部 |
| `mean_pull_ring_misses` / `mean_output_misses` / `mean_cq_misses` | 输入环未释放、Linear2 输出未到、URMA CQ 未到的检查次数，结合 `mean_polls` 看。检查失败时仍可推进其他工作 |
| `other_start_pct` / `other_half_pct` / `other_end_pct` | 当前领取组之外的 A 卡有未领取槽的样本占比。分别在 AIV1 循环前、本核拉取过半 M 块、回写确认后采样，允许不同层。无 M 块时中点记零 |

`new_other_half_pct` 是拉取过半时已有其他 A 卡就绪、且该卡在本次循环开始时没有待取任务的样本占比。单算子分阶段测试在 FFN 前已经提交全部输入。跨任务预取的机会要看端到端数据。计数器不直接测量链路带宽或 MTE 空闲率。

## 计时与校验

1. 无内核打点。每个异步阶段使用主机 Store 等待所有上游卡的完成事件。先双 Send，再每个 F 连续执行两份所需的全部 FFN，最后双 Recv。各阶段分别延迟约 2 或 6 ms，外部 NPU Event 仅覆盖其后的算子。F 每个计时间隔含连续的 4/CP 次调用，按两份合计统计，并不假设领取顺序。同步版本也用相同延迟后连续两次调用，另保留完全无延迟的连续运行对照。
2. 每个形状默认预热 3 对，然后 3 轮，每轮 12 对，T 大于 16384 时每轮 6 对。轮内交替使用两档延迟，逐轮互换起始延迟。每个阶段都检查提交结束时间，若任一卡未在设备延迟窗口内完成提交，则整对排除并保留原样本。用同一台主机的单调时钟复核每个阶段均在前一阶段全部设备确认完成后才提交。
3. 异步卡时为 4 张 A 的 Send、Recv 和 4 张 F 的全部 FFN 事件时长之和。同步卡时为所有参与卡的完整 MegaMoE 事件时长之和。除以对应两份的全部路由数，单位为卡·ns/路由。数字越小越好。倒数乘 10 亿为按计时区间折算的路由数/(卡·秒)。该值会包含算子内部同步，不含人为延迟、阶段间空闲以及其它角色的空转，不能当作机器常驻八卡的实际吞吐。
4. 核对输入和打包权重摘要、原版逐专家计数、异步首尾两次诊断的全部队列号和路由数。每份输出比较最多 512 行 BF16 的全部通道，覆盖末行。检查限定为诊断和复测样本，计时阶段关闭回执。独立的同步连续数据方便判断延迟对原始同步基线的影响。
5. `summary.csv` 包含每配置总卡时、分阶段时长、两档延迟均值、逐轮均值极差相对均值、P50/P95。分位数基于每对的全卡归一化成本。每轮至少保留四对，缺失时停止汇总。轮间均值极差或两档均值之差超过总均值约 5%，或排除超过 10% 的样本时标为需复测。跨配置相差一个数量级时另提示。详见 `rounds.csv`、`pairs.csv`、`comparisons.csv`。

## 2026-12-23 八卡实测

测试构建 `cc765500`，运行脚本 `d51fb238`，构建目录 `build/bs.pV6iGepl`。首轮作业 `45ad1addc53e7d834a103521b74e0abb` 生成 `build/sweep.3ttpByz9/raw.zip`，默认 3 轮。复测作业 `ab891910c5983445805fecf015ada336` 生成 `build/sweep.w4ShYiFN/raw.zip`。复测使用 `BS_MODES="ep8 cp4 cp2"`，选项为 `--rows 65536 32768 16384 8192 4096 1024 --rounds 5 --pairs 24 --warmup 5`。下表合并初测与复测的全部有效样本，每份贡献相同权重。

单位为卡·ns/路由。T 是每个输入 rank 的 token 数。同步组同样在外部延迟后计时，每个算子内部等待保留。

| T | 同步 EP4 | 同步 EP8 | 异步 CP4 | 异步 CP2 | 异步 CP1 |
|---:|---:|---:|---:|---:|---:|
|128|1437.70|764.00|960.60|1806.93|3493.21|
|256|725.63|385.38|501.27|924.76|1768.40|
|512|368.77|199.17|265.27|477.06|899.59|
|1024|190.84|110.06|147.52|252.43|467.34|
|2048|133.85|102.63|117.18|172.53|320.90|
|4096|134.00|101.88|114.11|160.81|301.43|
|8192|136.28|106.08*|114.32|160.62|288.51|
|16384|142.14|109.18|119.79|166.39|287.13|
|32768|137.04|111.27|154.47|188.10|294.79|
|65536|139.11|112.46|129.90|219.93|305.10|

- 两次作业共 3420 对，未排除样本，异步 2172 对的全部阶段顺序正确。校验 1408 条 F 回执。输出抽样、输入及对应权重的摘要均匹配。异步 30 个点最大轮间极差 4.10%，两档延迟均值最大差异 1.09%。星号为同步 EP8 的 8192 行，初测均值 104.23，五轮复测均值 106.64 且极差 0.77%，合并后八轮极差仍为 7.33%。
- CP4 最低卡时在 T=4096，每条路由的 Send、FFN、Recv 分别约 8.22、88.45、17.44 卡·ns。同 T 下比同步 EP4 节省 14.84%，比同步 EP8 多 12.00%。若固定为总共 16384 个输入 token，同步 EP8 对应 T=2048，成本为 102.63，CP4 多 11.18%。
- 同步 EP8 的连续对照对运行条件更敏感。T=4096 的连续对照为 109.90 卡·ns，八轮极差 13.65%。不要把延迟口径的优势外推为端到端吞吐。CP4 在 32K 的 FFN 成本回升两次均出现，成本从 16K 的 94.46 上升至 129.54 卡·ns/路由，64K 又降至 105.78。单次 FFN 时间仍随行数增加。
- `claims.csv` 按每次逻辑任务的合并行数排序。F 的单次时间取这一批所需的全部 FFN 时长除以调用次数。每个 F 每次同样处理 24576 条路由、96 个专家各 256 行时，CP4、CP2、CP1 对应 T=4096、8192、16384，每次 FFN 分别为 2.174、3.323、6.434 ms。来源数变化也改变了数据读写的并发关系。该现象值得进一步验证，尚不能将耗时差直接归因于互联带宽。

在服务器的仓库根目录复算。

```bash
D=csrc/npu/deep_gemm
python3 -B "$D/sweep_report.py" "$D/build/sweep.3ttpByz9/raw.zip" \
    "$D/build/sweep.w4ShYiFN/raw.zip" --out "$D/build/sweep.3ttpByz9/stats"
```

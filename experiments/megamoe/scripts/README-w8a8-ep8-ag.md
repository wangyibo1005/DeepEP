# EP8 W8A8 算子内 UDMA AllGather

[启动脚本](run_w8a8_ep8_trace.sh) 每次执行一轮前向和反向，各做一次算子内 AllGather（AG）。没有额外通信流、HCCL AllGather 或独立的收尾 kernel。AG 用独立的确定性测试数据，不修改专家输入。首次安装、清华源下载依赖和 SHMEM 配置见[打点指南](README-w8a8-ep8-trace.md)。

## 在 8 卡机器上运行

在仓库根目录加载 CANN 环境。首次切换到分方向参数时用 `--build` 更新 wheel。之后只调整通信量时直接运行即可。如果 Python 缺少 SSL，构建前按打点指南准备本地 wheel 并设置 `PIP_NO_INDEX` 和 `PIP_FIND_LINKS`。

```bash
RUN=experiments/megamoe/scripts/run_w8a8_ep8_trace.sh
# 首次更新并运行，每卡前向 10 MiB，反向 30 MiB
bash "$RUN" --build --forward-ag-size 10 --backward-ag-size 30
# 只在前向传 10 MiB，反向保留相同流水
bash "$RUN" --forward-ag-size 10 --backward-ag-size 0
# 只在反向传 30 MiB
bash "$RUN" --forward-ag-size 0 --backward-ag-size 30
# 前后向同时关闭 AG 数据传输
bash "$RUN" --ag-size 0
```

- `--forward-ag-size` 和 `--backward-ag-size` 分别指定**每卡输入的整数 MiB 数**。未指定的方向沿用 `--ag-size`，默认 20。分方向设置优先，参数顺序不影响结果。也可以在脚本开头直接设置 `forward_ag_size` 和 `backward_ag_size`，留空表示沿用公共值。加 `--dry-run` 可在不占卡的情况下检查参数。
- 0 保留该方向的流水重排、计算依赖和前后两次屏障，跳过 AG 数据的 PUT 与 quiet。适合对照新增通信的开销，无法衡量重排本身的代价。
- Python 的 `SymmBuffer(forward_ag_size=10 << 20, backward_ag_size=30 << 20)` 以字节为单位。仍可用 `ag_size` 同时设置两侧。正数需要 512 字节对齐，每个 AIV1 至少 512 字节。通用接口省略全部三个参数时沿用原流水。实验配置限定为单机 EP8、融合共享专家、原生 X 重传和全 UDMA 的 W8A8 训练，形状及保存方式按启动脚本设置。
- 每卡输入 20 MiB 时，每个方向分别向 7 个对端写入 140 MiB，本卡连同自己的数据得到 160 MiB。两个方向使用独立的对称空间，各含控制区并向上按 2 MiB 对齐，默认每卡额外预留 324 MiB 对称空间。还需要原有训练工作区及反向 dP 暂存空间。

## 核内顺序

| 方向 | 开始 AG 前 | AG 在途期间 | AG 完成后 |
| --- | --- | --- | --- |
| 前向 | 完成所有 wave 的 Dispatch | AIC 和 AIV0 继续 GMM 与激活，AIV1 检查 GMM2 结果就绪 | AIV1 集中做所有 wave 的 Combine |
| 反向 | 完成 dY Dispatch 和全部专家的 X Redispatch | 保留梯度流水，AIV1 也参与梯度计算，检查 dX 就绪 | AIV1 集中回传 dX，等本地 dP 就绪后回传远端 dP |

所有 group 的 AIV1 按字节偏移分担同一份源数据，各自向另外 7 个 rank 异步 PUT，复用自己已空出的 UDMA 队列。若有 32 个 AIV1，20 MiB 对应每核每个对端 640 KiB。接收方按源 rank 存放数据。AIV0 不下发 AG 或回传远端 dP。前向远端路由索引先由 AIV1 通过 UDMA 写完，再发布带本轮标记的计数。本地 GM/UB 拷贝仍用 MTE，跨卡控制标志由 AIV1 用标量读写。

提交前由 AIV1 确认所有卡都完成前序通信。每个发送核完成自身计算依赖后，逐对端执行 quiet。第二次屏障汇合所有发送核和全部 8 张卡，才允许进入 Combine。任一 rank 迟到都可能延长等待。调整数据量时需要同时观察计算段和整个 kernel 时长。

## 在 Perfetto 里看

打开结果目录下的 `traces/all_rank_forward_trace.json` 或 `traces/all_rank_backward_trace.json`，对齐同一卡的 AIC、AIV0 和 AIV1。每个 `group_*_AIV_1` 都应有记录。反向将下表的 `AIV_AG_` 换成 `AIV_BW_AG_`。

| 点位 | 含义 |
| --- | --- |
| `AIV_AG_READY_WAIT` | 等各卡结束 Dispatch 和对应的 Redispatch |
| `AIV_AG_PUT` | 逐对端提交，查看 `peer_rank`、`offset_bytes` 和 `transfer_bytes` |
| `AIV_AG_COMPUTE_WAIT` | 当前核等待分配到的 GMM2 或 dX 行就绪，有些核可能很短 |
| `AIV_AG_WAIT` | 逐对端 quiet，表示走到此处后仍需等待的时间 |
| `AIV_AG_BARRIER_WAIT` | 等所有核、所有 rank 的 AG 都完成，再开始 Combine |

反向另看 `AIV_BW_COMBINE_PUT`、`AIV_BW_DP_REDUCE` 和 `AIV_BW_DP_UDMA`。PUT 仅记录下发，WAIT 仅记录收尾。二者相加无法得出链路传输总时长。比较 0 和 20 MiB 时优先查看同一 rank 明细图上的 `KERNEL_TIMING`、首个 Combine 的启动位置，以及各核最后的 WAIT 和 BARRIER_WAIT。每次只有一轮，重复采集后再判断波动。

## 验收与回传

`report.json` 分别记录 `forward_ag_size_bytes` 和 `backward_ag_size_bytes`。对应的 `*_remote_bytes_per_rank` 为每卡远端写入量，`*_gathered_bytes_per_rank` 为每卡聚合结果大小。两个方向大小相同时保留旧的公共字段。各卡逐源检查前后向所有数据，查看 `ranks` 中的 `forward_receive_exact`、`backward_receive_exact` 和对应的 `*_mismatched_sources`。0 MiB 时接收校验为 `null`。报告的 `passed` 覆盖路由行数和 AG 数据，未对比 MegaMoE 的输出与梯度精度。

导出器另行检查所有 AIV1 的下发顺序、对端、字节范围和 Combine 边界。可用以下命令只传回两份合并 trace 和报告。

```bash
bash experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh
```

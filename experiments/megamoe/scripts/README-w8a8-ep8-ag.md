# EP8 单次打点中的核内分片

在仓库根目录按[安装说明](README-w8a8-ep8-trace.md)准备环境。第一次使用核内分片版本时加 `--build`，以后使用同一份 wheel 就能直接跑。每条命令独立执行一对前后向。

```bash
RUN=experiments/megamoe/scripts/run_w8a8_ep8_trace.sh

# 默认前向 S1–S5、反向 middle 和 tail 都可以发送
bash "$RUN"

# 可选，只允许前向 S2、S5 和反向尾段发送
bash "$RUN" --forward-ag 2,5 --forward-ag-limit 7 --backward-ag tail --backward-ag-limit 16

# 可选，关闭两侧的额外传输，保留 MegaMoE 自身的通信和打点
bash "$RUN" --forward-ag off --backward-ag off
```

`--forward-ag` 接受逗号分隔的 1–5 或 `off`。`--backward-ag` 接受 `both`、`middle`、`tail` 或 `off`。不带参数时会在可用窗口中发送独立测试数据，每片 16 KiB。没有单独的 HCCL AllGather 调用或通信流。每次 torchrun 默认限时 1800 秒，可通过 `EP8_AG_TIMEOUT_S` 调整。

## 实际的发送和同步

| 方向 | 发起核 | 传输和完成条件 | 打点 |
|---|---|---|---|
| 前向 | group 0 的 AIV0、AIV1 | 两条额外 UDMA QP。等待主依赖时异步 PUT，前向主核结束后同流的 `mega_moe_ag_retire` 仅对已触及的对端和 QP 做 quiet | `AIV_AG_PUT_S1` 到 `S5` 仅表示提交耗时，`AIV_AG_RETIRE` 表示完成检查 |
| 反向 | group 0 的 AIV1 | 使用 SHMEM 映射的对端地址。MTE2 从本地 GM 搬到 UB，MTE3 写入对端 GM，收到 MTE3 到 Scalar 的完成信号后计数 | `AIV_BW_AG_MIDDLE`、`AIV_BW_AG_TAIL` 包含本核搬运和完成等待 |

每次都由发送端单边写入指定远端槽位，接收端无需启动匹配的 recv。每卡依次发给其余 7 张卡，再开始下一片。各核可以提前停止，未完成的对端不会补发。各卡写完 Timer 文件后通过 TCPStore 屏障同步，再读取 8 份计数并校验接收区。分片只覆盖 AllGather 的数据分发过程，不能直接当作完整的集合通信输出。

- 前向每个位置独立轮转，默认每卡每处最多 7 次，范围 1–28。S3 只检查一次。每片后重新检查依赖，发送端无需等待测试片的接收确认。
- 反向中段和尾段共享连续序号，默认每卡每个窗口最多 64 次，范围 1–64。若本核仍有未收尾的 dX，跳过本次尝试。空专家也会发布重传进度。中段的本地进度只作判断，尾段缺少有效结束估计时跳过，原有 DB_SEQUENCE 和 DW_DONE 等待保留。
- 前后向的 SHMEM 测试区各自独立，保留原有 2 MiB 布局对齐。前向预留 4 MiB，其中 2.5 MiB 用于接收。反向保留 4 MiB。
- 分片仍会消耗带宽，UDMA 收尾也占用时间。单轮打点无法证明对 MegaMoE 没有性能影响。

## 查看结果

`report.json` 中 `ranks` 的每项对应一张卡。

| 字段 | 含义 |
|---|---|
| `forward_tile_counts` | 依次为共享 Gate/Up、GMM1、AIV0 尾段、GMM2 尾段、共享 Down 五处的发送片数 |
| `backward_tile_counts` | 依次为中段和尾段的发送片数 |
| `forward_sent_bytes`、`backward_sent_bytes` | 各方向片数之和乘以 16384，按实际远端写入字节统计，同一份数据发给 7 个对端算 7 次 |
| `forward_receive_exact`、`backward_receive_exact` | 检查已发送的内容和未写入的槽位，关闭的方向跳过校验 |
| `routing_exact` | 均衡路由下每个本地专家应收到 4096 行 |

`passed` 只汇总本次路由和接收校验。没有可用窗口时，发送片数可以为零。原始数据在 `timer/`，两份合并时间线在 `traces/`。解析时会检查分片打点与计数是否一致。保留同批次的 `rank_*_capture.json`，以便离线解析时读取片数和前向收尾时间。

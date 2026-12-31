# EP8 W8A8 等待窗口分析

按[打点指南](README-w8a8-ep8-trace.md#筛选-v-核等待窗口)采集前后向时间线。前向使用普通 Timer，反向 DW_DONE 和 DB_SEQUENCE 需要编译时开启 `DEEPEP_MEGAMOE_TIMER_DETAIL=ON`。

| 阶段 | CSV 的 site | 对应源码 | 使用限制 |
| --- | --- | --- | --- |
| 前向首选 | GMM1 | [WaitGmm1TileStatus](../csrc/kernels/mega_moe/stage/mega_moe_gmm1_activation.hpp) | AIV0 已尝试执行 Shared SwiGLU，仍在等路由 GMM1 的 tile。要检查已有预取及 AIV1 的 Dispatch、Combine 是否仍在飞行。 |
| 前向观察 | GMM2_tail | [DispatchAndSendReadyRows](../csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp) | 只保留在本 rank 最后一次可见 Dispatch 结束后才开始的等待。还需确认没有待发的 Combine、未排空的 peer 或复用 scratch 的依赖。 |
| 反向首选 | DW_DONE | [RankFence(2) 之后的 WaitWorkers](../csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp) | Unpermute 和跨卡收尾已执行完，V 核等 AIC 完成权重梯度。只看 section 7。若所有 AIC 都已完成，这段可能完全不存在。 |
| 反向观察 | DB_SEQUENCE | [ConsumeGradientTile 之前的 WaitFlagValue](../csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp) | section 3。可能有 X replay、预取和 dX 发送。 |

[分析脚本](ep8_aiv_windows.py) 在每个 rank、每个方向内单独处理。目录模式读取单卡 detail JSON，适合单轮采集。若只有叠加后的合并图，可以单独传入一份 JSON，脚本会扣除其中的 `01 HCCL` 区间。合并图可能丢失明细，且外部通信对齐存在误差。

- 仅从表中的显式等待出发。扣除同一 V 核的可见工作，以及同一卡所有核可见的 Dispatch、Combine、DP、跨卡同步等区间。保守地排除完整的通信相关作用域，可能漏掉有效机会。其他 V 核独立的纯计算不会直接扣除。
- 输出按单卡、单方向内剩余片段长度降序排列。`group` 和 `aiv` 对应核，`wave` 为 -1 表示未标记，`worker` 为被等待的生产者。`wait_start_us` 和 `wait_us` 对应原等待，`start_us`、`end_us` 和 `duration_us` 对应扣除后的连续片段。一次等待可分成多行。不同 V 核可能同时等待，时长相加只能得到核时间，不能作为链路可用时长。
- `not observed` 表示没有匹配到等待。先确认详细打点和导出时的 `--include-wait`。旧 trace 无法恢复缺失的 flag 事件。反向可查看是否存在 `AIC_PIPELINE_PUBLISH` 的 section 7 来核实是否记录了 DW_DONE。
- 这些片段不能证明 DMA、HBM 或链路空闲。必须另外记录主通信提交、完成、待发队列及关键依赖就绪时刻。不同 rank 的时间原点独立，不要用绝对时间戳求八卡交集。

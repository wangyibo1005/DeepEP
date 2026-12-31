# EP8 W8A8 历史等待窗口分析

当前实验使用[所有 AIV1 下发大块 UDMA AllGather](README-w8a8-ep8-ag.md)。本文保留早期小块通信实验的[离线筛选方法](README-w8a8-ep8-trace.md#找可用于-allgather-的-v-核等待窗口)。下方的调度提案仅供回看历史实验，当前内核已移除按窗口发送和按片计数的接口。

## 1. 分开筛选前后向

新版本已移除前向 GMM1 和 GMM2 的额外等待打点，表中两种前向窗口只能用带这些点位的历史 trace 筛选。开启 `TIMER_DETAIL` 不会恢复这些点位。反向筛选保持不变。

| 阶段 | CSV 的 site | 对应源码 | 使用限制 |
| --- | --- | --- | --- |
| 前向首选 | GMM1 | [WaitGmm1TileStatus](../csrc/kernels/mega_moe/stage/mega_moe_gmm1_activation.hpp) | AIV0 已尝试执行 Shared SwiGLU，仍在等路由 GMM1 的 tile。要检查已有预取及 AIV1 的 Dispatch、Combine 是否仍在飞行。 |
| 前向观察 | GMM2_tail | [DispatchAndSendReadyRows](../csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp) | 只保留在本 rank 最后一次可见 Dispatch 结束后才开始的等待。还需确认没有待发的 Combine、未排空的 peer 或复用 scratch 的依赖。 |
| 反向首选 | DW_DONE | [RankFence(2) 之后的 WaitWorkers](../csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp) | Unpermute 和跨卡收尾已执行完，V 核等 AIC 完成权重梯度。只看 section 7。若所有 AIC 都已完成，这段可能完全不存在。 |
| 反向观察 | DB_SEQUENCE | [ConsumeGradientTile 之前的 WaitFlagValue](../csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp) | section 3。可能有 X replay、预取和 dX 发送，第一版禁发。 |

[分析脚本](ep8_aiv_windows.py) 在每个 rank、每个方向内单独处理。目录模式读取单卡 detail JSON，适合无外部 AG 的单轮采集。若只有叠加后的合并图，可以单独传入一份 JSON，脚本会扣除其中的 `01 HCCL` 区间。合并图可能丢失明细，且外部通信对齐存在误差。

- 仅从表中的显式等待出发。扣除同一 V 核的可见工作，以及同一卡所有核可见的 Dispatch、Combine、DP、跨卡同步等区间。保守地排除完整的通信相关作用域，可能漏掉有效机会。其他 V 核独立的纯计算不会直接扣除。
- 输出按单卡、单方向内剩余片段长度降序排列。`group` 和 `aiv` 对应核，`wave` 为 -1 表示未标记，`worker` 为被等待的生产者。`wait_start_us` 和 `wait_us` 对应原等待，`start_us`、`end_us` 和 `duration_us` 对应扣除后的连续片段。一次等待可分成多行。不同 V 核可能同时等待，时长相加只能得到核时间，不能作为链路可用时长。
- `not observed` 表示没有匹配到等待。先确认详细打点和导出时的 `--include-wait`。旧 trace 无法恢复缺失的 flag 事件。反向可查看是否存在 `AIC_PIPELINE_PUBLISH` 的 section 7 来核实是否记录了 DW_DONE。
- 这些片段不能证明 DMA、HBM 或链路空闲。必须另外记录主通信提交、完成、待发队列及关键依赖就绪时刻。不同 rank 的时间原点独立，不要用绝对时间戳求八卡交集。

## 2. 启动和退出协议

先在反向 DW_DONE 尾段选每卡一个固定 V 核做影子实验，只记录可发机会，不发数据。前向再单独验证 GMM1。沿用原有依赖检查，禁止从主流水中等待 AG 资源或等待其他 rank 同时进入窗口。

1. 调用前准备本代不可变输入、每个目标的对称接收区、就绪标志和独立通信队列。每个分片用 `(generation, src, dst, offset)` 唯一标识，静态分配给发送核，避免全局抢锁。目标端按 `[src][offset]` 写入，源 rank 自己的一份单独本地填充。接收区在确认完成前不能复用。
2. 原依赖就绪立即返回。否则先检查主任务是否可执行、有无待发或在途主通信、AG 队列余量、目标就绪和时间预算。任一条件不满足即回到原轮询。前向还要保证 AIV1 即将开始的通信有优先权。若无法在主流水无等待的条件下保证这一点，禁发。
3. 提交前再读一次主依赖。一次最多提交一个目标的一片，随即回到主依赖检查。独立使用 QP、事件和缓冲区。[PutSpan](../csrc/kernels/mega_moe_urma/mega_moe_combine.hpp) 默认会调用 quiet。即使选用 `PutSpan<false>`，还需验证底层队列满时的行为和提交时间上界。禁止让主任务的 quiet 顺带等待 AG。
4. 仅在确认传输完成且数据对远端可见后发布分片完成标志。分别记录未发、已提交和已完成。独立收尾逻辑接管未发分片和在途请求，消费者在真正使用 AG 结果前检查完成。必须先验证队列、源数据和目标内存跨 kernel 的生命周期。若后端必须在主 kernel 内等待 AG 完成，禁用这条路径。

即使在第二次检查之后，主依赖也可能立刻就绪。要保证零延误，需要能证明下一次主任务最早就绪时间、提交及恢复的最坏耗时，还要保证传输不会挤占主任务资源。历史分位数只能用于选择实验参数。没有这些保证时，严格模式不发包。

## 3. 确定 tile 大小

一个 tile 表示给一个 peer 的一段连续字节。EP8 可按 `(rank + 1 + step) % 8` 轮转七个对端，step 为 0 到 6。若每卡输入 21 MiB，直接发送给七个 peer 的远端数据是每卡 147 MiB。32 KiB 对应每卡 4704 次远端提交，单次实验无需追求全部隐藏。

- 固定每卡 1 个发送核、最多 1 个在途 tile。先测 16、32、64 KiB，必要时扩展到 8、128 KiB。选定大小后再测 2、4 个发送核，同时限制每卡在途总字节。
- 分开测量从离开原轮询到恢复检查的时间，以及从提交到远端可见的时间。前者加余量必须小于 V 核可用预算，后者加余量必须小于下一次主通信的可用预算。还要评估接收侧带宽和 AIC 访存竞争。
- 无 AG、仅检查不发送、真实发送三组用相同的输入、路由和编译配置。详细打点诊断就绪至消费的延迟、最后一个 DW_DONE 至 VectorPublish 的延迟和主通信尾部。关闭 Timer 后分方向比较每轮最慢 rank 的耗时分布、尾延迟、按时完成的有效字节与两项工作全部完成时间。对照标准 AllGather 逐字节校验所有 rank 的结果，并复核 MegaMoE 输出和梯度。出现可复现的主流水延迟就淘汰该配置。

# 单机 8 卡 AllGather 与 MegaMoE 并发实验

在仓库根目录使用已安装的 W8A8 Timer wheel、CANN 和可用的 HCCL 环境。环境准备见 [EP8 打点说明](README-w8a8-ep8-trace.md)。若之前已经能采集 W8A8 的前反向打点，只需同步实验脚本。确保 `msprof` 在 PATH 中，8 卡均空闲。

```bash
command -v msprof
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --overlap 3
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --overlap
```

第一条实验命令只测每组 3 轮，适合先检查本机 msprof 的导出格式及实际重叠。第二条默认每组 100 轮。每次启动都新建一个结果目录，在终端打印 `Output`。无需再在脚本外套一次 msprof。

## 每组的调用顺序

| 组别 | 1 至 100 轮，仅 msprof | 第 101 轮，msprof 和核内 Timer |
| --- | --- | --- |
| `baseline` | 每轮一次 Forward 和一次配套 Backward | 同样的前反向 |
| `overlap` | Forward 和 Backward 前各发 21 → 10 → 5 MiB | Forward 前发 31.5 → 10 → 5 MiB，Backward 前发 105 → 10 → 5 MiB |

表中的数据量为每卡 BF16 输入。每个阶段在同一条独立 NPU Stream 上依次提交三次 `dist.all_gather_into_tensor(..., async_op=True)`，再在计算流上下发 MegaMoE，最后逐个调用通信的 `work.wait()`。每卡每轮共提交 6 次 AllGather，默认共 606 次。基线组不发实验用 AllGather。

只想看打点图时可以用 `--overlap 1`。指定 N 轮性能测试时，额外的第 N+1 轮只放大每个阶段的第一次通信。脚本用 msprof 采集实际起止时间。在并行组两张核内图的 `01 HCCL` 轨道上，点击三个方块可分别查看 `ag_index`、每卡输入量、实测耗时与重叠时间。是否重叠取决于设备执行情况。

在 `experiments/megamoe/tests/w8a8/ep8_overlap.py` 中，`timer_mib` 控制打点轮各阶段第一次通信的大小，`extra_mib = [10, 5]` 控制所有轮次追加的两次通信。三次通信使用独立的预分配缓冲区，前反向之间同步后复用。按默认设置，每卡通信输入和输出缓冲区合计在性能轮占 324 MiB，在打点轮占 1080 MiB。两组使用相同的缓冲区配置。

下发点位于框架准备完成后的原生算子入口，跟随当前训练脚本的 device barrier 配置。两组都在每个阶段前完成上一阶段的设备同步、默认 2 ms 间隔和 Gloo 对齐。输入及权重种子、EP8 均衡路由和算子参数保持一致。

性能统计保留第 1 轮。额外的 Timer 轮次单独展示。脚本校验每组最后一轮性能样本与打点轮次的输出、计数和梯度摘要，同时对比两组的末轮摘要。本实验跳过独立小算子精度校验。

## 看结果

以终端打印的目录为根目录，先看 `comparison.json`。耗时单位均为微秒。

| 文件 | 内容 |
| --- | --- |
| `comparison.json` | 分别对比 Forward、Backward 的均值、P50、P95、变化百分比和重叠统计 |
| `baseline/rounds.csv`、`overlap/rounds.csv` | 每组 100 行，含每轮前反向分别取 8 卡最大值后的耗时 |
| 各组的 `samples.csv` | 按 rank、轮次和阶段列出通信次数 `ag_count`、每卡输入总量 `ag_input_mib`、msprof 起点、耗时与重叠量。额外一轮标记为 `timer=True` |
| 各组的 `traces/performance_trace.json` | 100 轮的 MegaMoE 和通信时间线，不含核内点位 |
| 各组的 `traces/all_rank_forward_trace.json`、`traces/all_rank_backward_trace.json` | 额外一轮的打点图。并行组含 `01 HCCL` 轨道 |
| 各组的 `msprof/rank_*/`、`timer/`、`report.json` | 原始 profiler 文件、核内 Timer 二进制及运行和校验信息 |

- `slowdown_pct` 按每轮 8 卡最大 kernel 耗时的均值计算，正数表示变慢。`all_samples` 统计全部 800 条卡级样本，`rank_max_after_10` 另列去掉前 10 轮的结果。
- `ag_lead_us` 等于 MegaMoE 起点减去第一次通信起点，正数表示通信先开始。`ag_us` 为三次通信耗时之和，`overlap_us` 为三次通信各自与同卡 MegaMoE 执行区间重叠的时间之和，均不计通信之间的空隙。0 表示观测到串行，空值表示缺少可信的通信区间。`with_overlap` 为有交集的卡级样本数，满值为 800。并发时的实际通信时长可能偏离单测的 500 μs。
- 性能图以每卡第一个实验任务为原点。核内图按每卡、每个阶段单独对齐，把最早的 `KERNEL_TIMING` 起点映射到该轮 msprof 的 MegaMoE 起点，保留 Timer 的相对间隔和时长。核内点位与通信的对齐有 kernel 入口开销带来的误差。跨卡绝对起点不可比较。计算重叠只使用 msprof 的设备时间。
- 第 101 轮可能因 Timer 缓冲区初始化及打点开销改变重叠情况。定量结论以性能轮次为准。若 msprof 找不到完整的通信区间，解析器会保留可用的耗时和核内图，提示检查 Communication 层及 `op_summary`，不会用 500 μs 补画。

如需在同一批原始导出文件上重新生成统计和合图，可运行以下命令，将路径替换为本次结果目录。

```bash
python3 experiments/megamoe/scripts/ep8_overlap_report.py results/w8a8-ep8-XXXXXXXX
```

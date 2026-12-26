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
| `overlap` | Forward 和 Backward 前分别发一次每卡 21 MiB 的 AllGather | Forward 前每卡 31.5 MiB，Backward 前每卡 105 MiB |

只想看打点图时可以用 `--overlap 1`。指定 N 轮性能测试时，只有额外的第 N+1 轮采用放大的通信量。脚本仍运行 msprof 来绘制 AllGather 的实际起止位置。直接打开并行组的两张核内图，查找 `AllGather 31.5 MiB` 和 `AllGather 105 MiB`。通信量增大能提高重叠机会，实际覆盖范围取决于设备执行情况。请勿用放大后的打点轮推断 21 MiB 的性能影响。

每次通信调用 HCCL 的 `dist.all_gather_into_tensor(..., async_op=True)`，使用 BF16、单独的 NPU Stream 和预分配的缓冲区。性能轮每卡输出 168 MiB。打点轮前反向复用缓冲区，输出分别为 252 和 840 MiB，每卡最大输入加输出共 945 MiB。两组都在性能轮结束后才更换缓冲区，基线组不发 AllGather。

下发点在框架准备完成后的原生算子入口，跟随当前训练脚本的 device barrier 配置。两组都在每个阶段前完成上一阶段的设备同步、默认 2 ms 间隔和 Gloo 对齐。并行组在 MegaMoE 下发后才调用通信的 `work.wait()`。输入及权重种子、EP8 均衡路由和算子参数保持一致。

性能统计保留第 1 轮。额外的 Timer 轮次单独展示。脚本校验每组最后一轮性能样本与打点轮次的输出、计数和梯度摘要，同时对比两组的末轮摘要。本实验跳过独立小算子精度校验。

## 看结果

以终端打印的目录为根目录，先看 `comparison.json`。耗时单位均为微秒。

| 文件 | 内容 |
| --- | --- |
| `comparison.json` | 分别对比 Forward、Backward 的均值、P50、P95、变化百分比和重叠统计 |
| `baseline/rounds.csv`、`overlap/rounds.csv` | 每组 100 行，含每轮前反向分别取 8 卡最大值后的耗时 |
| 各组的 `samples.csv` | 按 rank、轮次和阶段列出每卡通信输入量 `ag_input_mib`、msprof 起点、耗时与重叠量。额外一轮标记为 `timer=True` |
| 各组的 `traces/performance_trace.json` | 100 轮的 MegaMoE 和通信时间线，不含核内点位 |
| 各组的 `traces/all_rank_forward_trace.json`、`traces/all_rank_backward_trace.json` | 额外一轮的打点图。并行组含 `01 HCCL` 轨道 |
| 各组的 `msprof/rank_*/`、`timer/`、`report.json` | 原始 profiler 文件、核内 Timer 二进制及运行和校验信息 |

- `slowdown_pct` 按每轮 8 卡最大 kernel 耗时的均值计算，正数表示变慢。`all_samples` 统计全部 800 条卡级样本，`rank_max_after_10` 另列去掉前 10 轮的结果。
- `ag_lead_us` 等于 MegaMoE 起点减去通信起点，正数表示通信先开始。`overlap_us` 为同卡两个 msprof 区间的交集。0 表示观测到串行，空值表示缺少可信的通信区间。`with_overlap` 为有交集的卡级样本数，满值为 800。并发时的实际通信时长可能偏离单测的 500 μs。
- 性能图以每卡第一个实验任务为原点。核内图按每卡、每个阶段单独对齐，把最早的 `KERNEL_TIMING` 起点映射到该轮 msprof 的 MegaMoE 起点，保留 Timer 的相对间隔和时长。核内点位与通信的对齐有 kernel 入口开销带来的误差。跨卡绝对起点不可比较。计算重叠只使用 msprof 的设备时间。
- 第 101 轮可能因 Timer 缓冲区初始化及打点开销改变重叠情况。定量结论以性能轮次为准。若 msprof 找不到完整的通信区间，解析器会保留可用的耗时和核内图，提示检查 Communication 层及 `op_summary`，不会用 500 μs 补画。

如需在同一批原始导出文件上重新生成统计和合图，可运行以下命令，将路径替换为本次结果目录。

```bash
python3 experiments/megamoe/scripts/ep8_overlap_report.py results/w8a8-ep8-XXXXXXXX
```

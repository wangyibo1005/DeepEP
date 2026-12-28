# 单机 8 卡 AllGather 与 MegaMoE 串行和并行对照实验

在仓库根目录使用已安装的 W8A8 Timer wheel、CANN 和可用的 HCCL 环境。环境准备见 [EP8 打点说明](README-w8a8-ep8-trace.md)。若之前已经能采集 W8A8 的前反向打点，只需同步实验脚本。确保 `msprof` 在 PATH 中，8 卡均空闲。

```bash
command -v msprof
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --overlap 3
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --overlap
```

第一条实验命令只测每组 3 轮，适合先检查本机 msprof 的导出格式及实际重叠。第二条默认每组 100 轮。每次启动都新建一个结果目录，在终端打印 `Output`。无需再在脚本外套一次 msprof。

## 调整首尾 AllGather

在 `--overlap` 和可选轮数之后填写下面的参数。大小单位是每卡 BF16 输入 MiB，可以填正小数。每项可单独设置，同时作用于串行组、并行组、性能轮和打点轮。只有省略的参数才使用下表的默认值。

| 参数 | 位置 | 性能轮默认值 | 打点轮默认值 |
| --- | --- | ---: | ---: |
| `--fwd-first-mib` | Forward 第 1 次 | 21 | 31.5 |
| `--fwd-last-mib` | Forward 第 3 次 | 5 | 5 |
| `--bwd-first-mib` | Backward 第 1 次 | 21 | 105 |
| `--bwd-last-mib` | Backward 第 4 次 | 10 | 10 |

例如下面两条命令分别预览参数和实际采集。预览不需要 NPU 或 msprof。两组的性能轮和打点轮均使用前向 32 → 10 → 8 MiB、反向 96 → 10 → 5 → 12 MiB。显式指定的第一次通信大小不会再乘 1.5 或 5。要做 100 轮性能测试，将 `--overlap 1` 改成 `--overlap 100`。

```bash
script=experiments/megamoe/scripts/run_w8a8_ep8_trace.sh
sizes=(--fwd-first-mib 32 --fwd-last-mib 8 --bwd-first-mib 96 --bwd-last-mib 12)
bash "$script" --dry-run --overlap 1 "${sizes[@]}"
bash "$script" --overlap 1 "${sizes[@]}"
```

## 传回四张打点图

采集完成后在 A5 上运行以下命令。脚本默认选择仓库 `results/` 下最近修改的双流实验目录。也可将本次输出的 `Output` 路径作为唯一参数传入，指定某次实验。

```bash
bash experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh
# 指定某一批时改用下面的命令，并替换目录名
bash experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh results/w8a8-ep8-XXXXXXXX
```

脚本检查两组 `traces/all_rank_{forward,backward}_trace.json` 都存在且非空，然后通过一次 `scp` 传到 `root@10.83.40.120:/home/wyb00939310/`。使用机器现有的 SSH 认证。只发送下面四个文件，保留本地原文件名。不同实验用目录名区分，重复发送同一批会更新同名文件。

```text
w8a8-ep8-XXXXXXXX_baseline_forward.json
w8a8-ep8-XXXXXXXX_baseline_backward.json
w8a8-ep8-XXXXXXXX_overlap_forward.json
w8a8-ep8-XXXXXXXX_overlap_backward.json
```

## 每组的调用顺序

两组都在同一条独立通信流上提交 AllGather，Forward 前依次提交 3 次，Backward 前依次提交 4 次。每次调用 `dist.all_gather_into_tensor(..., async_op=True)`。每组每卡每轮共提交 7 次实验用 AllGather，默认每组每卡共 707 次。两组的每卡 BF16 输入量相同。

| 轮次 | Forward | Backward |
| --- | --- | --- |
| 第 1 至 100 轮，仅 msprof | 21 → 10 → 5 MiB | 21 → 10 → 5 → 10 MiB |
| 第 101 轮，msprof 和核内 Timer | 31.5 → 10 → 5 MiB | 105 → 10 → 5 → 10 MiB |

- `baseline` 串行执行。计算流先对本阶段的通信逐个调用 `work.wait()`，本阶段最后一次通信结束后才能执行 MegaMoE。脚本逐卡检查性能轮和打点轮的设备时间。如果本阶段最后一次通信结束晚于 MegaMoE 启动，报告会指出阶段、卡号和轮次。
- `overlap` 保持原来的下发顺序。先提交本阶段全部通信，随即下发 MegaMoE，再逐个调用 `work.wait()`。实际重叠程度以设备时间为准。

只想看打点图时可以用 `--overlap 1`。指定 N 轮性能测试时，第 N+1 轮额外采集核内打点。脚本用 msprof 采集实际起止时间。在两组前反向核内图的 `01 HCCL` 轨道上，点击各通信方块可查看 `ag_index`、每卡输入量、实测耗时与重叠时间。Backward 默认的两次 10 MiB 通信分别对应 `ag_index=2` 和 `ag_index=4`。

同阶段各次通信使用独立的预分配缓冲区，前反向之间同步后复用。按默认设置，每卡通信输入和输出缓冲区合计在性能轮占 414 MiB，在打点轮占 1170 MiB。两组使用相同的缓冲区配置。

下发点位于框架准备完成后的原生算子入口，跟随当前训练脚本的 device barrier 配置。两组都在每个阶段前完成上一阶段的设备同步、默认 2 ms 间隔和 Gloo 对齐。输入及权重种子、EP8 均衡路由和算子参数保持一致。

性能统计保留第 1 轮。额外的 Timer 轮次单独展示。脚本校验每组最后一轮性能样本与打点轮次的输出、计数和梯度摘要，同时对比两组的末轮摘要。本实验跳过独立小算子精度校验。

## 看结果

以终端打印的目录为根目录，先看 `comparison.json`。耗时单位均为微秒。

**看并行能节省多少时间**，读 `comparison.forward.phase_reduction_pct` 和 `comparison.backward.phase_reduction_pct`。正数表示并行缩短了阶段总耗时，`phase_saved_us` 表示节省的微秒数。

每张卡的 `phase_us` 从第一次通信和 MegaMoE 中较早的起点算起，到两边都执行完为止，包含中间空隙。每轮取 8 卡中最大的阶段耗时，再对性能轮求平均，得到各组的 `phase_rank_max.mean_us`。节省比例为（串行均值 − 并行均值）÷ 串行均值。打点轮只用于看流水。

**看 MegaMoE 自身的耗时变化**，读 `slowdown_pct`。即使 kernel 自身变慢，重叠也可能缩短整个阶段。旧版无通信基线的结果会标为 `schedule.baseline = megamoe_only`，重新导出时不计算串行对比。

| 文件 | 内容 |
| --- | --- |
| `comparison.json` | 分别对比 Forward、Backward 的均值、P50、P95、变化百分比和重叠统计 |
| `baseline/rounds.csv`、`overlap/rounds.csv` | 每组 100 行，含每轮前反向分别取 8 卡最大值后的耗时 |
| 各组的 `samples.csv` | 按 rank、轮次和阶段列出通信次数 `ag_count`、每卡输入总量 `ag_input_mib`、msprof 起点、耗时与重叠量。额外一轮标记为 `timer=True` |
| 各组的 `traces/performance_trace.json` | 100 轮的 MegaMoE 和通信时间线，不含核内点位 |
| 各组的 `traces/all_rank_forward_trace.json`、`traces/all_rank_backward_trace.json` | 额外一轮的打点图。两组都含 `01 HCCL` 轨道 |
| 各组的 `msprof/rank_*/`、`timer/`、`report.json` | 原始 profiler 文件、核内 Timer 二进制及运行和校验信息 |

- `slowdown_pct` 按每轮 8 卡最大 kernel 耗时的均值计算，正数表示变慢。`all_samples` 统计全部 800 条卡级样本，`rank_max_after_10` 另列去掉前 10 轮的结果。
- `ag_lead_us` 等于 MegaMoE 起点减去第一次通信起点，正数表示通信先开始。`ag_us` 为本阶段各次通信耗时之和，`overlap_us` 为本阶段各次通信各自与同卡 MegaMoE 执行区间重叠的时间之和，均不计通信之间的空隙。0 表示观测到串行，空值表示缺少可信的通信区间。`with_overlap` 为有交集的卡级样本数，满值为 800。并发时的实际通信时长可能偏离单测的 500 μs。
- 性能图以每卡第一个实验任务为原点。核内图按每卡、每个阶段单独对齐，把最早的 `KERNEL_TIMING` 起点映射到该轮 msprof 的 MegaMoE 起点，保留 Timer 的相对间隔和时长。核内点位与通信的对齐有 kernel 入口开销带来的误差。跨卡绝对起点不可比较。计算重叠只使用 msprof 的设备时间。
- 第 101 轮可能因 Timer 缓冲区初始化及打点开销改变重叠情况。定量结论以性能轮次为准。若 msprof 找不到完整的通信区间，解析器会保留可用的耗时和核内图，提示检查 Communication 层及 `op_summary`，不会用 500 μs 补画。

如需在同一批原始导出文件上重新生成统计和合图，可运行以下命令，将路径替换为本次结果目录。

```bash
python3 experiments/megamoe/scripts/ep8_overlap_report.py results/w8a8-ep8-XXXXXXXX
```

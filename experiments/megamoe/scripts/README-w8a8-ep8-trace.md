# 单机 8 卡跑通 MegaMoE W8A8 训练打点

在一台 8 卡 Ascend 950 上，脚本只跑 **一次 MegaMoE 前向和一次反向**，同时采集两份 Perfetto 时间线。输入、路由和权重在本地生成。前后向各执行一次[算子内 UDMA AllGather，默认每卡 20 MiB](README-w8a8-ep8-ag.md)，没有外部 AllGather、预热、重复测量或 msprof 对照。

**已安装支持分方向通信量的 Timer wheel** 时，在加载好 CANN 的仓库根目录运行下列命令，然后看第 5 步。

```bash
unset ASCEND_LAUNCH_BLOCKING
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh
```

## 1. 准备环境和代码

在 Linux 上激活配套的 PyTorch、torch_npu 和 NumPy 环境。建议使用独立测试环境，构建会在当前 Python 中安装依赖并替换已有的 `ascend-deepep`。准备好 Python ≥ 3.11、CANN 9.2.0、配套驱动及固件、URMA、C++17、CMake ≥ 3.20、Make 或 Ninja、Git 和 curl。

首次在服务器上拉取私仓时需要该仓库的读取权限。已有当前分支的工作区可以直接进入根目录。

```bash
git clone -b train-w8a8 https://github.com/wangyibo1005/DeepEP.git
cd DeepEP
```

以下命令均在仓库根目录的同一个 Bash 会话中执行。将第一行换成本机 CANN 的实际路径。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHON="$(command -v python3)"
unset ASCEND_LAUNCH_BLOCKING
npu-smi info
cmake --version
head "$ASCEND_HOME_PATH/compiler/version.info"
"$PYTHON" - <<'PY'
import sys, numpy, torch, torch_npu
print(sys.executable, sys.version)
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("visible NPUs", torch.npu.device_count())
assert torch.npu.device_count() == 8
PY
```

确认分配到的 8 卡均空闲且健康。构建脚本会初始化仓库锁定的 SHMEM 和 CATLASS 子模块，首次构建可能还需要访问 GitCode 和 SHMEM 上游依赖。已有匹配的外部 SDK 时见[构建说明](../../../docs/build.md)。

## 2. 从清华源安装 Python 构建依赖

```bash
"$PYTHON" experiments/megamoe/scripts/install_build_deps_tuna.py
ls -lh dist/tuna-wheels/
```

[安装脚本](install_build_deps_tuna.py) 用 curl 通过 HTTPS 读取清华镜像的索引和 wheel，核对索引中的 SHA-256 后调用当前 Python 的 pip 本地安装。即使 Python 缺少 `_ssl` 也可使用。它读取根目录的 [requirements-build.txt](../../../requirements-build.txt)，还会下载 `packaging`、`pyproject_hooks` 两个间接依赖。当前共 6 个 wheel。保留仓库指定的 `build==1.2.2.post1`。

只想缓存文件时给脚本加 `--download-only`。已有缓存、服务器暂时无法联网时，可以直接执行以下命令。

```bash
"$PYTHON" -m pip install --no-index --find-links "$PWD/dist/tuna-wheels" -r requirements-build.txt
```

## 3. 确认启动环境

启动脚本通过 torchrun 的 TCPStore 协调 8 个本机进程。主机侧交换配置和执行屏障，设备上的跨卡传输由 MegaMoE 和 SHMEM 完成。这个入口无需初始化 HCCL 进程组。请确保能使用 Linux 的 `timeout` 命令，8 个进程能访问同一个结果目录。

## 4. 编译打点版并运行

先检查参数。这里不编译、不占卡。

```bash
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --dry-run
```

首次运行或改过 Kernel 后执行下面的命令。默认 SHMEM 端口为 29862，如有占用请换用另一个空闲端口。构建脚本会再次调用 pip，因此只对本次命令指定本地 wheel 目录，避免 Python 缺少 SSL 时再次访问网络。

```bash
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29862
PIP_NO_INDEX=1 PIP_FIND_LINKS="$PWD/dist/tuna-wheels" \
  bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --build
```

[启动脚本](run_w8a8_ep8_trace.sh) 默认选择 `w8a8_train`、`DEEPEP_MEGAMOE_TIMER=ON` 和 `DEEPEP_MEGAMOE_TIMER_DETAIL=OFF`，安装 wheel 后自动拉起 8 个进程。运行时由 DeepEP 先加载 wheel 自带的 SHMEM。**无需手动把源码目录的 SHMEM 加到 LD_LIBRARY_PATH。**

本次配置为 EP8，均衡路由，每卡 4096 个 token，H3584、FFN1792、TopK8，每卡 8 个路由专家和 1 个融合共享专家。全局 64 个路由专家，每卡接收 32768 行。使用 2D MXFP8 权重，Gate/Up 保存为 BF16，反向重传 X。此配置可观察机内流水，无法复现 EP32 跨机通信或 MoonEP/FlexBal 副本归并。

## 5. 找到并查看打点 JSON

启动时打印 `Output: /.../results/w8a8-ep8-XXXXXXXX`，成功后打印两份合并 JSON 的绝对路径和事件数。每次运行都会新建目录。下面的命令选取最近一次运行；若同时有多个实验，直接把 `OUT` 设为本次打印的路径。

```bash
OUT=$(ls -dt results/w8a8-ep8-*/ | head -1)
ls -lh "$OUT"/traces/all_rank_{forward,backward}_trace.json
```

用 [Perfetto](https://ui.perfetto.dev/) 的 **Open trace file** 打开其中一份。先找 `AIC_GMM1`、`AIV_DISPATCH` 或 `AIC_BW_DHP`，再放大相邻的 WAIT 区间。各 rank 的时间原点独立，同一 rank 的前反向共用原点。跨卡只能比较相对进度。

| 相对输出目录的路径 | 用途 |
| --- | --- |
| `traces/all_rank_forward_trace.json` | 8 卡前向，按 Wave 查看调度 |
| `traces/all_rank_backward_trace.json` | 8 卡反向，查看计算与等待 |
| `traces/rank_0_forward_detail_trace.json` | 单卡前向，按 V 核查看搬入、计算和通信 |
| `traces/rank_0_backward_detail_trace.json` | 单卡逐任务明细，其他 rank 替换数字 |
| `timer/rank_*_time.bin` | 8 卡前反向共 16 份原始数据，建议保留 |
| `report.json`、`run.log` | 运行配置、校验结果和训练脚本日志 |

在 Perfetto 中搜索 `AIV_AG_PUT`、`AIV_AG_WAIT`、`AIV_BW_AG_PUT` 和 `AIV_BW_AG_WAIT`。在各个 AIV1 上查看 `BARRIER_WAIT` 与首个 Combine 的边界。脚本检查 8 卡路由行数、逐源接收数据和打点顺序。单次采集不做独立精度对照，不能据此判断性能损失。

运行下面的命令，只将前向、反向两份合并 trace 和记录通信量和校验结果的 `report.json` 传到 `root@10.83.40.120:/home/wyb00939310/`。默认选择最近带有 `traces/` 的 EP8 目录，也可指定本次运行的输出目录。

```bash
bash experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh
# 指定某次运行时改用下面这条
bash experiments/megamoe/scripts/scp_w8a8_ep8_traces.sh "$OUT"
```

目标文件以运行目录名为前缀，分别以 `_forward.json`、`_backward.json`、`_report.json` 结尾。报告的 `ranks` 数组里有每卡的 `forward_receive_exact` 和 `backward_receive_exact`。任一文件缺失或为空时，脚本会在连接前退出。若最近一次只做了离线导出，请指定原始运行目录。

### 查看前向 V 核的工作

按第 4 步用 `--build` 重新编译后，新的前向采集不再单独记录 GMM1、GMM2、共享 Gate/Up、路由计数、scratch 复用、输入同步及最终核间同步这七类 V 核等待。原有的跨卡等待、AIC 等待和反向打点仍可查看。旧 bin 仍能导出原先记录的事件。

在 `all_rank_forward_trace.json` 中对齐同一 rank 的 `group_0_AIC_0`、`group_0_AIV_0` 和 `group_0_AIV_1`。查看 `AIV_SWIGLU_MTE2` 和 `AIV_SWIGLU` 时，点击方块可查看 wave、专家和行列坐标。一个完整的 256 行 GMM1 tile 对应两组 128 行的搬入与激活。

| 事件 | 覆盖的代码 |
| --- | --- |
| `AIV_INPUT_QUANT`、`AIV_RESET` | 本卡输入量化与组包、工作区重置及准备 |
| `AIV_SWIGLU_MTE2` | 从等待 UB 可复用到 Gate/Up 搬入完成，包含相关同步 |
| `AIV_COMBINE_DRAIN`、`AIV_EXPORT_COUNTS` | 收尾异步通信、导出专家计数。前者取决于传输路径 |

脚本打印 rank 0 的主要点位数。本配置下，每卡路由 `AIV_SWIGLU_MTE2` 和 `AIV_SWIGLU` 预计各有 1792 个。共享激活的搬入仍包含在 `AIV_SHARED_SWIGLU` 中。时间线空白可能包含未计时的等待、调度和异步工作，不能据此推算空闲率。

### 找可用于 AllGather 的 V 核等待窗口

当前版本可筛选反向窗口。前向 GMM1 和 GMM2 的筛选只适用于包含对应 WAIT 的历史数据，新采集的前向显示 `not observed` 属于预期。反向需要在编译时打开流水线标志位的详细打点。已有本地依赖 wheel 时，在仓库根目录运行以下命令。

```bash
PIP_NO_INDEX=1 PIP_FIND_LINKS="$PWD/dist/tuna-wheels" \
  DEEPEP_MEGAMOE_TIMER_DETAIL=ON bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --build
OUT=$(ls -dt results/w8a8-ep8-*/ | head -1)
python3 experiments/megamoe/scripts/ep8_aiv_windows.py "$OUT/traces"
```

若有多个任务同时运行，用本次打印的 `Output` 设置 `OUT`。输出为 `$OUT/traces/aiv_windows.csv`。可以加 `--min-us 2` 只看连续至少 2 µs 的片段。脚本只需 Python 标准库。详细打点会改变执行时间，普通打点版需用默认的 `--build` 重新构建。

[历史等待窗口分析](README-w8a8-ep8-aiv-windows.md) 说明了如何区分可见等待和实际可发送的时间。这一步只分析已有等待，不会向 MegaMoE 插入通信。

## 6. 重跑和离线解析

首次切换到分方向参数时加 `--build` 更新 wheel。之后用 [`--forward-ag-size 10 --backward-ag-size 30`](README-w8a8-ep8-ag.md) 分别调整前后向每卡输入量，单位为 MiB。用 `--ag-size 0` 保留相同的流水和屏障，关闭两个方向的 AG 数据传输。已有 16 个原始文件和对应的 `rank_*_capture.json` 时，可在有匹配解析器的 Python 环境重新导出，无需重新跑 NPU。

```bash
bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --export-only "$OUT/timer"
```

此命令把带 WAIT 的 JSON 写入新的结果目录。只看 rank 0 或隐藏等待时，也可以直接用训练解析器。W8A8 和 BF16 共用这个入口。

```bash
"$PYTHON" -m deep_ep_experimental.megamoe.timer.bf16 "$OUT/timer" \
  --ranks 0 --no-include-wait --output-dir "$OUT/rank0-work"
```

## 常见报错

| 现象 | 处理 |
| --- | --- |
| `ssl module ... not available`、`No matching distribution` | 用 `curl -fsSL https://pypi.tuna.tsinghua.edu.cn/simple/build/ -o /dev/null` 检查镜像访问。按第 2 步安装，第 4 步保留两个 pip 变量。 |
| TCPStore 超时 | 先查看 `run.log` 中最早报错的 rank，确认 8 个进程都启动成功且本机端口可用。 |
| `Conflicting SHMEM library already loaded` | 执行 `echo "$LD_PRELOAD"` 和 `echo "$LD_LIBRARY_PATH"`，清除手工加入的外部 SHMEM 库或其目录，保留 CANN 和驱动路径。在新进程中运行下方检查。 |
| `Timer ... disabled` 或 `Use a W8A8 training wheel` | 核实当前 Python 和安装路径，按第 4 步用 `--build` 重编译。只在运行时设置 Timer 环境变量无法给旧 wheel 增加点位。 |
| `Missing or empty` | 确认传给 `--export-only` 的是含 16 个原始文件的 `timer/` 子目录，若缺失请先查该次 `run.log`。 |

查看最近 10 分钟的设备运行日志。如果排查较早的实验，调整时间范围。

```bash
find "${ASCEND_PROCESS_LOG_PATH:-$HOME/ascend/log}" -name 'plog-*.log' -mmin -10 \
  -exec grep -HiE 'ERROR|EI[0-9]{4}|EZ[0-9]{4}' {} + | head -60
```

单进程检查实际加载的库。预期路径包含 `deep_ep/.libs/libshmem.so`，Timer 为 `True`。

```bash
"$PYTHON" -I - <<'PY'
from deep_ep._native import require_native
core = require_native("EP8 check")
import torch, torch_npu
from deep_ep_experimental.megamoe import _C
print("SHMEM", core.shmem_library_path())
print("Timer", _C.timer_enabled, "EP8 AG", getattr(_C, "ep8_ag_version", 0))
PY
```

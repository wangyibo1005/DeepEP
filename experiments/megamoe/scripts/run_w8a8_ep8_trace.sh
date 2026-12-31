#!/usr/bin/env bash
# From the DeepEP checkout root, after sourcing CANN and activating the Python environment:
#   bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --build  # install wheel and run
#   bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh          # reuse installed wheel
#   bash experiments/megamoe/scripts/run_w8a8_ep8_trace.sh --export-only /path/to/timer
set -euo pipefail
root=$PWD
train="$root/experiments/megamoe/tests/w8a8/run_training.py"
[[ -f "$train" ]] || { echo "Run from the DeepEP checkout root." >&2; exit 2; }
py=$("${PYTHON:-python3}" -c 'import sys; print(sys.executable)')
preview=0
build=0
mode=run
# Per-rank MiB. Blank overrides inherit ag_size, including when set via --ag-size.
ag_size=20
forward_ag_size=
backward_ag_size=
while (( $# )); do
    case "$1" in
        --build) build=1 ;;
        --dry-run) preview=1 ;;
        --ag-size|--ag_size) ag_size=${2:?Expected per-rank MiB}; shift ;;
        --forward-ag-size|--forward_ag_size) forward_ag_size=${2:?Expected forward MiB}; shift ;;
        --backward-ag-size|--backward_ag_size) backward_ag_size=${2:?Expected backward MiB}; shift ;;
        --export-only) mode=--export-only; timer=$(cd "${2:?Expected a Timer directory}" && pwd); shift ;;
        -h|--help)
            echo "Usage: bash $0 [--build] [--dry-run] [--ag-size MiB]"
            echo "          [--forward-ag-size MiB] [--backward-ag-size MiB]"
            echo "Per-rank input. Each direction overrides --ag-size (default 20 MiB)."
            echo "Use 0 to keep that direction's schedule without AG data."
            echo "       bash $0 --export-only TIMER_DIRECTORY"
            exit 0 ;;
        *) echo "Unknown option: $1. See --help." >&2; exit 2 ;;
    esac
    shift
done
forward_ag_size=${forward_ag_size:-$ag_size}
backward_ag_size=${backward_ag_size:-$ag_size}
unset ASCEND_LAUNCH_BLOCKING
args=(
    --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8
    --routing-mode balanced --max-recv-tokens 32768 --routed-scaling-factor 2.5
    --shared-expert fused --shared-backward fused --shared-precision mxfp8
    --weight-quant 2d --topk-weight-dtype fp32 --topk-weight-values full
    --weight-grad-dtype fp32 --weight-grad-out --no-save-dispatched-x
    --save-gmm1-output bf16 --shared-gmm1-save-type bf16 --swiglu-limit 10
    --trace-once --timer --skip precision --warmup 0 --loops 1
    --ag-size "$ag_size" --forward-ag-size "$forward_ag_size" --backward-ag-size "$backward_ag_size"
)
if [[ $preview == 1 ]]; then
    "$py" -B -c 'from experiments.megamoe.tests.w8a8.run_training import arguments; print(arguments())' \
        "${args[@]}" --output EP8_PREVIEW
    exit
fi
if [[ -n ${CONDA_PREFIX:-} ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ $build == 1 ]]; then
    export PYTHON="$py" DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train
    export DEEPEP_MEGAMOE_UDMA=ON DEEPEP_MEGAMOE_TIMER=ON
    export DEEPEP_MEGAMOE_TIMER_DETAIL="${DEEPEP_MEGAMOE_TIMER_DETAIL:-OFF}"
    bash experiments/megamoe/scripts/build.sh
fi
mkdir -p "$root/results"
out=$(mktemp -d "$root/results/w8a8-ep8-XXXXXXXX")
echo "Output: $out"
# Import the installed wheel before the test suite prepends the checkout to sys.path.
cd "$out"
if [[ $mode != --export-only ]]; then
    export DEEPEP_SHMEM_ENDPOINT="${DEEPEP_SHMEM_ENDPOINT:-tcp://127.0.0.1:29862}"
    export DEEPEP_MEGAMOE_W8A8_UDMA_TUNING=1 DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=1
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    cat > worker.py <<'PY'
import runpy
import sys
# Load the wheel's validated SHMEM bundle before importing the MegaMoE extension.
from deep_ep._native import require_native
require_native("EP8 trace")
import torch
import torch_npu
from deep_ep_experimental.megamoe import _C

if bool(_C.timer_enabled) != ("--timer" in sys.argv) or not getattr(_C, "w8a8_training_enabled", True):
    raise RuntimeError("Rebuild the W8A8 training wheel with the requested Timer setting using --build")
if getattr(_C, "ep8_ag_version", 0) != 2:
    raise RuntimeError("Rebuild the EP8 UDMA AllGather wheel using --build")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected 8 visible NPUs")
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
PY
    echo "EP8 UDMA AllGather per rank, forward=$forward_ag_size MiB, backward=$backward_ag_size MiB"
    timeout --kill-after=30s "${EP8_AG_TIMEOUT_S:-1800}s" \
        "$py" -m torch.distributed.run --standalone --nproc-per-node=8 \
        worker.py "$train" "${args[@]}" --output "$out" 2>&1 | tee run.log
    timer="$out/timer"
fi
for rank in {0..7}; do
    for phase in forward backward; do
        file="$timer/rank_${rank}_${phase}_time.bin"
        [[ -s "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
    done
done
"$py" -m deep_ep_experimental.megamoe.timer.bf16 "$timer" \
    --ranks 0-7 --include-wait --output-dir "$out/traces"
"$py" - "$mode" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

for phase in ("forward", "backward"):
    path = Path("traces", f"all_rank_{phase}_trace.json")
    events = json.loads(path.read_bytes())["traceEvents"]
    ranks = {e["args"]["rank"] for e in events if e["ph"] == "X" and e["args"]["phase"] == phase}
    if ranks != set(range(8)):
        raise SystemExit(f"{path} has unexpected ranks: {sorted(ranks)}")
    print(f"{path.resolve()}  ({len(events)} events, 8 ranks)")
    if phase == "forward":
        counts = Counter((e["args"]["rank"], e["args"]["event_family"]) for e in events if e["ph"] == "X")
        markers = ("AIV_INPUT_QUANT", "AIV_SWIGLU_MTE2", "AIV_SWIGLU", "AIV_COMBINE", "AIV_COMBINE_DRAIN")
        print("Rank 0 AIV events:", " ".join(f"{name}={counts[0, name]}" for name in markers))
        missing = [rank for rank in sorted(ranks) if not counts[rank, "AIV_SWIGLU_MTE2"]]
        if missing:
            print(f"No routed SwiGLU load markers on ranks {missing}. Rebuild with --build and collect a new trace.")
        elif sys.argv[1] != "--export-only":
            for rank in ranks:
                if counts[rank, "AIV_SWIGLU_MTE2"] != counts[rank, "AIV_SWIGLU"]:
                    raise SystemExit(f"Rank {rank}: routed SwiGLU load and activation counts differ")
    del events
PY

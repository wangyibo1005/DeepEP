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
mode=${1:-run}
case "$mode:$#" in
    run:0|--build:1|--dry-run:1|--export-only:2) ;;
    *) echo "Usage: bash $0 [--build | --dry-run | --export-only TIMER_DIRECTORY]" >&2; exit 2 ;;
esac

args=(
    --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8
    --routing-mode balanced --max-recv-tokens 32768 --routed-scaling-factor 2.5
    --shared-expert fused --shared-backward fused --shared-precision mxfp8
    --weight-quant 2d --topk-weight-dtype fp32 --topk-weight-values full
    --weight-grad-dtype fp32 --weight-grad-out --no-save-dispatched-x
    --save-gmm1-output bf16 --shared-gmm1-save-type bf16 --swiglu-limit 10
    --kernel-benchmark device --timer --warmup 1 --loops 1 --skip precision
)
if [[ $mode == --dry-run ]]; then
    "$py" -B -c 'from experiments.megamoe.tests.w8a8.run_training import arguments; print(arguments())' \
        "${args[@]}" --output EP8_PREVIEW
    exit
fi
if [[ -n ${CONDA_PREFIX:-} ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ $mode == --build ]]; then
    export PYTHON="$py" DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train
    export DEEPEP_MEGAMOE_UDMA=ON DEEPEP_MEGAMOE_TIMER=ON DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
    bash experiments/megamoe/scripts/build.sh
fi
if [[ $mode == --export-only ]]; then
    timer=$(cd "$2" && pwd)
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

if not _C.timer_enabled or not getattr(_C, "w8a8_training_enabled", True):
    raise RuntimeError("Use a W8A8 training wheel built with DEEPEP_MEGAMOE_TIMER=ON")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected 8 visible NPUs")
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
PY
    "$py" -m torch.distributed.run --standalone --nproc-per-node=8 \
        worker.py "$train" "${args[@]}" --output "$out" 2>&1 | tee run.log
    "$py" - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("report.json").read_bytes())
if (not report["passed"] or report["ep"] != 8 or
        {r["rank"] for r in report["ranks"] if r.get("timer_exact") and r.get("entry_exact")} != set(range(8))):
    raise SystemExit("Timer or entry consistency check failed. See report.json")
PY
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
"$py" - <<'PY'
import json
from pathlib import Path
for phase in ("forward", "backward"):
    path = Path("traces", f"all_rank_{phase}_trace.json")
    events = json.loads(path.read_bytes())["traceEvents"]
    ranks = {e["args"]["rank"] for e in events if e["ph"] == "X" and e["args"]["phase"] == phase}
    if ranks != set(range(8)):
        raise SystemExit(f"{path} has unexpected ranks: {sorted(ranks)}")
    print(f"{path.resolve()}  ({len(events)} events, 8 ranks)")
    del events
PY
